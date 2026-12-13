//! BM25 keyword scoring. This is the retrieval that is always available, with or
//! without a Gemini key.

use std::collections::{HashMap, HashSet};

const K1: f32 = 1.5;
const B: f32 = 0.75;

/// Words that carry no meaning for search. "rust" is here because every note is
/// about Rust, so the word cannot tell the notes apart.
const STOPWORDS: &[&str] = &[
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "it",
    "its",
    "of",
    "to",
    "in",
    "on",
    "for",
    "and",
    "or",
    "but",
    "if",
    "then",
    "so",
    "as",
    "at",
    "by",
    "with",
    "from",
    "this",
    "that",
    "these",
    "those",
    "do",
    "does",
    "did",
    "how",
    "why",
    "what",
    "when",
    "which",
    "who",
    "can",
    "could",
    "should",
    "would",
    "will",
    "i",
    "you",
    "we",
    "they",
    "my",
    "your",
    "our",
    "me",
    "not",
    "there",
    "here",
    "have",
    "has",
    "had",
    "than",
    "also",
    "into",
    "about",
    "just",
    "use",
    "used",
    "using",
    "rust",
    "any",
    "some",
    "get",
    "make",
    "need",
    "want",
    "one",
    "up",
    "out",
    "mean",
    "means",
    "work",
    "works",
    "fail",
    "fails",
    "while",
    "only",
    "all",
    "no",
    "difference",
    "differences",
    "between",
    "versus",
    "vs",
];

/// A very light stemmer so "moved", "moves" and "moving" all become "mov".
/// Tokens with digits (error codes like E0382) are left alone.
fn stem(word: &str) -> String {
    if word.len() <= 3 || word.chars().any(|c| c.is_ascii_digit()) {
        return word.to_string();
    }
    let mut s = word.to_string();
    if s.ends_with('s') && !s.ends_with("ss") {
        s.pop();
    }
    for suffix in ["ing", "ed"] {
        if s.len() > suffix.len() + 2 && s.ends_with(suffix) {
            s.truncate(s.len() - suffix.len());
            break;
        }
    }
    if s.len() > 3 && s.ends_with('e') {
        s.pop();
    }
    s
}

/// Lowercase, split on anything that is not a letter or digit, drop stopwords, stem.
pub fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty() && !STOPWORDS.contains(w))
        .map(stem)
        .collect()
}

pub struct Bm25 {
    term_counts: Vec<HashMap<String, u32>>,
    lengths: Vec<usize>,
    avg_len: f32,
    doc_freq: HashMap<String, usize>,
}

impl Bm25 {
    pub fn new(texts: &[String]) -> Self {
        let mut term_counts = Vec::new();
        let mut lengths = Vec::new();
        let mut doc_freq: HashMap<String, usize> = HashMap::new();
        for text in texts {
            let tokens = tokenize(text);
            lengths.push(tokens.len());
            let mut counts: HashMap<String, u32> = HashMap::new();
            for t in tokens {
                *counts.entry(t).or_default() += 1;
            }
            for term in counts.keys() {
                *doc_freq.entry(term.clone()).or_default() += 1;
            }
            term_counts.push(counts);
        }
        let avg_len = lengths.iter().sum::<usize>() as f32 / lengths.len().max(1) as f32;
        Self {
            term_counts,
            lengths,
            avg_len,
            doc_freq,
        }
    }

    /// Inverse document frequency: rare words count for more.
    pub fn idf(&self, term: &str) -> f32 {
        let n = self.term_counts.len() as f32;
        let df = self.doc_freq.get(term).copied().unwrap_or(0) as f32;
        (1.0 + (n - df + 0.5) / (df + 0.5)).ln()
    }

    /// One score per document for the query terms. A score of 0 means no term matched.
    pub fn scores(&self, query: &[String]) -> Vec<f32> {
        let unique: HashSet<&String> = query.iter().collect();
        self.term_counts
            .iter()
            .zip(&self.lengths)
            .map(|(counts, &len)| {
                let mut score = 0.0;
                for term in &unique {
                    let Some(&tf) = counts.get(*term) else {
                        continue;
                    };
                    let tf = tf as f32;
                    let norm = 1.0 - B + B * len as f32 / self.avg_len.max(1.0);
                    score += self.idf(term) * tf * (K1 + 1.0) / (tf + K1 * norm);
                }
                score
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizer_drops_stopwords_and_stems() {
        assert_eq!(tokenize("Why does the value move?"), ["valu", "mov"]);
        assert_eq!(tokenize("moved moves moving"), ["mov", "mov", "mov"]);
        assert_eq!(tokenize("borrowed borrowing"), ["borrow", "borrow"]);
    }

    #[test]
    fn error_codes_survive_tokenizing() {
        assert_eq!(
            tokenize("error[E0382]: borrow"),
            ["error", "e0382", "borrow"]
        );
    }

    #[test]
    fn rare_terms_rank_the_right_document_first() {
        let texts: Vec<String> = [
            "ownership moves a string into a new variable",
            "borrowing lets you read a string without owning it",
            "lifetimes name how long a reference is valid",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let bm = Bm25::new(&texts);
        let scores = bm.scores(&tokenize("how long is a reference valid"));
        let best = scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(best, 2);
        assert_eq!(
            bm.scores(&tokenize("quantum entanglement")),
            [0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn rarer_terms_get_a_higher_idf() {
        let texts: Vec<String> = ["alpha beta", "alpha gamma", "alpha delta"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let bm = Bm25::new(&texts);
        assert!(bm.idf("beta") > bm.idf("alpha"));
    }
}
