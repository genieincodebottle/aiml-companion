//! The offline answer composer. It does not write new text: it picks the sentences from
//! the sections the agent read that best match the question, and quotes them with
//! citations. That is called extractive answering.

use std::collections::HashSet;

use crate::bm25::tokenize;
use crate::docs::Section;
use crate::snippet::{SnippetReport, Status};

/// How many sentences an answer quotes.
const MAX_SENTENCES: usize = 3;
/// Sentences shorter than this are headings or fragments.
const MIN_SENTENCE_CHARS: usize = 25;

#[derive(Debug, Clone, PartialEq)]
pub struct Composed {
    pub text: String,
    pub citations: Vec<String>,
}

/// Prose sentences of a section: fenced code is skipped, bullets lose their dash.
pub fn sentences(body: &str) -> Vec<String> {
    let mut prose = String::new();
    let mut in_fence = false;
    for line in body.lines() {
        if line.trim_start().starts_with("```") {
            in_fence = !in_fence;
        } else if !in_fence {
            prose.push_str(line.trim_start_matches("- "));
            prose.push(' ');
        }
    }

    let chars: Vec<char> = prose.chars().collect();
    let mut out = Vec::new();
    let mut current = String::new();
    for (i, &c) in chars.iter().enumerate() {
        current.push(c);
        let ends =
            matches!(c, '.' | '?' | '!') && chars.get(i + 1).is_none_or(|n| n.is_whitespace());
        if ends {
            let s = current.split_whitespace().collect::<Vec<_>>().join(" ");
            if s.chars().count() >= MIN_SENTENCE_CHARS {
                out.push(s);
            }
            current.clear();
        }
    }
    out
}

/// Choose up to three sentences that overlap the question the most.
/// `question` should be the prose of the question (code removed). `snippet` adds the
/// compiler's error codes and message to the search terms and a line to the answer.
/// Returns `None` when nothing matches well enough, which becomes a "not in the docs" answer.
pub fn compose(
    question: &str,
    sections: &[&Section],
    snippet: Option<&SnippetReport>,
) -> Option<Composed> {
    let mut terms = tokenize(question);
    let mut codes: Vec<String> = Vec::new();
    if let Some(rep) = snippet {
        codes = rep.codes.iter().map(|c| c.to_lowercase()).collect();
        terms.extend(codes.iter().cloned());
        if let Some(msg) = &rep.first_error {
            terms.extend(tokenize(msg));
        }
    }
    let terms: HashSet<String> = terms.into_iter().collect();
    if terms.is_empty() {
        return None;
    }
    let min_overlap = if terms.len() <= 2 { 1 } else { 2 };

    // (score, section rank, position in section, sentence, section id)
    let mut scored: Vec<(usize, usize, usize, String, String)> = Vec::new();
    for (rank, section) in sections.iter().enumerate() {
        for (pos, sentence) in sentences(&section.body).into_iter().enumerate() {
            let words: HashSet<String> = tokenize(&sentence).into_iter().collect();
            let mut score = terms.intersection(&words).count();
            // A sentence that names the exact error code is the most useful one.
            if codes.iter().any(|c| words.contains(c)) {
                score += 2;
            }
            if score >= min_overlap {
                scored.push((score, rank, pos, sentence, section.id.clone()));
            }
        }
    }
    if scored.is_empty() {
        return None;
    }

    // Best score first; ties go to the section that was read first, then to the sentence
    // that comes first in the note.
    scored.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    scored.truncate(MAX_SENTENCES);
    // Put the chosen sentences back in reading order.
    scored.sort_by(|a, b| a.1.cmp(&b.1).then(a.2.cmp(&b.2)));

    let mut lines = Vec::new();
    if let Some(rep) = snippet {
        lines.push(snippet_line(rep));
    }
    let mut citations: Vec<String> = Vec::new();
    for (_, _, _, sentence, id) in &scored {
        lines.push(format!("- {sentence} [{id}]"));
        if !citations.contains(id) {
            citations.push(id.clone());
        }
    }
    Some(Composed {
        text: lines.join("\n"),
        citations,
    })
}

fn snippet_line(rep: &SnippetReport) -> String {
    match &rep.status {
        Status::Compiles => {
            "I compiled your snippet with rustc (edition 2024): it compiles without errors.".into()
        }
        Status::Errors => {
            let codes = if rep.codes.is_empty() {
                "no code".to_string()
            } else {
                rep.codes.join(", ")
            };
            match &rep.first_error {
                Some(msg) => format!(
                    "I compiled your snippet with rustc (edition 2024): it fails with {codes} ({msg})."
                ),
                None => format!(
                    "I compiled your snippet with rustc (edition 2024): it fails with {codes}."
                ),
            }
        }
        Status::Rejected(reason) => format!("I could not compile your snippet: {reason}."),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn section(id: &str, body: &str) -> Section {
        Section {
            id: id.into(),
            doc: "d".into(),
            doc_title: "T".into(),
            heading: "H".into(),
            body: body.into(),
        }
    }

    #[test]
    fn splits_sentences_and_skips_code() {
        let body = "First sentence is long enough. Second one also long enough.\n\n```rust\nlet x = a.b();\n```\n- A bullet that is long enough to keep.";
        let s = sentences(body);
        assert_eq!(s.len(), 3);
        assert!(!s.iter().any(|x| x.contains("let x")));
        assert!(s[2].starts_with("A bullet"));
    }

    #[test]
    fn dots_inside_code_spans_do_not_split() {
        let s = sentences("Call `.clone()` or use `a..b` ranges to copy the data safely.");
        assert_eq!(s.len(), 1);
    }

    #[test]
    fn quotes_the_best_sentences_with_citations() {
        let a = section(
            "own#moves",
            "Assigning a String to another variable moves the value. The old variable cannot be used. Bananas are yellow fruit that grow in bunches.",
        );
        let b = section(
            "it#lazy",
            "Iterators are lazy until a consumer runs and asks for items.",
        );
        let c = compose("why can't I use a String after it moves", &[&a, &b], None).unwrap();
        assert_eq!(c.citations, ["own#moves"]);
        assert!(
            c.text.contains("moves the value. ") || c.text.contains("moves the value [own#moves]")
        );
        assert!(!c.text.contains("Bananas"));
    }

    #[test]
    fn returns_none_when_nothing_matches() {
        let a = section(
            "own#moves",
            "Assigning a String moves the value to another variable.",
        );
        assert!(compose("capital of France", &[&a], None).is_none());
        assert!(compose("the of", &[&a], None).is_none());
    }

    #[test]
    fn a_snippet_report_adds_a_compiler_line_and_boosts_the_error_code() {
        let a = section(
            "ce#e0382",
            "Message: borrow of moved value. A value was moved and then used again later. E0382 means a use after move happened.",
        );
        let rep = SnippetReport {
            status: Status::Errors,
            codes: vec!["E0382".into()],
            first_error: Some("borrow of moved value: `s`".into()),
            output: String::new(),
        };
        let c = compose("why does this fail", &[&a], Some(&rep)).unwrap();
        assert!(
            c.text.starts_with(
                "I compiled your snippet with rustc (edition 2024): it fails with E0382"
            )
        );
        assert!(c.text.contains("[ce#e0382]"));
    }
}
