//! The search index: BM25 over the sections, plus optional embedding vectors.

use std::collections::HashMap;

use crate::bm25::{Bm25, tokenize};
use crate::docs::Section;
use crate::embed::cosine;

/// How much each signal counts when both are available.
const BM25_WEIGHT: f32 = 0.5;
const VECTOR_WEIGHT: f32 = 0.5;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    /// Position of the section in `Index::sections`.
    pub idx: usize,
    pub score: f32,
}

pub struct Index {
    pub sections: Vec<Section>,
    bm25: Bm25,
    vectors: Option<Vec<Vec<f32>>>,
    by_id: HashMap<String, usize>,
}

impl Index {
    pub fn new(sections: Vec<Section>) -> Self {
        let texts: Vec<String> = sections.iter().map(Section::index_text).collect();
        let by_id = sections
            .iter()
            .enumerate()
            .map(|(i, s)| (s.id.clone(), i))
            .collect();
        Self {
            bm25: Bm25::new(&texts),
            sections,
            vectors: None,
            by_id,
        }
    }

    /// Attach one embedding per section (same order as `sections`).
    pub fn with_vectors(mut self, vectors: Vec<Vec<f32>>) -> Self {
        assert_eq!(vectors.len(), self.sections.len(), "one vector per section");
        self.vectors = Some(vectors);
        self
    }

    pub fn has_vectors(&self) -> bool {
        self.vectors.is_some()
    }

    pub fn get(&self, id: &str) -> Option<&Section> {
        self.by_id.get(id).map(|&i| &self.sections[i])
    }

    /// Top `k` sections for a query.
    /// - Keyword only: sections with at least one matching term, ranked by BM25.
    /// - Hybrid (vectors present and a query vector given): 0.5 * BM25 (scaled to 0..1)
    ///   + 0.5 * cosine similarity.
    pub fn search(&self, query: &str, query_vec: Option<&[f32]>, k: usize) -> Vec<Hit> {
        let bm25 = self.bm25.scores(&tokenize(query));
        let max_bm25 = bm25.iter().cloned().fold(0.0_f32, f32::max);

        let mut hits: Vec<Hit> = match (&self.vectors, query_vec) {
            (Some(vectors), Some(q)) => bm25
                .iter()
                .zip(vectors)
                .enumerate()
                .map(|(idx, (&b, v))| {
                    let keyword = if max_bm25 > 0.0 { b / max_bm25 } else { 0.0 };
                    let semantic = cosine(q, v).max(0.0);
                    Hit {
                        idx,
                        score: BM25_WEIGHT * keyword + VECTOR_WEIGHT * semantic,
                    }
                })
                .filter(|h| h.score > 0.0)
                .collect(),
            _ => bm25
                .iter()
                .enumerate()
                .filter(|&(_, &b)| b > 0.0)
                .map(|(idx, &b)| Hit { idx, score: b })
                .collect(),
        };
        // Highest score first; equal scores keep document order so runs are repeatable.
        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.idx.cmp(&b.idx)));
        hits.truncate(k);
        hits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn section(id: &str, body: &str) -> Section {
        Section {
            id: id.to_string(),
            doc: id.split('#').next().unwrap().to_string(),
            doc_title: "T".to_string(),
            heading: "H".to_string(),
            body: body.to_string(),
        }
    }

    fn small_index() -> Index {
        Index::new(vec![
            section("a#one", "ownership moves values between variables"),
            section("b#two", "iterators are lazy until a consumer runs"),
            section("c#three", "lifetimes describe how long references live"),
        ])
    }

    #[test]
    fn keyword_search_ranks_and_skips_non_matches() {
        let idx = small_index();
        let hits = idx.search("lazy iterator", None, 5);
        assert_eq!(hits.len(), 1);
        assert_eq!(idx.sections[hits[0].idx].id, "b#two");
        assert!(idx.search("quantum", None, 5).is_empty());
    }

    #[test]
    fn get_finds_a_section_by_id() {
        let idx = small_index();
        assert!(idx.get("c#three").is_some());
        assert!(idx.get("c#missing").is_none());
    }

    #[test]
    fn hybrid_search_lets_vectors_break_a_keyword_tie() {
        // Both sections match the word "values" equally, but the query vector points at the second.
        let idx = Index::new(vec![section("a#one", "values"), section("b#two", "values")])
            .with_vectors(vec![vec![1.0, 0.0], vec![0.0, 1.0]]);
        let hits = idx.search("values", Some(&[0.0, 1.0]), 2);
        assert_eq!(idx.sections[hits[0].idx].id, "b#two");
        // Without a query vector it falls back to keyword order.
        let hits = idx.search("values", None, 2);
        assert_eq!(idx.sections[hits[0].idx].id, "a#one");
    }

    #[test]
    fn hybrid_search_can_find_a_section_with_no_shared_words() {
        let idx = small_index().with_vectors(vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ]);
        let hits = idx.search("zzz", Some(&[0.0, 0.0, 1.0]), 1);
        assert_eq!(idx.sections[hits[0].idx].id, "c#three");
    }
}
