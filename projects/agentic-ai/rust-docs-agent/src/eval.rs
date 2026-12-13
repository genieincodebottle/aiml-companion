//! The evaluation: run every question in `data/eval.jsonl` and measure two things.
//!
//! - Retrieval hit rate: for questions that the notes cover, did the agent see (in a
//!   search result or by reading) a section from an expected note?
//! - Citation accuracy: for covered questions, does the answer cite at least one
//!   expected note; for questions the notes do NOT cover (`"expected": []`), did the
//!   agent refuse instead of answering?

use std::path::Path;

use anyhow::{Context, Result};
use serde::Deserialize;

use crate::agent::Outcome;

/// Offline thresholds. They were set from measured results (see the README), a little
/// below the measured numbers so a small regression is caught but noise is not.
pub const MIN_RETRIEVAL_HIT_RATE: f32 = 0.95;
pub const MIN_CITATION_ACCURACY: f32 = 0.90;

#[derive(Debug, Clone, Deserialize)]
pub struct EvalItem {
    pub question: String,
    /// Doc ids (file names without `.md`) that can answer it. Empty means "not in the docs".
    pub expected: Vec<String>,
}

pub fn load_eval(path: &Path) -> Result<Vec<EvalItem>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("cannot read {}", path.display()))?;
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .enumerate()
        .map(|(i, line)| {
            serde_json::from_str(line)
                .with_context(|| format!("{}: line {} is not valid JSON", path.display(), i + 1))
        })
        .collect()
}

#[derive(Debug, Clone)]
pub struct EvalRow {
    pub question: String,
    pub expected: Vec<String>,
    pub retrieved_hit: Option<bool>,
    pub citation_ok: bool,
    pub cited: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct EvalReport {
    pub rows: Vec<EvalRow>,
}

fn doc_of(section_id: &str) -> &str {
    section_id.split('#').next().unwrap_or(section_id)
}

/// Score one outcome against its expected doc ids.
pub fn score(item: &EvalItem, outcome: &Outcome) -> EvalRow {
    let in_expected = |id: &String| item.expected.iter().any(|d| d == doc_of(id));
    let answerable = !item.expected.is_empty();
    EvalRow {
        question: item.question.clone(),
        expected: item.expected.clone(),
        retrieved_hit: answerable.then(|| outcome.retrieved.iter().any(in_expected)),
        citation_ok: if answerable {
            !outcome.refused && outcome.citations.iter().any(in_expected)
        } else {
            outcome.refused
        },
        cited: outcome.citations.clone(),
    }
}

impl EvalReport {
    pub fn retrieval_hit_rate(&self) -> f32 {
        let scored: Vec<bool> = self.rows.iter().filter_map(|r| r.retrieved_hit).collect();
        scored.iter().filter(|&&h| h).count() as f32 / scored.len().max(1) as f32
    }

    pub fn citation_accuracy(&self) -> f32 {
        self.rows.iter().filter(|r| r.citation_ok).count() as f32 / self.rows.len().max(1) as f32
    }

    pub fn answerable(&self) -> usize {
        self.rows
            .iter()
            .filter(|r| r.retrieved_hit.is_some())
            .count()
    }
}

/// Run all items. `ask` answers one question.
pub fn run_eval(
    items: &[EvalItem],
    mut ask: impl FnMut(&str) -> Result<Outcome>,
) -> Result<EvalReport> {
    let mut rows = Vec::new();
    for item in items {
        let outcome = ask(&item.question)?;
        rows.push(score(item, &outcome));
    }
    Ok(EvalReport { rows })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn outcome(citations: &[&str], retrieved: &[&str], refused: bool) -> Outcome {
        Outcome {
            answer: "a".into(),
            citations: citations.iter().map(|s| s.to_string()).collect(),
            refused,
            note: None,
            trace: Vec::new(),
            retrieved: retrieved.iter().map(|s| s.to_string()).collect(),
            tokens: 0,
        }
    }

    fn item(expected: &[&str]) -> EvalItem {
        EvalItem {
            question: "q".into(),
            expected: expected.iter().map(|s| s.to_string()).collect(),
        }
    }

    #[test]
    fn answerable_question_needs_the_right_doc_retrieved_and_cited() {
        let good = score(
            &item(&["own"]),
            &outcome(&["own#moves"], &["own#moves", "it#x"], false),
        );
        assert_eq!(good.retrieved_hit, Some(true));
        assert!(good.citation_ok);
        let wrong = score(&item(&["own"]), &outcome(&["it#x"], &["it#x"], false));
        assert_eq!(wrong.retrieved_hit, Some(false));
        assert!(!wrong.citation_ok);
        let refused = score(&item(&["own"]), &outcome(&[], &[], true));
        assert!(!refused.citation_ok);
    }

    #[test]
    fn unanswerable_question_must_be_refused() {
        assert!(score(&item(&[]), &outcome(&[], &[], true)).citation_ok);
        assert!(!score(&item(&[]), &outcome(&["own#moves"], &["own#moves"], false)).citation_ok);
        assert_eq!(
            score(&item(&[]), &outcome(&[], &[], true)).retrieved_hit,
            None
        );
    }

    #[test]
    fn rates_are_computed_over_the_right_rows() {
        let report = EvalReport {
            rows: vec![
                score(&item(&["a"]), &outcome(&["a#1"], &["a#1"], false)),
                score(&item(&["a"]), &outcome(&[], &["b#1"], true)),
                score(&item(&[]), &outcome(&[], &[], true)),
            ],
        };
        assert_eq!(report.answerable(), 2);
        assert!((report.retrieval_hit_rate() - 0.5).abs() < 1e-6);
        assert!((report.citation_accuracy() - 2.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn the_eval_file_parses_and_covers_real_docs() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let items = load_eval(&root.join("data/eval.jsonl")).unwrap();
        assert!(items.len() >= 15);
        let sections = crate::docs::load_docs(&root.join("data/docs")).unwrap();
        for it in &items {
            for d in &it.expected {
                assert!(
                    sections.iter().any(|s| &s.doc == d),
                    "eval names a missing doc {d}"
                );
            }
        }
        assert!(
            items.iter().any(|i| i.expected.is_empty()),
            "needs refusal questions"
        );
    }
}
