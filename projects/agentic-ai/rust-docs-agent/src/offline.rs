//! The offline brain: a deterministic rule planner. No model, no network, no key.
//!
//! The rules, in order:
//! 1. The question contains Rust code (a fenced block, or `let`/`fn`/... followed by `;`
//!    or `{`): call `check_snippet`, then search with the error code and message.
//! 2. Otherwise: call `search_docs` with the question (an `E0xxx` code in the question
//!    is just a search term that the error notes contain).
//! 3. Read the top two sections from the search results, one `read_section` each.
//! 4. Answer by quoting the best sentences (see `compose`), or refuse if none match.

use anyhow::Result;

use crate::agent::Brain;
use crate::compose::compose;
use crate::index::Index;
use crate::snippet::{SnippetReport, Status};
use crate::tools::{Action, ObsData, Observation};

/// How many sections the planner reads before answering.
const SECTIONS_TO_READ: usize = 2;

/// Words that, followed later by `;` or `{`, suggest the question contains code.
const CODE_STARTS: &[&str] = &[
    "let ",
    "fn ",
    "struct ",
    "impl ",
    "enum ",
    "println!(",
    "vec![",
];

/// Split a question into (the words around the code, the code). Fenced blocks win;
/// otherwise the code starts at the first code keyword.
pub fn extract_code(question: &str) -> Option<(String, String)> {
    if let Some(start) = question.find("```") {
        let rest = &question[start + 3..];
        if let Some(end) = rest.find("```") {
            let block = &rest[..end];
            // Drop a language tag such as "rust" on the first line.
            let code = match block.split_once('\n') {
                Some((first, tail)) if first.trim().chars().all(|c| c.is_ascii_alphabetic()) => {
                    tail
                }
                _ => block,
            };
            let prose = format!("{} {}", &question[..start], &rest[end + 3..]);
            return Some((prose.trim().to_string(), code.trim().to_string()));
        }
    }
    let start = CODE_STARTS.iter().filter_map(|k| question.find(k)).min()?;
    let tail = &question[start..];
    if tail.contains(';') || tail.contains('{') {
        Some((
            question[..start].trim().to_string(),
            tail.trim().to_string(),
        ))
    } else {
        None
    }
}

pub struct RulePlanner<'a> {
    question: String,
    /// The question without its code, used to pick sentences for the answer.
    prose: String,
    code: Option<String>,
    index: &'a Index,
    snippet: Option<SnippetReport>,
    to_read: Vec<String>,
    read: Vec<String>,
}

impl<'a> RulePlanner<'a> {
    pub fn new(question: &str, index: &'a Index) -> Self {
        let (prose, code) = match extract_code(question) {
            Some((p, c)) => (p, Some(c)),
            None => (question.to_string(), None),
        };
        Self {
            question: question.to_string(),
            prose,
            code,
            index,
            snippet: None,
            to_read: Vec::new(),
            read: Vec::new(),
        }
    }

    /// The query used after the compiler has spoken: its error codes plus its message.
    fn query_after_check(&self, rep: &SnippetReport) -> String {
        match rep.status {
            Status::Errors => format!(
                "{} {}",
                rep.codes.join(" "),
                rep.first_error.as_deref().unwrap_or_default()
            ),
            _ => self.prose.clone(),
        }
    }

    fn answer(&self) -> Action {
        let sections: Vec<_> = self
            .read
            .iter()
            .filter_map(|id| self.index.get(id))
            .collect();
        match compose(&self.prose, &sections, self.snippet.as_ref()) {
            Some(c) => Action::Answer {
                text: c.text,
                citations: c.citations,
            },
            None => Action::Answer {
                text: String::new(),
                citations: Vec::new(),
            },
        }
    }

    fn read_next(&mut self) -> Action {
        if self.read.len() < SECTIONS_TO_READ && !self.to_read.is_empty() {
            let id = self.to_read.remove(0);
            self.read.push(id.clone());
            Action::Read { id }
        } else {
            self.answer()
        }
    }
}

impl Brain for RulePlanner<'_> {
    fn next_action(&mut self, last: Option<&Observation>) -> Result<Action> {
        let Some(obs) = last else {
            return Ok(match self.code.clone() {
                Some(code) => Action::Check { code },
                None => Action::Search {
                    query: self.question.clone(),
                },
            });
        };
        match &obs.data {
            ObsData::Snippet(rep) => {
                self.snippet = Some(rep.clone());
                Ok(Action::Search {
                    query: self.query_after_check(rep),
                })
            }
            ObsData::Search(ids) => {
                self.to_read = ids.iter().take(SECTIONS_TO_READ).cloned().collect();
                Ok(self.read_next())
            }
            ObsData::Section(_) => Ok(self.read_next()),
            ObsData::Failed => Ok(self.answer()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::{AgentConfig, run_agent};
    use crate::docs::Section;
    use crate::tools::Tools;

    fn index() -> Index {
        let s = |id: &str, body: &str| Section {
            id: id.into(),
            doc: id.split('#').next().unwrap().into(),
            doc_title: "Errors".into(),
            heading: "H".into(),
            body: body.into(),
        };
        Index::new(vec![
            s(
                "ce#e0382",
                "E0382 means borrow of moved value. The value was moved and used again later.",
            ),
            s(
                "it#lazy",
                "Iterators are lazy adapters that do nothing until a consumer runs.",
            ),
        ])
    }

    #[test]
    fn finds_code_in_a_question() {
        let (prose, code) = extract_code(
            "why does this fail: let s = String::from(\"hi\"); let t = s; println!(\"{s}\");",
        )
        .unwrap();
        assert_eq!(prose, "why does this fail:");
        assert!(code.starts_with("let s ="));
        let (_, fenced) = extract_code("what is wrong?\n```rust\nfn f() {}\n```").unwrap();
        assert_eq!(fenced, "fn f() {}");
        assert!(extract_code("what does let else do?").is_none());
        assert!(extract_code("how do iterators work").is_none());
    }

    #[test]
    fn plain_question_searches_then_reads_then_answers() {
        let idx = index();
        let mut planner = RulePlanner::new("what are lazy iterator adapters", &idx);
        let mut tools = Tools::new(&idx, None);
        let out = run_agent(
            "what are lazy iterator adapters",
            &mut planner,
            &mut tools,
            &AgentConfig::default(),
        )
        .unwrap();
        let calls: Vec<_> = out
            .trace
            .iter()
            .map(|t| t.call.split('(').next().unwrap().to_string())
            .collect();
        assert_eq!(calls, ["search_docs", "read_section", "answer"]);
        assert_eq!(out.citations, ["it#lazy"]);
        assert!(!out.refused);
    }

    #[test]
    fn code_question_checks_the_snippet_first() {
        let idx = index();
        let q = "why does this fail: let s = String::from(\"hi\"); let t = s; println!(\"{s}\");";
        let mut planner = RulePlanner::new(q, &idx);
        let mut tools = Tools::new(&idx, None);
        let out = run_agent(q, &mut planner, &mut tools, &AgentConfig::default()).unwrap();
        assert!(out.trace[0].call.starts_with("check_snippet"));
        assert!(out.trace[0].result.contains("E0382"));
        assert!(out.trace[1].call.starts_with("search_docs"));
        assert_eq!(out.citations, ["ce#e0382"]);
        assert!(out.answer.contains("fails with E0382"));
    }

    #[test]
    fn an_error_code_in_the_question_is_just_a_search() {
        let idx = index();
        let mut planner = RulePlanner::new("what is E0382", &idx);
        let mut tools = Tools::new(&idx, None);
        let out = run_agent(
            "what is E0382",
            &mut planner,
            &mut tools,
            &AgentConfig::default(),
        )
        .unwrap();
        assert_eq!(out.citations, ["ce#e0382"]);
    }

    #[test]
    fn unrelated_question_is_refused_without_reading() {
        let idx = index();
        let mut planner = RulePlanner::new("what is the capital of France", &idx);
        let mut tools = Tools::new(&idx, None);
        let out = run_agent(
            "what is the capital of France",
            &mut planner,
            &mut tools,
            &AgentConfig::default(),
        )
        .unwrap();
        assert!(out.refused);
        assert!(out.citations.is_empty());
        assert_eq!(out.answer, crate::agent::NOT_IN_DOCS);
        assert_eq!(out.trace.len(), 2, "search, then answer");
    }
}
