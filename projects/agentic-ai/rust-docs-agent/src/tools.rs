//! The tool layer. Both modes use exactly this code: the offline planner and Gemini
//! only differ in how they decide which tool to call next.
//!
//! Tools: `search_docs(query)`, `read_section(id)`, `check_snippet(code)`, `answer(text, citations)`.

use std::collections::HashSet;

use serde_json::{Value, json};

use crate::docs::Section;
use crate::gemini::{EmbedTask, LlmClient};
use crate::index::Index;
use crate::snippet::{self, SnippetReport, Status};

/// How many sections `search_docs` returns.
pub const SEARCH_K: usize = 4;
const MAX_QUERY_CHARS: usize = 300;
/// A tool result sent back to the model is never longer than this.
pub const MAX_OBSERVATION_CHARS: usize = 1_800;

/// What the model (or the planner) asked us to do.
#[derive(Debug, Clone, PartialEq)]
pub enum Action {
    Search {
        query: String,
    },
    Read {
        id: String,
    },
    Check {
        code: String,
    },
    Answer {
        text: String,
        citations: Vec<String>,
    },
    Unknown {
        name: String,
    },
}

impl Action {
    /// Build an action from a function call's name and JSON arguments.
    pub fn from_call(name: &str, args: &Value) -> Action {
        let text = |key: &str| args[key].as_str().unwrap_or_default().to_string();
        match name {
            "search_docs" => Action::Search {
                query: text("query"),
            },
            "read_section" => Action::Read { id: text("id") },
            "check_snippet" => Action::Check { code: text("code") },
            "answer" => Action::Answer {
                text: text("text"),
                citations: args["citations"]
                    .as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|c| c.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default(),
            },
            other => Action::Unknown {
                name: other.to_string(),
            },
        }
    }

    pub fn tool_name(&self) -> &str {
        match self {
            Action::Search { .. } => "search_docs",
            Action::Read { .. } => "read_section",
            Action::Check { .. } => "check_snippet",
            Action::Answer { .. } => "answer",
            Action::Unknown { name } => name,
        }
    }

    /// A short one-line form for the trace, e.g. `search_docs("borrow of moved value")`.
    pub fn label(&self) -> String {
        let arg = match self {
            Action::Search { query } => query.clone(),
            Action::Read { id } => id.clone(),
            Action::Check { code } => code.clone(),
            Action::Answer { citations, .. } => citations.join(", "),
            Action::Unknown { .. } => String::new(),
        };
        format!(
            "{}({:?})",
            self.tool_name(),
            shorten(&arg.replace('\n', " "), 70)
        )
    }
}

/// What a tool sends back, as text for the model plus structured data for the planner.
#[derive(Debug, Clone)]
pub struct Observation {
    pub text: String,
    pub data: ObsData,
}

#[derive(Debug, Clone)]
pub enum ObsData {
    /// Section ids in rank order.
    Search(Vec<String>),
    /// The id of the section that was read.
    Section(String),
    Snippet(SnippetReport),
    /// A tool error (unknown tool, unknown id, empty query).
    Failed,
}

/// Cut `text` to at most `max` characters, adding "..." when something was dropped.
pub fn shorten(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let cut: String = text.chars().take(max.saturating_sub(3)).collect();
    format!("{cut}...")
}

/// The function declarations sent to Gemini. Types are upper case, as in the Gemini docs.
pub fn declarations() -> Value {
    json!([{"functionDeclarations": [
        {
            "name": "search_docs",
            "description": "Search the Rust notes. Returns the best matching sections as id, score and a short preview. Call this first.",
            "parameters": {"type": "OBJECT", "properties": {
                "query": {"type": "STRING", "description": "Keywords or a short question"}
            }, "required": ["query"]}
        },
        {
            "name": "read_section",
            "description": "Read the full text of one section by its id, for example ownership-moves#moves.",
            "parameters": {"type": "OBJECT", "properties": {
                "id": {"type": "STRING", "description": "A section id returned by search_docs"}
            }, "required": ["id"]}
        },
        {
            "name": "check_snippet",
            "description": "Compile a short Rust snippet with rustc (edition 2024, compile only, never run) and return the compiler errors. Use it when the user shares code.",
            "parameters": {"type": "OBJECT", "properties": {
                "code": {"type": "STRING", "description": "Rust code, at most 4000 bytes"}
            }, "required": ["code"]}
        },
        {
            "name": "answer",
            "description": "Give the final answer. Call it exactly once, after reading the sections you need. Cite only section ids you retrieved.",
            "parameters": {"type": "OBJECT", "properties": {
                "text": {"type": "STRING", "description": "The answer, under 150 words"},
                "citations": {"type": "ARRAY", "items": {"type": "STRING"}, "description": "Section ids that support the answer"}
            }, "required": ["text", "citations"]}
        }
    ]}])
}

/// Runs the tools and remembers what the agent has seen.
pub struct Tools<'a> {
    index: &'a Index,
    embedder: Option<&'a dyn LlmClient>,
    /// Section ids that appeared in a search result or were read, in first-seen order.
    /// An answer may only cite ids from this list.
    pub retrieved: Vec<String>,
    /// Section ids that were read, in order.
    pub read: Vec<String>,
    pub snippet: Option<SnippetReport>,
}

impl<'a> Tools<'a> {
    /// `embedder` is `Some` only in online mode with a vector index.
    pub fn new(index: &'a Index, embedder: Option<&'a dyn LlmClient>) -> Self {
        Self {
            index,
            embedder,
            retrieved: Vec::new(),
            read: Vec::new(),
            snippet: None,
        }
    }

    fn note_retrieved(&mut self, id: &str) {
        if !self.retrieved.iter().any(|r| r == id) {
            self.retrieved.push(id.to_string());
        }
    }

    pub fn is_retrieved(&self, id: &str) -> bool {
        self.retrieved.iter().any(|r| r == id)
    }

    /// Run one non-final action. `Answer` is handled by the agent loop, not here.
    pub fn execute(&mut self, action: &Action) -> Observation {
        match action {
            Action::Search { query } => self.search(query),
            Action::Read { id } => self.read_section(id),
            Action::Check { code } => self.check_snippet(code),
            Action::Answer { .. } => failed("answer is handled by the agent loop".into()),
            Action::Unknown { name } => failed(format!(
                "unknown tool {name:?}. Available tools: search_docs, read_section, check_snippet, answer"
            )),
        }
    }

    fn search(&mut self, query: &str) -> Observation {
        let query: String = query.trim().chars().take(MAX_QUERY_CHARS).collect();
        if query.is_empty() {
            return failed("search_docs needs a non-empty query".into());
        }

        // Online with a vector index: embed the query for the hybrid score. If that
        // fails, keep going with keywords only and say so.
        let mut note = String::new();
        let mut query_vec = None;
        if let (Some(client), true) = (self.embedder, self.index.has_vectors()) {
            match client.embed(std::slice::from_ref(&query), EmbedTask::Query) {
                Ok(mut v) if v.len() == 1 => query_vec = v.pop(),
                Ok(_) => note = "(embedding returned no vector, keywords only)\n".into(),
                Err(e) => note = format!("(embedding failed: {e}. keywords only)\n"),
            }
        }

        let hits = self.index.search(&query, query_vec.as_deref(), SEARCH_K);
        if hits.is_empty() {
            return Observation {
                text: format!("{note}no sections matched. Try different keywords."),
                data: ObsData::Search(Vec::new()),
            };
        }
        let mut lines = vec![format!("{note}{} sections matched:", hits.len())];
        let mut ids = Vec::new();
        for (rank, hit) in hits.iter().enumerate() {
            let s = &self.index.sections[hit.idx];
            lines.push(format!(
                "{}. {} (score {:.2}): {}",
                rank + 1,
                s.id,
                hit.score,
                preview(s)
            ));
            ids.push(s.id.clone());
            self.note_retrieved(&s.id);
        }
        Observation {
            text: lines.join("\n"),
            data: ObsData::Search(ids),
        }
    }

    fn read_section(&mut self, id: &str) -> Observation {
        let id = id.trim();
        let Some(section) = self.index.get(id) else {
            return failed(format!(
                "no section with id {id:?}. Use an id from search_docs, like ownership-moves#moves"
            ));
        };
        let text = shorten(
            &format!(
                "[{}] {} / {}\n{}",
                section.id, section.doc_title, section.heading, section.body
            ),
            MAX_OBSERVATION_CHARS,
        );
        let id = section.id.clone();
        self.note_retrieved(&id);
        if !self.read.contains(&id) {
            self.read.push(id.clone());
        }
        Observation {
            text,
            data: ObsData::Section(id),
        }
    }

    fn check_snippet(&mut self, code: &str) -> Observation {
        let report = snippet::check(code);
        let text = match &report.status {
            Status::Compiles => "rustc accepted the snippet: no errors.".to_string(),
            Status::Errors => format!(
                "rustc rejected the snippet. Error codes: {}\n{}",
                if report.codes.is_empty() {
                    "none".into()
                } else {
                    report.codes.join(", ")
                },
                report.output
            ),
            Status::Rejected(reason) => format!("snippet not checked: {reason}"),
        };
        self.snippet = Some(report.clone());
        Observation {
            text: shorten(&text, MAX_OBSERVATION_CHARS),
            data: ObsData::Snippet(report),
        }
    }

    /// The sections that were read, in reading order.
    pub fn read_sections(&self) -> Vec<&Section> {
        self.read
            .iter()
            .filter_map(|id| self.index.get(id))
            .collect()
    }

    /// Keep only citations that were really retrieved, without repeats.
    /// Accepts `[id]`, backticks and trailing punctuation around an id.
    pub fn valid_citations(&self, citations: &[String]) -> Vec<String> {
        let mut seen = HashSet::new();
        citations
            .iter()
            .map(|c| {
                c.trim_matches(|ch: char| "[]`'\" ,.;:()".contains(ch))
                    .to_string()
            })
            .filter(|c| self.is_retrieved(c) && seen.insert(c.clone()))
            .collect()
    }
}

fn failed(message: String) -> Observation {
    Observation {
        text: format!("error: {message}"),
        data: ObsData::Failed,
    }
}

/// The first prose line of a section, as a preview for search results.
fn preview(section: &Section) -> String {
    let mut in_fence = false;
    for line in section.body.lines() {
        if line.trim_start().starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if !in_fence && !line.trim().is_empty() {
            return shorten(line.trim(), 110);
        }
    }
    String::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn index() -> Index {
        let s = |id: &str, heading: &str, body: &str| Section {
            id: id.into(),
            doc: id.split('#').next().unwrap().into(),
            doc_title: "Title".into(),
            heading: heading.into(),
            body: body.into(),
        };
        Index::new(vec![
            s(
                "own#moves",
                "Moves",
                "Assigning a String moves it.\n\n```rust\nlet a = 1;\n```",
            ),
            s("iter#lazy", "Lazy", "Iterators are lazy adapters."),
        ])
    }

    #[test]
    fn from_call_maps_names_and_arguments() {
        let a = Action::from_call("answer", &json!({"text": "hi", "citations": ["a#b", 3]}));
        assert_eq!(
            a,
            Action::Answer {
                text: "hi".into(),
                citations: vec!["a#b".into()]
            }
        );
        assert_eq!(
            Action::from_call("search_docs", &json!({"query": "moves"})),
            Action::Search {
                query: "moves".into()
            }
        );
        assert!(matches!(
            Action::from_call("rm_rf", &json!({})),
            Action::Unknown { .. }
        ));
    }

    #[test]
    fn search_returns_ranked_ids_and_records_them() {
        let idx = index();
        let mut tools = Tools::new(&idx, None);
        let obs = tools.execute(&Action::Search {
            query: "string moves".into(),
        });
        assert!(obs.text.contains("own#moves"));
        assert!(matches!(&obs.data, ObsData::Search(ids) if ids[0] == "own#moves"));
        assert!(tools.is_retrieved("own#moves"));
        assert!(!tools.is_retrieved("iter#lazy"));
    }

    #[test]
    fn search_with_no_match_and_empty_query() {
        let idx = index();
        let mut tools = Tools::new(&idx, None);
        let obs = tools.execute(&Action::Search {
            query: "quantum".into(),
        });
        assert!(matches!(&obs.data, ObsData::Search(ids) if ids.is_empty()));
        let obs = tools.execute(&Action::Search { query: "  ".into() });
        assert!(matches!(obs.data, ObsData::Failed));
    }

    #[test]
    fn read_section_returns_text_and_rejects_unknown_ids() {
        let idx = index();
        let mut tools = Tools::new(&idx, None);
        let obs = tools.execute(&Action::Read {
            id: "iter#lazy".into(),
        });
        assert!(obs.text.contains("lazy adapters"));
        assert_eq!(tools.read, ["iter#lazy"]);
        let obs = tools.execute(&Action::Read {
            id: "nope#nope".into(),
        });
        assert!(obs.text.starts_with("error:"));
    }

    #[test]
    fn citations_must_have_been_retrieved() {
        let idx = index();
        let mut tools = Tools::new(&idx, None);
        tools.execute(&Action::Search {
            query: "string".into(),
        });
        let cites = vec![
            "[own#moves]".to_string(),
            "made#up".to_string(),
            "own#moves".to_string(),
        ];
        assert_eq!(tools.valid_citations(&cites), ["own#moves"]);
    }

    #[test]
    fn tool_results_are_capped() {
        let long = "x".repeat(5000);
        assert!(shorten(&long, MAX_OBSERVATION_CHARS).chars().count() <= MAX_OBSERVATION_CHARS);
    }

    #[test]
    fn declarations_list_the_four_tools() {
        let d = declarations();
        let names: Vec<_> = d[0]["functionDeclarations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|f| f["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            ["search_docs", "read_section", "check_snippet", "answer"]
        );
    }
}
