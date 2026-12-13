//! The agent loop. A "brain" (Gemini or the offline rule planner) picks the next tool,
//! the loop runs it, and the result goes back to the brain. The loop is bounded: at most
//! `max_steps` tool calls and `max_tokens` tokens, and an answer needs a real citation.

use anyhow::Result;

use crate::compose::compose;
use crate::tools::{Action, ObsData, Observation, Tools, shorten};

/// The answer given when the notes do not cover the question.
pub const NOT_IN_DOCS: &str = "I could not find this in the docs, so I will not guess. Try different keywords, or add a note to data/docs/.";

pub struct AgentConfig {
    /// Hard cap on tool calls, including the final `answer` call.
    pub max_steps: usize,
    /// Hard cap on model tokens for one question (online mode counts real usage).
    pub max_tokens: u32,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            max_steps: 6,
            max_tokens: 12_000,
        }
    }
}

/// Whatever decides the next tool call: Gemini online or the rule planner offline.
pub trait Brain {
    /// `last` is the result of the previous call (`None` on the first step).
    fn next_action(&mut self, last: Option<&Observation>) -> Result<Action>;
    /// Tokens spent so far (0 for the offline planner).
    fn tokens_used(&self) -> u32 {
        0
    }
}

/// One line of the trace.
#[derive(Debug, Clone)]
pub struct TraceStep {
    pub step: usize,
    pub call: String,
    pub result: String,
}

#[derive(Debug, Clone)]
pub struct Outcome {
    pub answer: String,
    pub citations: Vec<String>,
    /// True when the agent declined to answer ("not in the docs").
    pub refused: bool,
    /// Why the loop ended early, when it did.
    pub note: Option<String>,
    pub trace: Vec<TraceStep>,
    /// Every section id that was shown to the agent.
    pub retrieved: Vec<String>,
    pub tokens: u32,
}

impl Outcome {
    /// Build the final result. `answer` is `Some((text, citations))` for a cited answer
    /// and `None` for the "not in the docs" refusal.
    fn finish(
        tools: &Tools,
        trace: Vec<TraceStep>,
        tokens: u32,
        note: Option<String>,
        answer: Option<(String, Vec<String>)>,
    ) -> Outcome {
        let (answer, citations) = answer.unwrap_or_else(|| (NOT_IN_DOCS.to_string(), Vec::new()));
        Outcome {
            refused: citations.is_empty(),
            answer,
            citations,
            note,
            trace,
            retrieved: tools.retrieved.clone(),
            tokens,
        }
    }

    /// The trace as printed by `--trace`. Identical format in both modes.
    pub fn render_trace(&self) -> String {
        let mut out = String::new();
        for t in &self.trace {
            out.push_str(&format!("step {}  {}\n", t.step, t.call));
            out.push_str(&format!("        -> {}\n", t.result));
        }
        out
    }
}

/// One line that says what a tool returned.
fn summarize(obs: &Observation) -> String {
    match &obs.data {
        ObsData::Search(ids) if ids.is_empty() => "no sections matched".to_string(),
        ObsData::Search(ids) => format!("{} sections: {}", ids.len(), ids.join(", ")),
        ObsData::Section(id) => format!("read {id} ({} chars)", obs.text.chars().count()),
        ObsData::Snippet(rep) => match &rep.status {
            crate::snippet::Status::Compiles => "compiles, no errors".to_string(),
            crate::snippet::Status::Errors => {
                format!("rustc errors: {}", rep.codes.join(", "))
            }
            crate::snippet::Status::Rejected(r) => format!("not checked: {r}"),
        },
        ObsData::Failed => shorten(&obs.text.replace('\n', " "), 100),
    }
}

pub fn run_agent(
    question: &str,
    brain: &mut dyn Brain,
    tools: &mut Tools,
    cfg: &AgentConfig,
) -> Result<Outcome> {
    let mut trace: Vec<TraceStep> = Vec::new();
    let mut last: Option<Observation> = None;

    for step in 1..=cfg.max_steps {
        if brain.tokens_used() > cfg.max_tokens {
            let note = format!("token budget of {} reached", cfg.max_tokens);
            return Ok(fallback(question, tools, trace, brain.tokens_used(), note));
        }

        let action = brain.next_action(last.as_ref())?;

        if let Action::Answer { text, citations } = &action {
            // The guardrail: an answer must cite at least one section that was retrieved.
            let valid = tools.valid_citations(citations);
            let accepted = !text.trim().is_empty() && !valid.is_empty();
            trace.push(TraceStep {
                step,
                call: action.label(),
                result: if accepted {
                    format!("accepted with {} citation(s)", valid.len())
                } else {
                    "refused: no answer text or no citation from the retrieved sections".to_string()
                },
            });
            let answer = accepted.then(|| (text.trim().to_string(), valid));
            return Ok(Outcome::finish(
                tools,
                trace,
                brain.tokens_used(),
                None,
                answer,
            ));
        }

        let obs = tools.execute(&action);
        trace.push(TraceStep {
            step,
            call: action.label(),
            result: summarize(&obs),
        });
        last = Some(obs);
    }

    let note = format!("step limit of {} reached", cfg.max_steps);
    Ok(fallback(question, tools, trace, brain.tokens_used(), note))
}

/// When the loop is cut off, answer from whatever was read, using the extractive
/// composer, or refuse if that has nothing to quote.
fn fallback(
    question: &str,
    tools: &Tools,
    trace: Vec<TraceStep>,
    tokens: u32,
    note: String,
) -> Outcome {
    let sections = tools.read_sections();
    match compose(question, &sections, tools.snippet.as_ref()) {
        Some(c) => {
            let note = format!("{note}; answered from the sections read");
            Outcome::finish(
                tools,
                trace,
                tokens,
                Some(note),
                Some((c.text, c.citations)),
            )
        }
        None => Outcome::finish(tools, trace, tokens, Some(note), None),
    }
}
