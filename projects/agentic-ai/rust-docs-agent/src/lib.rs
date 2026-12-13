//! Rust docs assistant: agentic RAG over a small set of Markdown notes.
//!
//! The same tool layer and the same agent loop run in two modes:
//! - online: Gemini picks the tools (function calling)
//! - offline: a deterministic rule planner picks the tools
//!
//! Read the modules in this order: `docs`, `bm25`, `index`, `snippet`, `tools`,
//! `agent`, `offline`, `online`, `gemini`.

pub mod agent;
pub mod bm25;
pub mod compose;
pub mod config;
pub mod docs;
pub mod embed;
pub mod eval;
pub mod gemini;
pub mod index;
pub mod offline;
pub mod online;
pub mod snippet;
pub mod tools;

use std::path::{Path, PathBuf};

use anyhow::Result;

use crate::agent::{AgentConfig, Outcome, run_agent};
use crate::gemini::LlmClient;
use crate::index::Index;
use crate::offline::RulePlanner;
use crate::online::GeminiBrain;
use crate::tools::Tools;

/// The folder that holds `data/`. The current directory wins, so the project works when
/// you run it from its own folder; otherwise the folder cargo compiled it from.
pub fn project_root() -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_default();
    if cwd.join("data").join("docs").is_dir() {
        cwd
    } else {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    }
}

/// Load the notes in `docs_dir` and build the keyword index (no vectors yet).
pub fn build_index(docs_dir: &Path) -> Result<Index> {
    Ok(Index::new(docs::load_docs(docs_dir)?))
}

/// Offline mode: a rule planner drives the tools. No network, no key.
pub fn ask_offline(index: &Index, question: &str, cfg: &AgentConfig) -> Result<Outcome> {
    let mut tools = Tools::new(index, None);
    let mut brain = RulePlanner::new(question, index);
    run_agent(question, &mut brain, &mut tools, cfg)
}

/// Online mode: the model behind `client` drives the tools with function calling.
pub fn ask_online(
    index: &Index,
    client: &dyn LlmClient,
    question: &str,
    cfg: &AgentConfig,
) -> Result<Outcome> {
    let mut tools = Tools::new(index, Some(client));
    let mut brain = GeminiBrain::new(client, question);
    run_agent(question, &mut brain, &mut tools, cfg)
}
