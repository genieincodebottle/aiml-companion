use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

use rust_docs_agent::agent::{AgentConfig, Outcome};
use rust_docs_agent::config::{Config, Mode, resolve_mode};
use rust_docs_agent::embed::{EmbedCache, refresh};
use rust_docs_agent::eval::{MIN_CITATION_ACCURACY, MIN_RETRIEVAL_HIT_RATE, load_eval, run_eval};
use rust_docs_agent::gemini::{GeminiHttp, LlmClient};
use rust_docs_agent::index::Index;
use rust_docs_agent::{ask_offline, ask_online, build_index, project_root};

#[derive(Parser)]
#[command(
    name = "rust-docs-agent",
    version,
    about = "A Rust docs assistant that does agentic RAG, online with Gemini or fully offline"
)]
struct Cli {
    /// Folder with the Markdown notes (default: data/docs in the project)
    #[arg(long, global = true)]
    docs: Option<PathBuf>,
    /// Where the embedding cache lives (default: .cache/embeddings.json in the project)
    #[arg(long, global = true)]
    cache: Option<PathBuf>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Ask one question
    Ask {
        question: String,
        /// Use Gemini (needs GEMINI_API_KEY)
        #[arg(long)]
        online: bool,
        /// Use the offline rule planner, even if a key is set
        #[arg(long)]
        offline: bool,
        /// Print every tool call
        #[arg(long)]
        trace: bool,
    },
    /// Build or refresh the embedding cache (needs GEMINI_API_KEY)
    Index,
    /// Run data/eval.jsonl and print retrieval hit rate and citation accuracy
    Eval {
        /// Evaluate Gemini instead of the offline planner (needs GEMINI_API_KEY)
        #[arg(long)]
        online: bool,
        #[arg(long)]
        offline: bool,
        /// Print a line for every question
        #[arg(long)]
        verbose: bool,
        /// Fail below this retrieval hit rate (0 to 1)
        #[arg(long, default_value_t = MIN_RETRIEVAL_HIT_RATE)]
        min_hit_rate: f32,
        /// Fail below this citation accuracy (0 to 1)
        #[arg(long, default_value_t = MIN_CITATION_ACCURACY)]
        min_citation: f32,
    },
    /// Run three canned questions offline, with traces
    Demo,
}

const DEMO_QUESTIONS: [&str; 3] = [
    "Why does this fail: let s = String::from(\"hi\"); let t = s; println!(\"{s}\");",
    "What is the difference between iter, iter_mut and into_iter?",
    "How do I use the ? operator in main?",
];

struct Env {
    config: Config,
    index: Index,
    cache_path: PathBuf,
}

impl Env {
    fn client(&self) -> Result<GeminiHttp> {
        let key = self
            .config
            .api_key
            .as_deref()
            .context("GEMINI_API_KEY is not set")?;
        Ok(GeminiHttp::new(key, &self.config.model))
    }

    fn ask(&self, mode: Mode, client: Option<&GeminiHttp>, question: &str) -> Result<Outcome> {
        let cfg = AgentConfig::default();
        match (mode, client) {
            (Mode::Online, Some(c)) => ask_online(&self.index, c as &dyn LlmClient, question, &cfg),
            _ => ask_offline(&self.index, question, &cfg),
        }
    }
}

fn mode_banner(mode: Mode, env: &Env, explicit: bool) -> String {
    match mode {
        Mode::Online => format!(
            "mode: online (Gemini {}, retrieval: {})",
            env.config.model,
            if env.index.has_vectors() {
                "BM25 + embeddings"
            } else {
                "BM25 only, run `index` for hybrid"
            }
        ),
        Mode::Offline if explicit => "mode: offline (rule planner, BM25 only)".to_string(),
        Mode::Offline => {
            "mode: offline (no GEMINI_API_KEY set, rule planner, BM25 only)".to_string()
        }
    }
}

fn print_outcome(outcome: &Outcome, trace: bool) {
    if trace {
        println!("--- trace ---");
        print!("{}", outcome.render_trace());
        if let Some(note) = &outcome.note {
            println!("note: {note}");
        }
        println!("--- answer ---");
    }
    println!("{}", outcome.answer);
    if !outcome.citations.is_empty() {
        println!("\nSources: {}", outcome.citations.join(", "));
    }
}

fn run() -> Result<bool> {
    let cli = Cli::parse();
    let root = project_root();
    let docs_dir = cli.docs.unwrap_or_else(|| root.join("data").join("docs"));
    let cache_path = cli
        .cache
        .unwrap_or_else(|| root.join(".cache").join("embeddings.json"));
    let config = Config::load(&root);
    let mut index = build_index(&docs_dir)?;

    // Hybrid retrieval is used only when the cache matches the current notes exactly.
    if config.api_key.is_some()
        && let Some(cache) = EmbedCache::load(&cache_path)?
        && let Some(vectors) = cache.vectors_for(&index.sections)
    {
        index = index.with_vectors(vectors);
    }
    let env = Env {
        config,
        index,
        cache_path,
    };
    let key_present = env.config.api_key.is_some();

    match cli.command {
        Command::Ask {
            question,
            online,
            offline,
            trace,
        } => {
            let mode = resolve_mode(online, offline, key_present).map_err(anyhow::Error::msg)?;
            println!("{}", mode_banner(mode, &env, online || offline));
            let client = (mode == Mode::Online).then(|| env.client()).transpose()?;
            let outcome = env.ask(mode, client.as_ref(), &question)?;
            print_outcome(&outcome, trace);
            Ok(true)
        }
        Command::Index => {
            let client = env.client()?;
            let old = EmbedCache::load(&env.cache_path)?;
            let (cache, embedded, reused) = refresh(&client, &env.index.sections, old)?;
            cache.save(&env.cache_path)?;
            println!(
                "embedding cache: {embedded} embedded, {reused} reused, {} sections total -> {}",
                env.index.sections.len(),
                env.cache_path.display()
            );
            Ok(true)
        }
        Command::Eval {
            online,
            offline,
            verbose,
            min_hit_rate,
            min_citation,
        } => {
            // Evaluation defaults to offline: it is free and repeatable.
            let mode = if online {
                resolve_mode(true, offline, key_present).map_err(anyhow::Error::msg)?
            } else {
                Mode::Offline
            };
            println!("{}", mode_banner(mode, &env, !online));
            let client = (mode == Mode::Online).then(|| env.client()).transpose()?;
            let items = load_eval(&root.join("data").join("eval.jsonl"))?;
            let report = run_eval(&items, |q| env.ask(mode, client.as_ref(), q))?;

            if verbose {
                for r in &report.rows {
                    let hit = match r.retrieved_hit {
                        Some(true) => "hit ",
                        Some(false) => "MISS",
                        None => "n/a ",
                    };
                    println!(
                        "  retrieval {hit}  citation {}  {}",
                        if r.citation_ok { "ok  " } else { "FAIL" },
                        r.question
                    );
                }
            }
            let hit_rate = report.retrieval_hit_rate();
            let citation = report.citation_accuracy();
            println!(
                "questions: {} ({} covered by the notes, {} not)",
                report.rows.len(),
                report.answerable(),
                report.rows.len() - report.answerable()
            );
            println!(
                "retrieval hit rate: {:.1}%  (threshold {:.0}%)",
                hit_rate * 100.0,
                min_hit_rate * 100.0
            );
            println!(
                "citation accuracy:  {:.1}%  (threshold {:.0}%)",
                citation * 100.0,
                min_citation * 100.0
            );
            let passed = hit_rate >= min_hit_rate && citation >= min_citation;
            println!("{}", if passed { "PASS" } else { "FAIL" });
            Ok(passed)
        }
        Command::Demo => {
            println!("{}\n", mode_banner(Mode::Offline, &env, true));
            for (i, q) in DEMO_QUESTIONS.iter().enumerate() {
                println!(
                    "=== question {} of {} ===\n{q}\n",
                    i + 1,
                    DEMO_QUESTIONS.len()
                );
                let outcome = ask_offline(&env.index, q, &AgentConfig::default())?;
                print_outcome(&outcome, true);
                println!();
            }
            Ok(true)
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::from(2)
        }
    }
}
