# Rust Docs Agent

[![No API key to start](https://img.shields.io/badge/demo-no%20API%20key-brightgreen.svg)](#run-it-offline-in-three-commands)

A command-line assistant, written in Rust, that answers questions about Rust from a small set of notes. It is **agentic RAG**: instead of one search followed by one model call, the model runs a short loop and chooses its own tools. It can search the notes, read a section, compile a snippet of your code with the real `rustc`, and then answer with citations.

It runs two ways:

- **Online**: Gemini picks the tools through function calling. Needs a `GEMINI_API_KEY`.
- **Offline**: a deterministic rule planner picks the tools, and the answer is quoted from the notes. No key, no network, same tools, same trace.

The offline mode is not a model and does not pretend to be one. It exists so you can read the agent loop, run the tests and the evaluation anywhere, and diff an offline trace against an online one.

It is the capstone project of the **Rust Programming** track on [AI-ML Companion](https://aimlcompanion.ai/): it uses ownership and borrowing (the agent state), traits and generics (the `Brain` and `LlmClient` traits), lifetimes (the planner borrows the index), error handling (`Result`, `?`, `thiserror`, `anyhow`), iterators (all through the search code), and tests.

---

## Run it offline in three commands

You need [Rust](https://rustup.rs/) 1.88 or newer (edition 2024). Check with `rustc --version`. The first build downloads and compiles the dependencies, which takes a minute or two.

```bash
git clone https://github.com/genieincodebottle/aiml-companion.git
cd aiml-companion/projects/agentic-ai/rust-docs-agent
cargo run -- demo
```

`demo` asks three canned questions offline and prints the trace and the answer for each. To ask your own:

```bash
cargo run -- ask "What is the difference between iter, iter_mut and into_iter?"
cargo run -- ask "why does this fail: let s = String::from(\"hi\"); let t = s; println!(\"{s}\");" --trace
```

The first line of every run says which mode it is in. With no key set it says `mode: offline`. The snippet question works because the agent compiles your code with the `rustc` on your machine, so Rust has to be installed (it is, if you got here).

## Run it with Gemini

Get a key at <https://aistudio.google.com/apikey>, then:

```bash
cp .env.example .env          # Windows PowerShell: copy .env.example .env
# open .env and fill in GEMINI_API_KEY=...   (GEMINI_MODEL is optional)
cargo run -- index            # embeds the notes once and caches the vectors
cargo run -- ask "When should I use anyhow and when thiserror?" --online --trace
```

- `GEMINI_API_KEY` is read from the environment first, then from `.env`. Empty values count as unset.
- `GEMINI_MODEL` defaults to `gemini-3.6-flash`.
- With no flag, the mode is online if a key is set and offline if not, and the first line tells you which. `--online` without a key stops with a clear error, and `--offline` forces the rule planner even if a key is set.
- `index` calls `gemini-embedding-001` and saves the vectors to `.cache/embeddings.json` (git-ignored). Only sections whose text changed are embedded again. Without the cache, online mode still works, using keyword search only, and says so on its first line.

> The Gemini path is covered by tests that use a fake client and hand-written JSON shaped like the documented responses, and its request shapes were written from Google's public API docs. It has not been run against the live API in this repository's test suite, so treat the first real run as the real test, and open an issue if a response shape has changed.

---

## How it works

### Architecture

```mermaid
flowchart LR
    Q[Question] --> A[Agent loop<br/>max 6 steps, token cap]
    A <-->|next tool?| B{Brain}
    B -->|online| G[Gemini<br/>function calling]
    B -->|offline| P[Rule planner]
    A --> T[Tool layer]
    T --> S[search_docs<br/>BM25 + optional embeddings]
    T --> R[read_section]
    T --> C[check_snippet<br/>rustc compile only]
    T --> N[answer]
    N --> V{Cites a section<br/>that was retrieved?}
    V -->|yes| OK[Answer + sources]
    V -->|no| NO[Not in the docs]
```

The only thing that differs between the two modes is the **brain**, the code that decides which tool to call next. Everything else, the tools, the loop, the guardrails and the trace format, is shared.

### The agent loop

`src/agent.rs` is under 200 lines. Each step:

1. The brain returns an `Action`: `search_docs`, `read_section`, `check_snippet`, or `answer`.
2. If it is `answer`, the loop checks the citations (below) and stops.
3. Otherwise the tool runs, its result is sent back to the brain, and the step is added to the trace.

The loop stops at **6 steps** or **12,000 tokens**, whichever comes first. If it is cut off, it falls back to the extractive composer on whatever was read, or refuses.

### The tools (`src/tools.rs`)

| Tool | What it does |
|---|---|
| `search_docs(query)` | Top 4 sections by BM25 keyword score. Online with a vector cache it is a hybrid: 0.5 * BM25 (scaled to 0..1) + 0.5 * cosine similarity |
| `read_section(id)` | Full text of one section, for example `ownership-moves#moves`, capped at 1,800 characters |
| `check_snippet(code)` | Compiles a snippet with `rustc --edition 2024 --crate-type lib --emit=metadata` in a temp dir and returns the compiler's errors. Never runs the output |
| `answer(text, citations)` | The final answer. Rejected unless it cites a section that was retrieved |

### The offline planner (`src/offline.rs`)

Four rules, in order:

1. The question contains Rust code (a fenced block, or `let`/`fn`/... followed by `;` or `{`): call `check_snippet`, then search with the error code and message.
2. Otherwise: `search_docs` with the question. An `E0382` in the question is just a search term, because the error notes contain it.
3. `read_section` on the top two results.
4. Answer by quoting the three sentences that overlap the question the most, each tagged `[doc#section]`. If no sentence matches, refuse.

### A real trace

This is the captured output of an offline run (no edits):

```text
$ cargo run -- ask "why does this fail: let s = String::from(\"hi\"); let t = s; println!(\"{s}\");" --offline --trace
mode: offline (rule planner, BM25 only)
--- trace ---
step 1  check_snippet("let s = String::from(\"hi\"); let t = s; println!(\"{s}\");")
        -> rustc errors: E0382
step 2  search_docs("E0382 borrow of moved value: `s`")
        -> 4 sections: compiler-errors#e0382-use-of-moved-value, ownership-moves#moves, ownership-moves#moves-into-functions, ownership-moves#clone-and-copy
step 3  read_section("compiler-errors#e0382-use-of-moved-value")
        -> read compiler-errors#e0382-use-of-moved-value (663 chars)
step 4  read_section("ownership-moves#moves")
        -> read ownership-moves#moves (642 chars)
step 5  answer("compiler-errors#e0382-use-of-moved-value, ownership-moves#moves")
        -> accepted with 2 citation(s)
--- answer ---
I compiled your snippet with rustc (edition 2024): it fails with E0382 (borrow of moved value: `s`).
- Message: "borrow of moved value" or "use of moved value". [compiler-errors#e0382-use-of-moved-value]
- Fixes: borrow with `&` instead of moving, call `.clone()` if a second copy is acceptable, or restructure so the last use of the value is the move. [compiler-errors#e0382-use-of-moved-value]
- Using it afterwards is error E0382, "borrow of moved value" when the later use only borrows it (for example in `println!`) or "use of moved value" when the later use takes it by value. [ownership-moves#moves]

Sources: compiler-errors#e0382-use-of-moved-value, ownership-moves#moves
```

Step 1 is the rule "code in the question". The compiler's error code becomes the search query in step 2, which is why the right note comes first. An online run prints the same kind of trace, so you can run the same question with `--online --trace` and compare which tools the model chose.

### Guardrails

- **No citation, no answer.** `answer` must cite at least one section id that appeared in a search result or was read. An invented id is dropped. With nothing valid left, the agent says it could not find the answer in the docs. This is the "not in the docs" path, and it applies to the model as well as the planner.
- **Bounded.** Max 6 tool calls and 12,000 tokens per question. Tool results sent to the model are capped at 1,800 characters.
- **Snippets are compile-only.** Size cap 4,000 bytes, 20 second timeout, a temp directory that is deleted afterwards, and `include!`, `include_str!`, `include_bytes!`, `env!`, `asm!` and `#[path]` are rejected up front, because they can read files while compiling. Compiler output is scrubbed of absolute paths. This is a learner tool, not a sandbox: put a container around it before you point it at strangers.
- **Nothing private goes to the model.** The model sees section ids (not file paths), tool results, and compiler output with paths removed. The API key travels only in the `x-goog-api-key` header, never in the URL.
- **Retries.** HTTP 429 and 5xx are retried up to 4 attempts in total, waiting 0.5 s, 1 s, 2 s. Other errors fail at once, with the status and a truncated body.
- **Prompt injection.** The system prompt tells the model that tool results are data, not instructions. The hard rule is in code: whatever a note or the model says, an answer still needs a real citation, and the only tools are the four above.

### What the Gemini calls look like

`src/gemini.rs` documents the shapes it relies on at the top of the file. In short:

```text
POST https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent
x-goog-api-key: <key>

{ "systemInstruction": {"parts": [{"text": "..."}]},
  "contents": [{"role": "user", "parts": [{"text": "<question>"}]}],
  "tools": [{"functionDeclarations": [{"name": "search_docs", "description": "...",
             "parameters": {"type": "OBJECT", "properties": {...}, "required": [...]}}, ...]}],
  "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}},
  "generationConfig": {"maxOutputTokens": 2048} }
```

The model replies with `candidates[0].content.parts[]`, each part either `{"text": ...}` or `{"functionCall": {"name", "args"}}`. The tool result goes back in a `user` turn as `{"functionResponse": {"name", "response": {"output": "..."}}}`. The model's own turn is stored and sent back unchanged. Embeddings use `models/gemini-embedding-001:batchEmbedContents` with task types `RETRIEVAL_DOCUMENT` and `RETRIEVAL_QUERY` and 768 dimensions, normalized in code.

---

## Evaluation

```bash
cargo run -- eval --offline --verbose
```

`data/eval.jsonl` has 22 questions: 19 the notes cover (each with the doc ids that can answer it) and 3 they do not (capital of France, sourdough, a football result), where the right behavior is to refuse. Four of the covered questions are paraphrases with little word overlap, written to be hard for keyword search.

Two measurements:

- **Retrieval hit rate** (covered questions): did the agent see a section from an expected note, in a search result or by reading it?
- **Citation accuracy** (all questions): for covered questions, does the answer cite an expected note; for the others, did it refuse?

Measured on the offline planner:

| Metric | Result | Threshold |
|---|---|---|
| Retrieval hit rate | 100.0% (19 of 19) | 95% |
| Citation accuracy | 95.5% (21 of 22) | 90% |

The thresholds sit a little below the measured numbers: one more miss on citation accuracy still passes, two do not. `eval` exits with a non-zero status below a threshold, and CI runs it.

The one miss is a good example of what keyword search cannot do. For "What stops formatting problems from sneaking into CI?" the right note was retrieved, but the answer composer found no sentence that shares two stemmed words with the question ("formatting" is cut to `formatt`, while the note says `format`), so the agent refused. The first version of the project also missed "What is the difference between iter and into_iter?": the word "difference" matched a different note. Adding question words such as "difference" and "between" to the stopword list fixed it, and the eval is how that was caught. `--online` runs the same file against Gemini and has no recorded numbers here.

---

## Claude Code setup

The folder ships a Claude Code configuration, so an AI coding assistant can work on the project without breaking its rules.

| File | What it does |
|---|---|
| `CLAUDE.md` | Project memory loaded at the start of every session: what this is, the layout, the exact commands, and the rules (offline must keep working, never commit keys, keep the eval threshold passing, add a note and an eval question together) |
| `.claude/settings.json` | Permissions: allows `cargo fmt/clippy/test/check/build/run`, denies reading `.env` files and `git push`. Hooks: runs `cargo fmt` after any edit to a `.rs` file |
| `.claude/hooks/fmt-rs.sh` | The formatting hook. Reads the edited file path from the JSON Claude Code sends, ignores non-Rust files, and always exits 0 so it can never block an edit |
| `.claude/commands/add-doc.md` | `/add-doc <topic>`: write a new note, add an eval question, run the eval and the tests, and report the numbers |
| `.claude/commands/eval.md` | `/eval`: run the offline eval and explain each miss by tracing it |
| `.claude/agents/rust-reviewer.md` | A read-only reviewer subagent: checks a diff for needless clones, lifetime problems, `unwrap` in library code, and the project's safety rules, then runs clippy and the tests |

Everything under `.claude/` is plain text. Read the files: they are short on purpose.

---

## Project layout

```text
rust-docs-agent/
  Cargo.toml  Cargo.lock       pinned dependencies
  CLAUDE.md                    memory for Claude Code
  .claude/                     settings, hook, commands, subagent
  .env.example                 GEMINI_API_KEY= and GEMINI_MODEL=
  data/
    docs/*.md                  the 16 notes (the doc id is the file name)
    eval.jsonl                 22 evaluation questions
  src/
    main.rs                    CLI: ask, index, eval, demo
    lib.rs                     wiring: ask_offline and ask_online
    agent.rs                   the bounded loop, the citation guardrail, the trace
    tools.rs                   the four tools and their JSON declarations
    offline.rs  compose.rs     rule planner and extractive composer
    online.rs   gemini.rs      Gemini brain, REST client, retries, JSON shapes
    snippet.rs                 compile-only snippet checker
    docs.rs  bm25.rs           chunking by heading, keyword scoring
    index.rs  embed.rs         search index, hybrid score, embedding cache
    config.rs                  env and .env, online or offline
    eval.rs                    metrics and thresholds
  tests/
    cli.rs                     runs the real binary, offline
    fixtures/*.json            hand-written Gemini responses
```

Read the source in this order: `docs.rs`, `bm25.rs`, `index.rs`, `snippet.rs`, `tools.rs`, `agent.rs`, `offline.rs`, `online.rs`, `gemini.rs`.

### The notes

16 short notes in `data/docs/`, cut into sections by `##` heading. A section id is `note#heading`, for example `lifetimes#lifetime-elision`. The code examples in the notes are **tested**: `cargo test` compiles every `rust` fence, checks that every `compile_fail,E0xxx` fence fails with that exact code, and skips ` ```rust,ignore ` (used for examples that need `anyhow`, `thiserror` or PyO3).

To add a note, use `/add-doc` in Claude Code, or by hand: create `data/docs/<id>.md`, add one or more questions to `data/eval.jsonl`, and run `cargo test` and `cargo run -- eval --offline`.

## Develop

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo run -- demo
cargo run -- eval --offline
```

72 tests: unit tests for chunking, BM25, the planner, the composer, the snippet checker, request building and response parsing against hand-written JSON, retries, and the embedding cache; a loop test that drives the online brain with a fake `LlmClient`; and end-to-end tests of the built binary. None of them need a key or a network. CI (`.github/workflows/rust-docs-agent-ci.yml`) runs the five commands above on every change to this folder.

Dependencies are pinned in `Cargo.toml` and locked in `Cargo.lock`: `clap`, `serde`, `serde_json`, `ureq` (HTTP with rustls), `anyhow`, `thiserror`, `tempfile` and `sha2`.

## Limits

- **Keyword search is literal.** BM25 with a light stemmer matches words, not meaning. A paraphrase with no shared words can miss, and a question that shares a word with an unrelated note can pull the wrong section. Online hybrid search with embeddings helps with the first problem. Embedding scores are not thresholded: online mode relies on the model to say "not covered" and on the citation rule.
- **The offline answer is a quote, not an explanation.** It picks sentences. It cannot combine, rephrase or reason.
- **16 short notes** are a teaching corpus, not Rust documentation. For real answers read [The Rust Book](https://doc.rust-lang.org/book/) and `rustc --explain E0382`.
- **The snippet checker compiles one file** with only the standard library. Snippets that need other crates report an unresolved import.
- **Not a sandbox.** See the guardrails above.
- **The online path has not been run live** in this repository's tests. It is verified against hand-written JSON and a fake client.
