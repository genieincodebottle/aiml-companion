# Rust docs agent

A Rust CLI that answers questions about Rust from a small set of Markdown notes, using an agent loop (agentic RAG).
With `GEMINI_API_KEY` set, Gemini picks the tools. Without a key, a deterministic rule planner picks them, so everything
(including the eval and CI) runs offline.

## Layout

- `src/main.rs`: clap CLI (`ask`, `index`, `eval`, `demo`)
- `src/agent.rs`: the bounded loop and the "must cite a retrieved section" guardrail
- `src/tools.rs`: `search_docs`, `read_section`, `check_snippet`, `answer` (shared by both modes)
- `src/offline.rs` + `src/compose.rs`: rule planner and extractive answer composer
- `src/online.rs` + `src/gemini.rs`: Gemini function calling, REST client, retries
- `src/snippet.rs`: compile-only snippet checker (`rustc --edition 2024 --emit=metadata`)
- `src/bm25.rs`, `src/index.rs`, `src/embed.rs`: keyword search, hybrid score, embedding cache
- `data/docs/*.md`: the notes. `data/eval.jsonl`: eval questions. `tests/`: integration tests and JSON fixtures

## Commands (run from this folder)

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo run -- demo
cargo run -- eval --offline
cargo run -- ask "why does this fail: let s = String::from(\"hi\"); let t = s; println!(\"{s}\");" --offline --trace
```

## Rules

- Offline mode must keep working with no key and no network. Never make a test or the eval need a key.
- Never commit keys. `.env` is ignored; only `.env.example` is committed. Do not read `.env`.
- The API key goes only in the `x-goog-api-key` header, never in a URL, a log line or a trace.
- Keep the offline eval above its thresholds (`MIN_RETRIEVAL_HIT_RATE` and `MIN_CITATION_ACCURACY` in `src/eval.rs`).
  Do not lower a threshold to make a run pass; fix the note or the retrieval instead.
- Add a doc note and an eval question together (use `/add-doc`). Notes must be correct for Rust 1.100 and edition 2024.
  Code fences are compiled by `cargo test`: `rust` must compile, `compile_fail,E0xxx` must fail with that code.
- `check_snippet` stays compile-only, with its size cap and timeout. Never run code from a question.
- Library code (`src/` except `main.rs`) returns `Result`; no `unwrap()` on paths that can fail at runtime.
- No em dashes or en dashes in any file. Plain ASCII quotes.

## Claude Code setup in `.claude/`

- `settings.json`: allows the cargo commands, denies reading `.env` files, runs `cargo fmt` after `.rs` edits
- `hooks/fmt-rs.sh`: the formatting hook (fails soft)
- `commands/add-doc.md` (`/add-doc`) and `commands/eval.md` (`/eval`)
- `agents/rust-reviewer.md`: reviews diffs for borrow, lifetime and error-handling problems
