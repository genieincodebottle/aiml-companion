---
description: Add a documentation note plus its eval question, then re-run the offline eval
argument-hint: [topic to document]
allowed-tools: Bash(cargo run:*) Bash(cargo test:*) Read Write Edit Glob Grep
---

Add a note about: $ARGUMENTS

1. Read two files in `data/docs/` to match the style: short, plain, one idea per `##` heading.
2. Create `data/docs/<kebab-case-id>.md`. The file name is the doc id. Start with `# Title`, then
   2 to 4 `##` sections. Every fact must be correct for Rust 1.100 and edition 2024.
3. Every ```rust fence must compile and every ```compile_fail,E0xxx fence must fail with that code.
   Use ```rust,ignore for examples that need external crates. `cargo test` checks this.
4. Add at least one question to `data/eval.jsonl` whose answer is in the new note, one JSON object per line:
   `{"question": "...", "expected": ["<doc id>"]}`. Word it the way a learner would, not copied from the note.
5. Run `cargo run -- eval --offline --verbose` and `cargo test`.
6. Report the eval numbers before and after. If a number dropped, do not lower the threshold:
   fix the note wording or the retrieval, and say what you changed.
