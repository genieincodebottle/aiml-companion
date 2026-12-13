---
description: Run the offline eval and explain any miss
allowed-tools: Bash(cargo run:*) Read Grep
---

Run `cargo run -- eval --offline --verbose` from the project root.

Report retrieval hit rate and citation accuracy. For every row marked MISS or FAIL, run
`cargo run -- ask "<that question>" --offline --trace` and explain in one or two sentences why it failed
(wrong section ranked first, no sentence matched, a stopword fooled the search). Do not change
the thresholds in `src/eval.rs` to make a run pass.
