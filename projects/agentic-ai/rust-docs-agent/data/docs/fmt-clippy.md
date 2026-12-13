# rustfmt and clippy

Two tools keep Rust code consistent and catch common mistakes. Both ship with the standard rustup profile and both run through cargo.

## rustfmt
`cargo fmt` rewrites every source file in the standard style, so teams never argue about layout. `cargo fmt --check` changes nothing and exits with a non-zero status when any file would be reformatted, which makes it the right command for continuous integration. Options live in a `rustfmt.toml` file, but the defaults are what most projects use.

## clippy
`cargo clippy` is a linter with several hundred checks for correctness, style, performance and complexity. For example it suggests `.is_empty()` instead of comparing `len()` to zero, and flags needless clones. `cargo clippy --all-targets` also checks tests and examples.

## Making warnings fail the build
By default clippy prints warnings and still exits successfully. To fail on any warning, as CI should, run `cargo clippy --all-targets -- -D warnings`. Everything after the `--` is passed to the lint driver. `-D` means deny, so every warning becomes an error.

## Silencing a lint on purpose
Put `#[allow(clippy::lint_name)]` on the smallest item that needs it and add a comment saying why. Prefer fixing the code. `cargo clippy --fix` applies the suggestions that are machine-applicable, and `cargo fix` applies compiler suggestions.

## A typical pre-commit routine
Run `cargo fmt`, then `cargo clippy --all-targets -- -D warnings`, then `cargo test`. If all three pass, the change is ready to review.
