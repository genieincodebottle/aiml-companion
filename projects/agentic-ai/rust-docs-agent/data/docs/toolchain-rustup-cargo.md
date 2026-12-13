# Toolchain: rustup, rustc and cargo

Rust is installed and updated with `rustup`. It installs the compiler `rustc`, the build tool and package manager `cargo`, and the standard library docs. In daily work you almost always call `cargo`, and cargo calls `rustc` for you.

## rustup
`rustup update` upgrades to the latest stable release, which is the channel you should use unless you need a feature that is only on nightly. `rustup toolchain list` shows what is installed and `rustup component add clippy rustfmt` adds the linter and the formatter if your profile lacks them. A `rust-toolchain.toml` file in a project pins the channel for everyone who builds it.

## Editions
An edition is an opt-in set of language changes that stays compatible with older code, because crates of different editions can be linked together. The editions are 2015, 2018, 2021 and 2024. Edition 2024 shipped with Rust 1.85, and `cargo new` uses it by default since then. Set it in `Cargo.toml` with `edition = "2024"`, or run `cargo fix --edition` to migrate.

## Edition 2024 highlights
Highlights include: `gen` is a reserved keyword, `extern` blocks must be written `unsafe extern`, `std::env::set_var` and `remove_var` are `unsafe` functions, the lint `static_mut_refs` denies references to `static mut` by default, `unsafe_op_in_unsafe_fn` warns by default, return-position `impl Trait` captures all in-scope lifetimes, and new projects use cargo resolver version 3. See the Edition Guide for the complete list.

## Everyday cargo commands
`cargo new name` creates a binary project and `cargo new name --lib` a library. `cargo check` type-checks without producing a binary, which is the fastest feedback loop. `cargo build` compiles in debug mode and `cargo build --release` compiles with optimizations. `cargo run` builds and runs. `cargo test` runs the tests. `cargo doc --open` builds the documentation and opens it. `cargo add crate_name` adds a dependency to `Cargo.toml` and `cargo tree` shows the dependency graph.

## Cargo.toml and Cargo.lock
`Cargo.toml` lists the package metadata and the dependencies with version requirements. `Cargo.lock` records the exact versions that were resolved. Commit `Cargo.lock` for applications so everyone builds the same dependency versions. Binaries go in `src/main.rs`, libraries in `src/lib.rs`, and extra binaries in `src/bin/`.
