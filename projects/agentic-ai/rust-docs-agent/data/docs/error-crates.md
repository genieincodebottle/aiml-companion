# Error handling crates: thiserror and anyhow

The standard library gives you `Result` and the `std::error::Error` trait. Two small crates remove the boilerplate. The usual rule of thumb: use `thiserror` in libraries and `anyhow` in applications.

## thiserror for libraries
A library should return a specific error type so callers can match on the cause. `thiserror` derives `std::error::Error` and `Display` from attributes. `#[error("...")]` writes the message, and `#[from]` also generates a `From` impl, which lets `?` convert the source error automatically.

```rust,ignore
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("could not read the file: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid port: {0}")]
    Port(#[from] std::num::ParseIntError),
    #[error("missing key {0}")]
    Missing(String),
}
```

## anyhow for applications
In an application you rarely match on error types. You want to add context and print a readable chain. `anyhow::Result<T>` is `Result<T, anyhow::Error>` and accepts any error through `?`. The `Context` trait adds `.context("what we were doing")` to a `Result`, `anyhow!` builds an ad hoc error, and `bail!` returns early with one.

```rust,ignore
use anyhow::{bail, Context, Result};

fn load(path: &str) -> Result<String> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading {path}"))?;
    if text.is_empty() {
        bail!("{path} is empty");
    }
    Ok(text)
}
```

## Box dyn Error
`Box<dyn std::error::Error>` is the dependency-free alternative to `anyhow::Error` for small programs. It accepts any error through `?` but has no context method and no backtrace support.

## Choosing
Library code that other crates depend on: define an enum with `thiserror`. Binary code at the edge of the program: return `anyhow::Result` from `main` and let it print the chain. A common layout is a library crate with `thiserror` errors and a thin binary on top that uses `anyhow`.
