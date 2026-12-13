# Testing with cargo

Rust has testing built in. Any function marked `#[test]` is run by `cargo test`, and it passes unless it panics.

## Unit tests
Unit tests live next to the code, in a module marked `#[cfg(test)]` so it is compiled only for tests. `use super::*;` brings the parent module into scope, including private functions, so they can be tested directly.

```rust
pub fn add(a: i32, b: i32) -> i32 {
    a + b
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adds_numbers() {
        assert_eq!(add(2, 2), 4);
    }
}
```

## Assertions
`assert!` checks a boolean, `assert_eq!` and `assert_ne!` compare two values and print both on failure (the values must implement `Debug` and `PartialEq`). All of them accept an extra message with format arguments. A test that should panic is marked `#[should_panic]`. A test can also return `Result<(), E>` and use `?` inside it, and it fails when the result is an `Err`.

## Integration tests and doc tests
Files in the top-level `tests/` directory are integration tests. Each file is compiled as its own crate and can use only the public API of your library. Code blocks in `///` doc comments are compiled and run as doc tests, which keeps documentation examples honest.

## Running tests
`cargo test` runs everything. `cargo test name` runs only the tests whose name contains the text. Tests run in parallel threads, and output from passing tests is hidden. Add `-- --nocapture` to see it, or `-- --test-threads=1` to run them one at a time.
