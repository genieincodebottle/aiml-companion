# Result and the question mark operator

Rust has no exceptions. A function that can fail returns `Result<T, E>`, which is either `Ok(value)` or `Err(error)`. Callers must handle both cases or the compiler warns about the unused `Result`.

## Handling a Result
Use `match` for full control. `unwrap` and `expect` return the success value but panic on an error, so use them in tests, examples and quick scripts, not in library code. `unwrap_or` and `unwrap_or_else` supply a fallback value. `map` and `map_err` transform the success or the error value.

```rust
fn describe(input: &str) -> String {
    match input.parse::<i32>() {
        Ok(n) => format!("number {n}"),
        Err(e) => format!("not a number: {e}"),
    }
}
```

## The question mark operator
The `?` operator applied to a `Result` returns the `Ok` value, or returns early from the current function with the `Err`. On the way out it converts the error with `From::from`, so the function's error type only needs a `From` implementation for the error being propagated.

```rust
use std::num::ParseIntError;

fn parse_double(s: &str) -> Result<i32, ParseIntError> {
    let n: i32 = s.trim().parse()?;
    Ok(n * 2)
}
```

## Where the operator can be used
`?` works only in a function whose return type can absorb the failure: `Result`, `Option`, or another type implementing the right trait. Using it in a function that returns `()` is error E0277, "the `?` operator can only be used in a function that returns `Result` or `Option`".

```compile_fail,E0277
fn broken() {
    let n: i32 = "5".parse()?;
    println!("{n}");
}
```

`main` may also return `Result<(), E>` where `E: Debug`, which lets you use `?` at the top level. A returned `Err` makes the process exit with a failure code.

## Turning an Option into a Result
`Option::ok_or(err)` and `ok_or_else` convert `None` into an `Err`, so a lookup can be followed by `?`.

```rust
fn first_char(s: &str) -> Result<char, String> {
    s.chars().next().ok_or("empty string".to_string())
}
```
