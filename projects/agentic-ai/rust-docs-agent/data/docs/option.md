# Option

Rust has no null. A value that may be absent has type `Option<T>`, defined as `Some(value)` or `None`. Because `Option<T>` is a different type from `T`, the compiler forces you to handle the missing case before using the value.

## Working with an Option
Use `match` or `if let` to look inside. Combinators avoid the boilerplate: `map` transforms the inner value, `and_then` chains steps that may also return `None`, `unwrap_or` and `unwrap_or_else` give a default, and `ok_or` converts to a `Result`. `unwrap` panics on `None`, so avoid it in library code.

```rust
fn shout(name: Option<&str>) -> String {
    name.map(|n| n.to_uppercase()).unwrap_or_else(|| "NOBODY".to_string())
}
```

## The question mark on Option
Inside a function that returns `Option`, `?` returns early with `None` when the value is `None` and unwraps it otherwise.

```rust
fn first_even_square(v: &[i32]) -> Option<i32> {
    let n = v.iter().find(|n| **n % 2 == 0)?;
    Some(n * n)
}
```

## let else and let chains
`let ... else` binds a pattern or diverges, which keeps the happy path unindented. It has been stable since Rust 1.65. Let chains, which combine `let` patterns with `&&` conditions in `if` and `while`, are stable in edition 2024 since Rust 1.88.

```rust
fn parse_port(s: &str) -> Option<u16> {
    let Ok(port) = s.parse::<u16>() else {
        return None;
    };
    if let Some(low) = port.checked_sub(1024)
        && low < 100
    {
        return Some(port);
    }
    None
}
```

## Borrowing out of an Option
`as_ref()` turns `&Option<T>` into `Option<&T>` and `as_mut()` gives `Option<&mut T>`, so you can look inside without moving the value out. `take()` replaces the value with `None` and returns the old one.
