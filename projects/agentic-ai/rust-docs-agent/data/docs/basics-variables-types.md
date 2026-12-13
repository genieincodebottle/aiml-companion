# Basics: variables, types and control flow

Rust is statically typed with strong inference. This note covers the building blocks you meet in the first week.

## Variables and mutability
Variables are immutable by default. Assigning twice to an immutable variable is error E0384, "cannot assign twice to immutable variable". Add `mut` to allow changes. Shadowing with a new `let` creates a new variable with the same name and may change its type. A `const` is always immutable, must have a type annotation, and is evaluated at compile time.

```compile_fail,E0384
fn immutable() {
    let x = 5;
    x = 6;
    println!("{x}");
}
```

```rust
fn shadowing() {
    let spaces = "   ";
    let spaces = spaces.len();
    let mut total = 0;
    total += spaces;
    println!("{total}");
}

const MAX_POINTS: u32 = 100_000;
```

## Scalar and compound types
Scalars are integers (`i8` to `i128`, `u8` to `u128`, `isize` and `usize`), floats (`f32`, `f64`), `bool` and `char`. Integers default to `i32` and floats to `f64`. A `char` is four bytes and holds a Unicode scalar value. Tuples group values of different types and arrays have a fixed length known at compile time. Use `as` for numeric casts. Integer overflow panics in debug builds and wraps in release builds unless you use methods such as `checked_add` or `wrapping_add`.

## Control flow
`if` is an expression, so it can produce a value, and its condition must be a `bool`. Loops are `loop`, `while` and `for`; `for x in 0..n` iterates a range. `match` compares a value against patterns and must be exhaustive, which means every possible case is handled, and `_` matches anything left.

```rust
fn classify(n: i32) -> &'static str {
    match n {
        0 => "zero",
        x if x < 0 => "negative",
        1..=9 => "small",
        _ => "large",
    }
}
```

## Structs and enums
A struct groups named fields and methods go in an `impl` block. An enum is a type that is one of several variants, and each variant can carry data. `Option` and `Result` are ordinary enums.

```rust
struct Point {
    x: f64,
    y: f64,
}

impl Point {
    fn distance_from_origin(&self) -> f64 {
        (self.x * self.x + self.y * self.y).sqrt()
    }
}

enum Shape {
    Circle(f64),
    Rect { w: f64, h: f64 },
}
```
