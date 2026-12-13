# Lifetimes

A lifetime is the span of code during which a reference is valid. Most of the time the compiler infers them. You write lifetime annotations only when the compiler cannot tell how the lifetimes of several references relate.

## What annotations do
An annotation such as `'a` does not change how long any value lives. It names a relationship so the borrow checker can verify it: "the returned reference is valid for as long as both inputs are". A reference never lives longer than the value it points to.

## Annotating functions
A function that returns a reference derived from more than one input needs explicit lifetimes. Without them the compiler reports E0106, "missing lifetime specifier".

```compile_fail,E0106
fn longest(a: &str, b: &str) -> &str {
    if a.len() > b.len() { a } else { b }
}
```

```rust
fn longest<'a>(a: &'a str, b: &'a str) -> &'a str {
    if a.len() > b.len() { a } else { b }
}
```

The returned reference is valid only while both inputs are valid. Using the result after one input is dropped is error E0597, "borrowed value does not live long enough".

## Lifetime elision
Three rules let you leave lifetimes out. Each reference parameter gets its own lifetime. If there is exactly one input lifetime, it is given to all output references. If one of the parameters is `&self` or `&mut self`, the lifetime of `self` is given to all output references. If the rules cannot fill in every output lifetime, you must write them.

```rust
fn first_word(s: &str) -> &str {
    s.split(' ').next().unwrap_or("")
}
```

## Structs that hold references
A struct that stores a reference needs a lifetime parameter, and the struct cannot outlive what it borrows.

```rust
struct Excerpt<'a> {
    part: &'a str,
}

impl<'a> Excerpt<'a> {
    fn part(&self) -> &str {
        self.part
    }
}
```

## The static lifetime
`'static` means the reference can be valid for the whole program. String literals have type `&'static str` because they are stored in the program binary. A bound `T: 'static` means `T` contains no non-static borrowed references. It does not mean the value lives forever.

## Edition 2024 and impl Trait
In edition 2024, a return-position `impl Trait` captures all lifetimes that are in scope by default. To opt out of capturing a lifetime, use the precise capturing syntax `impl Trait + use<'a, T>`.
