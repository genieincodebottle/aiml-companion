# Strings and slices

Rust has two main string types, and the difference is ownership. `String` is an owned, growable, heap-allocated UTF-8 buffer. `&str` is a borrowed view into UTF-8 text that lives somewhere else.

## String versus str
String literals such as `"hello"` have type `&'static str` and are stored in the program binary. `String::from("hello")` or `"hello".to_string()` copies the text into a new heap buffer that you own and can change. A `&String` automatically coerces to `&str`, so functions should take `&str` parameters, which accepts both.

```rust
fn greet(name: &str) -> String {
    format!("hello {name}")
}

fn demo() {
    let owned = String::from("ada");
    println!("{}", greet(&owned));
    println!("{}", greet("grace"));
}
```

## Slices
A slice borrows a contiguous part of a collection. `&s[0..2]` is a `&str` for a `String` and `&v[1..3]` is a `&[T]` for a `Vec`. Because a slice is a borrow, the owner cannot be changed while the slice is alive. String ranges count bytes and must fall on character boundaries, or the program panics at runtime.

## UTF-8 and indexing
Rust does not let you index a string with a single number such as `s[0]`, because a character can take one to four bytes. `len()` returns the number of bytes, not characters. Use `s.chars()` to walk characters, `s.chars().count()` to count them, and `s.bytes()` for raw bytes.

```rust
fn lengths() {
    let s = String::from("h\u{e9}llo");
    println!("{} bytes, {} chars", s.len(), s.chars().count());
}
```

## Building strings
`push` appends a `char` and `push_str` appends a `&str`. `format!` builds a new `String` without moving its arguments. The `+` operator takes ownership of the left `String` and borrows the right side as `&str`, so `s1 + &s2` moves `s1`.
