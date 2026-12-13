# Ownership and moves

Ownership is the rule set that lets Rust free memory without a garbage collector and without manual free calls. The compiler checks the rules, so a program that breaks them does not build.

## The three rules
Every value in Rust has exactly one owner. There can only be one owner at a time. When the owner goes out of scope, the value is dropped and its memory is freed. Values are dropped in the reverse order of their declaration.

## Moves
Assigning a heap-owning value such as a `String` or a `Vec` to another variable moves it. The old variable can no longer be used. Using it afterwards is error E0382, "borrow of moved value" when the later use only borrows it (for example in `println!`) or "use of moved value" when the later use takes it by value.

```compile_fail,E0382
fn moved() {
    let s = String::from("hi");
    let t = s;
    println!("{s} {t}");
}
```

The move copies only the small stack part (pointer, length, capacity). The heap data is not copied, and only the new owner frees it, which avoids a double free.

## Clone and Copy
To keep using the original, call `.clone()` for a deep copy, or borrow the value instead of moving it. Simple types that live entirely on the stack implement the `Copy` trait and are copied on assignment instead of moved: integers, floats, `bool`, `char`, shared references `&T`, and tuples or arrays made only of `Copy` types. `String` and `Vec` are not `Copy`.

```rust
fn cloned() {
    let s = String::from("hi");
    let t = s.clone();
    println!("{s} {t}");
    let n = 5;
    let m = n;
    println!("{n} {m}");
}
```

## Moves into functions
Passing a value to a function by value moves it into the parameter, and returning a value moves it back out. If the caller still needs the value, the function should borrow it with `&` instead of taking ownership.

```rust
fn takes(s: String) -> usize {
    s.len()
}

fn borrows(s: &str) -> usize {
    s.len()
}

fn demo() {
    let s = String::from("hello");
    let n = borrows(&s);
    let m = takes(s);
    println!("{n} {m}");
}
```
