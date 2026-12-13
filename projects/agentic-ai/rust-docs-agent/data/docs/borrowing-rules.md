# Borrowing and references

A reference lets code use a value without taking ownership of it. Creating a reference is called borrowing. The borrow checker enforces the rules at compile time.

## The two rules
At any moment you can have either any number of shared references (`&T`) or exactly one mutable reference (`&mut T`) to a value, never both at once. A reference must never outlive the value it points to. These rules prevent data races and dangling pointers.

## Shared references
A shared reference `&T` is read-only. You can create many of them at the same time and copy them freely, because `&T` is `Copy`. The owner cannot be mutated while shared references are alive.

```rust
fn total(v: &Vec<i32>) -> i32 {
    v.iter().sum()
}

fn demo() {
    let v = vec![1, 2, 3];
    let a = &v;
    let b = &v;
    println!("{} {}", total(a), total(b));
}
```

## Mutable references
A mutable reference `&mut T` allows changing the value, and the value itself must be declared `mut`. Only one `&mut` can exist at a time. A second one is error E0499, "cannot borrow as mutable more than once at a time". Mixing a `&mut` with a live `&` is error E0502.

```rust
fn append(v: &mut Vec<i32>) {
    v.push(4);
}

fn demo() {
    let mut v = vec![1, 2, 3];
    append(&mut v);
    println!("{v:?}");
}
```

## The last use rule
Since Rust 2018 the borrow checker uses non-lexical lifetimes: a borrow lasts from its creation until its last use, not until the end of the block. That is why the next function compiles even though `first` is still in scope when `push` runs.

```rust
fn nll() {
    let mut v = vec![1, 2, 3];
    let first = &v[0];
    println!("{first}");
    v.push(4);
}
```

If `first` were used after `push`, the code would fail with E0502, because `push` needs a mutable borrow while `first` is still alive.

## Dangling references
Rust refuses to compile a function that returns a reference to a local variable, because the local is dropped when the function ends. Return the owned value instead, for example a `String` rather than a `&str` pointing at a local `String`.
