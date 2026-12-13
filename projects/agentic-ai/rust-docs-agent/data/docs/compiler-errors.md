# Common compiler errors and their fixes

The Rust compiler gives each error a code. Run `rustc --explain E0382` to read the official long explanation of any code. This note covers the errors learners meet most.

## E0382 use of moved value
Message: "borrow of moved value" or "use of moved value". A value was moved to another variable or into a function, and the old variable was used afterwards. Fixes: borrow with `&` instead of moving, call `.clone()` if a second copy is acceptable, or restructure so the last use of the value is the move.

```compile_fail,E0382
fn broken() {
    let s = String::from("hi");
    let t = s;
    println!("{s}");
    println!("{t}");
}
```

```rust
fn fixed() {
    let s = String::from("hi");
    let t = &s;
    println!("{s}");
    println!("{t}");
}
```

## E0499 two mutable borrows
Message: "cannot borrow as mutable more than once at a time". Two `&mut` references to the same value overlap. Fix: finish using the first reference before creating the second, or split the data so each reference points to a different part.

```compile_fail,E0499
fn broken() {
    let mut s = String::new();
    let a = &mut s;
    let b = &mut s;
    a.push('x');
    b.push('y');
}
```

```rust
fn fixed() {
    let mut s = String::new();
    let a = &mut s;
    a.push('x');
    let b = &mut s;
    b.push('y');
}
```

## E0502 mutable and shared borrow together
Message: "cannot borrow as mutable because it is also borrowed as immutable". A shared reference is still alive when a mutable borrow starts, a common case being a reference into a `Vec` held across a `push`. Fix: use the reference before the mutation, copy the value out first, or clone it.

```compile_fail,E0502
fn broken() {
    let mut v = vec![1, 2, 3];
    let first = &v[0];
    v.push(4);
    println!("{first}");
}
```

```rust
fn fixed() {
    let mut v = vec![1, 2, 3];
    let first = v[0];
    v.push(4);
    println!("{first}");
}
```

## E0597 does not live long enough
Message: "borrowed value does not live long enough". A reference outlives the value it points to, often because the value was declared in an inner block. Fix: declare the value in an outer scope, or return an owned value instead of a reference.

```compile_fail,E0597
fn broken() {
    let r;
    {
        let x = 5;
        r = &x;
    }
    println!("{r}");
}
```

```rust
fn fixed() {
    let x = 5;
    let r = &x;
    println!("{r}");
}
```

## E0106 missing lifetime specifier
Message: "missing lifetime specifier". A function returns a reference but the compiler cannot tell which input it borrows from, which happens with two or more reference parameters. Fix: add a lifetime parameter such as `'a` to the inputs and the output, or return an owned type like `String`.

```compile_fail,E0106
fn pick(a: &str, b: &str) -> &str {
    if a.is_empty() { b } else { a }
}
```

```rust
fn pick<'a>(a: &'a str, b: &'a str) -> &'a str {
    if a.is_empty() { b } else { a }
}
```

## E0308 mismatched types
Message: "mismatched types". An expression has a different type than the context expects, such as returning a `&str` from a function declared to return `i32`. Fix: convert the value (`parse`, `as`, `to_string`) or change the declared type.

```compile_fail,E0308
fn five() -> i32 {
    "five"
}
```

## E0277 trait bound not satisfied
Message: "the trait bound is not satisfied", also reported for `?` used in a function that does not return `Result` or `Option`. Fix: implement or derive the missing trait, add the bound to your generic parameter, or change the return type of the function to `Result`.
