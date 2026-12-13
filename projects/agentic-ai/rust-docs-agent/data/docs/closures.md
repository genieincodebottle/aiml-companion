# Closures

A closure is an anonymous function that can capture variables from the scope where it is written. The syntax is `|args| body`. Parameter and return types are usually inferred.

## Capturing the environment
A closure captures each variable in the least restrictive way it needs: by shared reference, by mutable reference, or by value (a move). The `move` keyword forces capture by value, which is required when a closure must outlive the current scope, for example when it is returned or sent to a new thread.

```rust
fn captures() {
    let name = String::from("ada");
    let greet = || println!("hello {name}");
    greet();
    let mut count = 0;
    let mut bump = || count += 1;
    bump();
    bump();
    println!("{count}");
}
```

## Fn, FnMut and FnOnce
Every closure implements one or more of three traits, depending on what its body does with captured values. `FnOnce` can be called once because it may move captured values out. `FnMut` can be called many times and may mutate captured values. `Fn` can be called many times without mutating anything. Every `Fn` is also `FnMut`, and every `FnMut` is also `FnOnce`.

## Accepting closures
Take a closure with a generic parameter bounded by one of the traits. Prefer the least demanding bound that works, which is `FnOnce`, then `FnMut`, then `Fn`.

```rust
fn apply_twice<F: Fn(i32) -> i32>(f: F, x: i32) -> i32 {
    f(f(x))
}

fn run_n<F: FnMut()>(mut f: F, n: usize) {
    for _ in 0..n {
        f();
    }
}
```

## Returning closures
Each closure has its own unnameable type, so return it with `impl Fn` for one concrete closure, or `Box<dyn Fn>` when different closures may be returned from the same function.

```rust
fn make_adder(n: i32) -> impl Fn(i32) -> i32 {
    move |x| x + n
}

fn make_op(add: bool) -> Box<dyn Fn(i32) -> i32> {
    if add { Box::new(|x| x + 1) } else { Box::new(|x| x - 1) }
}
```
