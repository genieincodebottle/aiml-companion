# Iterators

An iterator is anything that implements the `Iterator` trait, whose core method is `next()`. It returns `Some(item)` until the sequence ends, then `None`. Iterators are lazy: building a chain of adapters does nothing until a consumer asks for items.

## Three ways to iterate
`iter()` yields shared references (`&T`) and leaves the collection usable. `iter_mut()` yields mutable references (`&mut T`). `into_iter()` consumes the collection and yields owned values. A `for` loop calls `into_iter()` on whatever it is given, so `for x in &v` uses shared references and `for x in v` moves `v`.

```rust
fn ways() {
    let mut v = vec![1, 2, 3];
    for x in &v {
        println!("{x}");
    }
    for x in &mut v {
        *x += 1;
    }
    for x in v {
        println!("{x}");
    }
}
```

## Adapters
Adapters turn one iterator into another and are lazy: `map`, `filter`, `enumerate`, `zip`, `take`, `skip`, `chain`, `flat_map`, `take_while`, `rev` (for double-ended iterators) and `peekable`. Nothing runs until a consumer is called.

## Consumers
Consumers drive the iterator and produce a result: `collect`, `sum`, `count`, `fold`, `any`, `all`, `find`, `min`, `max` and `for_each`. `collect` builds a collection and needs to know the target type, either from a type annotation or the turbofish `collect::<Vec<_>>()`.

```rust
fn squares_of_evens(v: &[i32]) -> Vec<i32> {
    v.iter().filter(|n| **n % 2 == 0).map(|n| n * n).collect()
}

fn total(v: &[i32]) -> i32 {
    v.iter().sum()
}
```

## Collecting into a Result
Collecting an iterator of `Result<T, E>` into `Result<Vec<T>, E>` stops at the first error, which is a compact way to parse a whole list or fail.

```rust
fn parse_all(items: &[&str]) -> Result<Vec<i32>, std::num::ParseIntError> {
    items.iter().map(|s| s.parse::<i32>()).collect()
}
```

## Writing your own iterator
Implement `Iterator` for a struct by setting `type Item` and writing `next`. All adapters and consumers then work on it for free.

```rust
struct Countdown(u32);

impl Iterator for Countdown {
    type Item = u32;

    fn next(&mut self) -> Option<u32> {
        if self.0 == 0 {
            None
        } else {
            self.0 -= 1;
            Some(self.0 + 1)
        }
    }
}
```
