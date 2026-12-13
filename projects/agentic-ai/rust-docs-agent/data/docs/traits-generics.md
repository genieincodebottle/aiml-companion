# Traits and generics

A trait describes behavior that types can share. Generics let one function or type work for many types. Together they give Rust polymorphism without inheritance.

## Defining and implementing a trait
A trait lists method signatures and may give default bodies. A type opts in with `impl Trait for Type`. The orphan rule says you may implement a trait for a type only if the trait or the type is defined in your crate.

```rust
trait Describe {
    fn name(&self) -> String;
    fn describe(&self) -> String {
        format!("this is {}", self.name())
    }
}

struct Dog;

impl Describe for Dog {
    fn name(&self) -> String {
        "a dog".to_string()
    }
}
```

## Generic functions and trait bounds
A type parameter in angle brackets stands for any type. A trait bound restricts which types are allowed and unlocks the methods of that trait. Without the `PartialOrd` bound below, the comparison would not compile.

```rust
fn largest<T: PartialOrd>(items: &[T]) -> &T {
    let mut best = &items[0];
    for item in items {
        if item > best {
            best = item;
        }
    }
    best
}
```

Long bounds read better in a `where` clause. The shorthand `fn show(x: &impl Describe)` is the same as a generic parameter with a bound.

## Static and dynamic dispatch
Generics use static dispatch: the compiler generates one specialized copy per concrete type (monomorphization), which is fast but grows the binary. A trait object such as `Box<dyn Describe>` uses dynamic dispatch through a vtable, which allows a collection of different types behind one trait at a small runtime cost. Only dyn-compatible traits (older name: object-safe) can be used as trait objects.

```rust
trait Shape {
    fn area(&self) -> f64;
}

struct Square(f64);
struct Circle(f64);

impl Shape for Square {
    fn area(&self) -> f64 {
        self.0 * self.0
    }
}

impl Shape for Circle {
    fn area(&self) -> f64 {
        3.14159 * self.0 * self.0
    }
}

fn total_area(shapes: &[Box<dyn Shape>]) -> f64 {
    shapes.iter().map(|s| s.area()).sum()
}
```

## Deriving common traits
`#[derive(Debug, Clone, PartialEq)]` generates standard implementations. `Debug` enables `{:?}` printing, `Clone` enables `.clone()`, and `PartialEq` enables `==`.
