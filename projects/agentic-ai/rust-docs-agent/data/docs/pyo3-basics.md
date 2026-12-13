# PyO3 basics

PyO3 is a Rust crate that lets you call Rust from Python, and Python from Rust. The most common use is writing a fast Rust function and importing it in Python as a normal module. The build tool for that workflow is `maturin`.

## Project setup
Install maturin with `pip install maturin` inside a virtual environment, then run `maturin new my_module` and pick the PyO3 bindings. It generates a `Cargo.toml` with the right library settings (the crate type is `cdylib`, a dynamic library Python can load) and a `pyproject.toml`. Letting maturin generate the files is safer than writing them by hand, because the exact PyO3 setup differs between PyO3 releases.

## A function and a module
Mark a Rust function with `#[pyfunction]` and register it in a function marked `#[pymodule]`. The name of the module function must match the library name, because Python imports it by that name.

```rust,ignore
use pyo3::prelude::*;

#[pyfunction]
fn sum_as_string(a: usize, b: usize) -> PyResult<String> {
    Ok((a + b).to_string())
}

#[pymodule]
fn string_sum(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sum_as_string, m)?)?;
    Ok(())
}
```

## Build and import
`maturin develop` compiles the crate and installs it into the active virtual environment, so you can run `python -c "import string_sum; print(string_sum.sum_as_string(5, 20))"` right away. Use `maturin develop --release` when measuring speed, because a debug build can be slower than plain Python. `maturin build --release` produces a wheel that you can distribute.

## Type conversion
PyO3 converts arguments and return values for you. A Python `int` becomes a Rust integer, `str` becomes `String` or `&str`, `float` becomes `f64`, `list` becomes `Vec<T>`, and `dict` becomes `HashMap`. Conversion has a cost, so pass large data in as few calls as possible and do the heavy work inside Rust.

## Errors
A `#[pyfunction]` that can fail returns `PyResult<T>`. An `Err` is raised in Python as an exception. Create one with a constructor such as `PyValueError::new_err("message")` from `pyo3::exceptions`. Rust errors that implement the conversion into `PyErr` can be propagated with `?`.

```rust,ignore
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction]
fn parse_positive(s: &str) -> PyResult<u32> {
    let n: u32 = s
        .parse()
        .map_err(|_| PyValueError::new_err("not a positive integer"))?;
    Ok(n)
}
```

## When PyO3 pays off
It pays off for CPU-bound loops, parsing and data processing where Python is the bottleneck. It does not help code that is already waiting on the network or on a database.
