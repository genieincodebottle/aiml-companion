//! `check_snippet`: compile a Rust snippet with the local `rustc` and report the errors.
//!
//! This is compile-only. The command is
//! `rustc --edition 2024 --crate-type lib --emit=metadata`, which type-checks and
//! borrow-checks the code but never produces an executable, so the snippet is never run.
//!
//! Safety limits: a size cap, a time limit, a temporary directory that is deleted
//! afterwards, rejection of the few macros and attributes that can read files at compile
//! time, and compiler output that is scrubbed of absolute paths before it leaves this
//! module. This is a learner tool, not a sandbox: do not point it at hostile input
//! without a container around it.

use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

pub const MAX_SNIPPET_BYTES: usize = 4_000;
pub const COMPILE_TIMEOUT: Duration = Duration::from_secs(20);
const MAX_OUTPUT_CHARS: usize = 1_500;

/// Constructs that can read files while compiling. They are rejected up front.
/// The check ignores whitespace, so `include_str !(...)` is caught too.
const FORBIDDEN: &[&str] = &[
    "include!",
    "include_str!",
    "include_bytes!",
    "env!",
    "option_env!",
    "asm!",
    "global_asm!",
    "#[path",
    "path=",
    "externcrate",
    "proc_macro",
];

#[derive(Debug, Clone, PartialEq)]
pub enum Status {
    /// rustc accepted the snippet.
    Compiles,
    /// rustc reported errors.
    Errors,
    /// Not compiled: too big, forbidden construct, rustc missing, or timed out.
    Rejected(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct SnippetReport {
    pub status: Status,
    /// Error codes such as `E0382`, in the order rustc printed them, without repeats.
    pub codes: Vec<String>,
    /// The first error message without its code, e.g. "borrow of moved value: `s`".
    pub first_error: Option<String>,
    /// Compiler output (paths scrubbed, length capped), or the rejection reason.
    pub output: String,
}

impl SnippetReport {
    fn rejected(reason: &str) -> Self {
        Self {
            status: Status::Rejected(reason.to_string()),
            codes: Vec::new(),
            first_error: None,
            output: reason.to_string(),
        }
    }
}

/// Pull `error[E0382]` style codes out of compiler output.
pub fn extract_error_codes(output: &str) -> Vec<String> {
    let mut codes = Vec::new();
    for line in output.lines() {
        if let Some(rest) = line.strip_prefix("error[")
            && let Some(end) = rest.find(']')
        {
            let code = rest[..end].to_string();
            if !codes.contains(&code) {
                codes.push(code);
            }
        }
    }
    codes
}

/// The message of the first `error[Exxxx]: message` line.
fn first_error_message(output: &str) -> Option<String> {
    output.lines().find_map(|line| {
        let rest = line.strip_prefix("error")?;
        let (_, message) = rest.split_once("]: ").or_else(|| rest.split_once(": "))?;
        Some(message.trim().to_string())
    })
}

/// Snippets without any `fn` are statements, so wrap them in a function to make them
/// valid at the top level of a library crate.
fn wrap(code: &str) -> String {
    if code.contains("fn ") {
        format!("{code}\n")
    } else {
        format!("pub fn snippet() {{\n{code}\n}}\n")
    }
}

fn forbidden_construct(code: &str) -> Option<&'static str> {
    let squashed: String = code.split_whitespace().collect();
    FORBIDDEN.iter().copied().find(|f| squashed.contains(f))
}

fn scrub(output: &str, dir: &str) -> String {
    let mut text = output.replace(dir, ".");
    if text.chars().count() > MAX_OUTPUT_CHARS {
        text = text.chars().take(MAX_OUTPUT_CHARS).collect::<String>() + "\n...[truncated]";
    }
    text
}

/// Compile `code` and report what rustc said.
pub fn check(code: &str) -> SnippetReport {
    check_with_timeout(code, COMPILE_TIMEOUT)
}

pub fn check_with_timeout(code: &str, timeout: Duration) -> SnippetReport {
    let code = code.trim();
    if code.is_empty() {
        return SnippetReport::rejected("the snippet is empty");
    }
    if code.len() > MAX_SNIPPET_BYTES {
        return SnippetReport::rejected(&format!(
            "the snippet is {} bytes, the limit is {MAX_SNIPPET_BYTES}",
            code.len()
        ));
    }
    if let Some(bad) = forbidden_construct(code) {
        return SnippetReport::rejected(&format!(
            "the snippet uses `{bad}`, which is not allowed in the checker"
        ));
    }

    let Ok(dir) = tempfile::tempdir() else {
        return SnippetReport::rejected("could not create a temporary directory");
    };
    let source = dir.path().join("snippet.rs");
    let stderr_path = dir.path().join("rustc-stderr.txt");
    if std::fs::write(&source, wrap(code)).is_err() {
        return SnippetReport::rejected("could not write the snippet");
    }
    let Ok(stderr_file) = std::fs::File::create(&stderr_path) else {
        return SnippetReport::rejected("could not create the output file");
    };

    // Run inside the temp dir with a relative file name, so error messages say
    // `snippet.rs:3:5` and never contain a real path on this machine.
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let child = Command::new(rustc)
        .current_dir(dir.path())
        .args([
            "--edition",
            "2024",
            "--crate-type",
            "lib",
            "--emit=metadata",
            "--out-dir",
            ".",
            "--color",
            "never",
            "-A",
            "warnings",
            "snippet.rs",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::from(stderr_file))
        .spawn();
    let mut child = match child {
        Ok(c) => c,
        Err(e) => {
            return SnippetReport::rejected(&format!(
                "could not start rustc ({}). Is Rust installed and on PATH?",
                e.kind()
            ));
        }
    };

    let started = Instant::now();
    let success = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status.success(),
            Ok(None) if started.elapsed() > timeout => {
                let _ = child.kill();
                let _ = child.wait();
                return SnippetReport::rejected(&format!(
                    "rustc did not finish within {} seconds",
                    timeout.as_secs()
                ));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(20)),
            Err(_) => return SnippetReport::rejected("could not wait for rustc"),
        }
    };

    let raw = std::fs::read_to_string(&stderr_path).unwrap_or_default();
    let output = scrub(&raw, &dir.path().to_string_lossy());
    if success {
        SnippetReport {
            status: Status::Compiles,
            codes: Vec::new(),
            first_error: None,
            output: "no errors".to_string(),
        }
    } else {
        SnippetReport {
            status: Status::Errors,
            codes: extract_error_codes(&raw),
            first_error: first_error_message(&raw),
            output,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn use_after_move_returns_e0382() {
        let r = check(r#"let s = String::from("hi"); let t = s; println!("{s}");"#);
        assert_eq!(r.status, Status::Errors);
        assert_eq!(r.codes, ["E0382"]);
        assert_eq!(r.first_error.as_deref(), Some("borrow of moved value: `s`"));
        assert!(r.output.contains("snippet.rs"));
    }

    #[test]
    fn a_correct_snippet_compiles() {
        let r = check("fn double(x: i32) -> i32 { x * 2 }");
        assert_eq!(r.status, Status::Compiles);
        assert!(r.codes.is_empty());
    }

    #[test]
    fn bare_statements_are_wrapped_in_a_function() {
        assert_eq!(check("let x = 5; let y = x + 1;").status, Status::Compiles);
    }

    #[test]
    fn output_never_contains_the_temp_directory() {
        let r = check("fn f() -> i32 { \"no\" }");
        assert_eq!(r.codes, ["E0308"]);
        let tmp = std::env::temp_dir().to_string_lossy().to_string();
        assert!(
            !r.output.contains(&tmp),
            "output leaked a path: {}",
            r.output
        );
    }

    #[test]
    fn oversized_and_empty_snippets_are_rejected() {
        let big = format!("let x = \"{}\";", "a".repeat(MAX_SNIPPET_BYTES));
        assert!(matches!(check(&big).status, Status::Rejected(_)));
        assert!(matches!(check("   ").status, Status::Rejected(_)));
    }

    #[test]
    fn file_reading_constructs_are_rejected() {
        for code in [
            "const X: &str = include_str!(\"/etc/hostname\");",
            "const X: &str = include_str !(\"a\");",
            "#[path = \"/etc/passwd\"] mod x;",
            "const X: &str = env!(\"PATH\");",
        ] {
            assert!(
                matches!(check(code).status, Status::Rejected(_)),
                "should reject: {code}"
            );
        }
    }

    #[test]
    fn extract_codes_dedupes_and_keeps_order() {
        let out = "error[E0499]: a\nerror[E0502]: b\nerror[E0499]: c\nerror: aborting";
        assert_eq!(extract_error_codes(out), ["E0499", "E0502"]);
    }

    /// Every fenced example in data/docs must behave as its fence says:
    /// `rust` compiles, `compile_fail,E0xxx` fails with that code, `rust,ignore` is skipped.
    #[test]
    fn code_examples_in_the_notes_behave_as_documented() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("data/docs");
        let mut checked = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            let text = std::fs::read_to_string(&path).unwrap();
            let mut info = String::new();
            let mut code = String::new();
            let mut in_fence = false;
            for line in text.lines() {
                if let Some(rest) = line.trim_start().strip_prefix("```") {
                    if in_fence {
                        in_fence = false;
                        let report = check(&code);
                        let name = path.file_name().unwrap().to_string_lossy();
                        match info.as_str() {
                            "rust" => {
                                assert_eq!(
                                    report.status,
                                    Status::Compiles,
                                    "{name}: example should compile:\n{code}\n{}",
                                    report.output
                                );
                                checked += 1;
                            }
                            i if i.starts_with("compile_fail,") => {
                                let want = &i["compile_fail,".len()..];
                                assert!(
                                    report.codes.iter().any(|c| c == want),
                                    "{name}: expected {want}, got {:?}\n{code}",
                                    report.codes
                                );
                                checked += 1;
                            }
                            _ => {}
                        }
                    } else {
                        in_fence = true;
                        info = rest.trim().to_string();
                        code.clear();
                    }
                } else if in_fence {
                    code.push_str(line);
                    code.push('\n');
                }
            }
        }
        assert!(checked >= 20, "only {checked} examples were checked");
    }
}
