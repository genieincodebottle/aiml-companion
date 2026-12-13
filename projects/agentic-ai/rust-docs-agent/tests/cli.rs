//! End-to-end tests: run the real binary, offline, and check what it prints.

use std::process::{Command, Output};

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rust-docs-agent"))
        .args(args)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        // Never let a key from the developer's shell turn these into network tests.
        .env_remove("GEMINI_API_KEY")
        .output()
        .expect("the binary should start")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).to_string()
}

/// A `.env` file in the project folder could supply a key, which would change the mode.
fn has_dotenv() -> bool {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(".env")
        .exists()
}

#[test]
fn ask_offline_answers_a_snippet_question_with_citations() {
    let out = run(&[
        "ask",
        "why does this fail: let s = String::from(\"hi\"); let t = s; println!(\"{s}\");",
        "--offline",
        "--trace",
    ]);
    let text = stdout(&out);
    assert!(out.status.success(), "{text}");
    assert!(text.contains("mode: offline"));
    assert!(text.contains("step 1  check_snippet("));
    assert!(text.contains("rustc errors: E0382"));
    assert!(text.contains("Sources: compiler-errors#e0382-use-of-moved-value"));
}

#[test]
fn ask_offline_refuses_a_question_the_notes_do_not_cover() {
    let out = run(&["ask", "what is the capital of France?", "--offline"]);
    let text = stdout(&out);
    assert!(out.status.success());
    assert!(text.contains("could not find this in the docs"));
    assert!(!text.contains("Sources:"));
}

#[test]
fn without_a_key_the_default_mode_is_offline() {
    if has_dotenv() {
        return;
    }
    let out = run(&["ask", "What is lifetime elision?"]);
    assert!(stdout(&out).contains("mode: offline (no GEMINI_API_KEY set"));
}

#[test]
fn online_without_a_key_is_a_clear_error() {
    if has_dotenv() {
        return;
    }
    let out = run(&["ask", "hello", "--online"]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("GEMINI_API_KEY"), "{err}");
}

#[test]
fn index_without_a_key_is_a_clear_error() {
    if has_dotenv() {
        return;
    }
    let out = run(&["index"]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("GEMINI_API_KEY"));
}

#[test]
fn demo_runs_three_questions_offline() {
    let out = run(&["demo"]);
    let text = stdout(&out);
    assert!(out.status.success(), "{text}");
    assert_eq!(text.matches("=== question").count(), 3);
    assert!(text.contains("Sources:"));
}

#[test]
fn offline_eval_passes_its_thresholds() {
    let out = run(&["eval", "--offline"]);
    let text = stdout(&out);
    assert!(out.status.success(), "{text}");
    assert!(text.contains("PASS"));
}

#[test]
fn offline_eval_fails_when_the_threshold_is_impossible() {
    let out = run(&["eval", "--offline", "--min-hit-rate", "1.01"]);
    assert!(!out.status.success());
    assert!(stdout(&out).contains("FAIL"));
}
