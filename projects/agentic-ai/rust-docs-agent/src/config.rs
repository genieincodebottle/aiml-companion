//! Settings from the environment and an optional `.env` file.

use std::collections::HashMap;
use std::path::Path;

use crate::gemini::DEFAULT_MODEL;

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub api_key: Option<String>,
    pub model: String,
}

/// Parse `KEY=value` lines. Comments, blank lines and surrounding quotes are handled.
pub fn parse_dotenv(text: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            let v = v.trim().trim_matches(|c| c == '"' || c == '\'');
            map.insert(k.trim().to_string(), v.to_string());
        }
    }
    map
}

impl Config {
    /// Real environment variables win over `.env`. Empty values count as unset.
    pub fn from_sources(
        env: impl Fn(&str) -> Option<String>,
        dotenv: &HashMap<String, String>,
    ) -> Self {
        let get = |name: &str| {
            env(name)
                .or_else(|| dotenv.get(name).cloned())
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };
        Self {
            api_key: get("GEMINI_API_KEY"),
            model: get("GEMINI_MODEL").unwrap_or_else(|| DEFAULT_MODEL.to_string()),
        }
    }

    /// Read the process environment, plus `.env` in `dir` if it exists.
    pub fn load(dir: &Path) -> Self {
        let dotenv = std::fs::read_to_string(dir.join(".env"))
            .map(|t| parse_dotenv(&t))
            .unwrap_or_default();
        Self::from_sources(|name| std::env::var(name).ok(), &dotenv)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Mode {
    Online,
    Offline,
}

/// Decide the mode. A flag wins; with no flag, online if a key is set.
pub fn resolve_mode(online: bool, offline: bool, key_present: bool) -> Result<Mode, String> {
    match (online, offline) {
        (true, true) => Err("choose either --online or --offline, not both".into()),
        (true, false) if !key_present => Err(
            "--online needs GEMINI_API_KEY. Set it in your environment or in a .env file (see .env.example), or run with --offline".into(),
        ),
        (true, false) => Ok(Mode::Online),
        (false, true) => Ok(Mode::Offline),
        (false, false) if key_present => Ok(Mode::Online),
        (false, false) => Ok(Mode::Offline),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dotenv_lines_are_parsed() {
        let m = parse_dotenv("# note\nGEMINI_API_KEY=abc\n\nGEMINI_MODEL = \"m1\"\n");
        assert_eq!(m["GEMINI_API_KEY"], "abc");
        assert_eq!(m["GEMINI_MODEL"], "m1");
    }

    #[test]
    fn environment_beats_dotenv_and_empty_means_unset() {
        let dotenv = parse_dotenv("GEMINI_API_KEY=from-file\nGEMINI_MODEL=\n");
        let c = Config::from_sources(
            |n| (n == "GEMINI_API_KEY").then(|| "from-env".to_string()),
            &dotenv,
        );
        assert_eq!(c.api_key.as_deref(), Some("from-env"));
        assert_eq!(c.model, DEFAULT_MODEL);
        let c = Config::from_sources(|_| None, &parse_dotenv("GEMINI_API_KEY=\n"));
        assert_eq!(c.api_key, None);
    }

    #[test]
    fn mode_rules() {
        assert_eq!(resolve_mode(false, false, false), Ok(Mode::Offline));
        assert_eq!(resolve_mode(false, false, true), Ok(Mode::Online));
        assert_eq!(resolve_mode(false, true, true), Ok(Mode::Offline));
        assert_eq!(resolve_mode(true, false, true), Ok(Mode::Online));
        assert!(
            resolve_mode(true, false, false)
                .unwrap_err()
                .contains("GEMINI_API_KEY")
        );
        assert!(resolve_mode(true, true, true).is_err());
    }
}
