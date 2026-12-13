//! Load Markdown notes and cut them into sections (one chunk per `##` heading).

use std::collections::HashSet;
use std::path::Path;

use anyhow::{Context, Result, bail};

/// One chunk of a note. Its id is `doc#slug`, for example `ownership-moves#moves`.
#[derive(Debug, Clone, PartialEq)]
pub struct Section {
    pub id: String,
    pub doc: String,
    pub doc_title: String,
    pub heading: String,
    pub body: String,
}

impl Section {
    /// The text that gets indexed and embedded: title, heading, then the body.
    pub fn index_text(&self) -> String {
        format!("{} - {}\n{}", self.doc_title, self.heading, self.body)
    }
}

/// "The three rules" -> "the-three-rules".
pub fn slugify(heading: &str) -> String {
    let mut slug = String::new();
    for c in heading.chars() {
        if c.is_ascii_alphanumeric() {
            slug.push(c.to_ascii_lowercase());
        } else if !slug.ends_with('-') && !slug.is_empty() {
            slug.push('-');
        }
    }
    slug.trim_end_matches('-').to_string()
}

/// A fence line starts with three backticks. Lines inside a fence are code, so a `#`
/// comment in an example must not be mistaken for a heading.
fn is_fence(line: &str) -> bool {
    line.trim_start().starts_with("```")
}

/// Split one note into sections. Text between the title and the first `##` heading
/// becomes a section called "Overview".
pub fn chunk_markdown(doc: &str, markdown: &str) -> Vec<Section> {
    let mut title = doc.to_string();
    let mut sections: Vec<(String, Vec<&str>)> = vec![("Overview".to_string(), Vec::new())];
    let mut in_fence = false;

    for line in markdown.lines() {
        if is_fence(line) {
            in_fence = !in_fence;
        }
        if !in_fence && !is_fence(line) {
            if let Some(t) = line.strip_prefix("# ") {
                title = t.trim().to_string();
                continue;
            }
            if let Some(h) = line.strip_prefix("## ") {
                sections.push((h.trim().to_string(), Vec::new()));
                continue;
            }
        }
        if let Some((_, lines)) = sections.last_mut() {
            lines.push(line);
        }
    }

    let mut seen: HashSet<String> = HashSet::new();
    let mut out = Vec::new();
    for (heading, lines) in sections {
        let body = lines.join("\n").trim().to_string();
        if body.is_empty() {
            continue;
        }
        let base = slugify(&heading);
        let mut slug = base.clone();
        let mut n = 2;
        while !seen.insert(slug.clone()) {
            slug = format!("{base}-{n}");
            n += 1;
        }
        out.push(Section {
            id: format!("{doc}#{slug}"),
            doc: doc.to_string(),
            doc_title: title.clone(),
            heading,
            body,
        });
    }
    out
}

/// Read every `*.md` file in `dir` (sorted by name, so runs are repeatable).
/// The file name without `.md` is the doc id.
pub fn load_docs(dir: &Path) -> Result<Vec<Section>> {
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .with_context(|| format!("cannot read the docs folder {}", dir.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "md"))
        .collect();
    files.sort();

    let mut sections = Vec::new();
    for path in files {
        let doc = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_string();
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("cannot read {}", path.display()))?;
        sections.extend(chunk_markdown(&doc, &text));
    }
    if sections.is_empty() {
        bail!("no Markdown notes found in {}", dir.display());
    }
    Ok(sections)
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOTE: &str = "# My note\n\nIntro text.\n\n## First part\nBody one.\n\n```rust\n// ## not a heading\nlet x = 1;\n```\n\n## First part\nBody two.\n";

    #[test]
    fn slugs_are_lowercase_and_hyphenated() {
        assert_eq!(slugify("The three rules"), "the-three-rules");
        assert_eq!(
            slugify("E0382 use of moved value"),
            "e0382-use-of-moved-value"
        );
        assert_eq!(slugify("  What? Why!  "), "what-why");
    }

    #[test]
    fn chunks_by_heading_and_keeps_intro() {
        let s = chunk_markdown("my-note", NOTE);
        let ids: Vec<_> = s.iter().map(|x| x.id.as_str()).collect();
        assert_eq!(
            ids,
            [
                "my-note#overview",
                "my-note#first-part",
                "my-note#first-part-2"
            ]
        );
        assert_eq!(s[0].doc_title, "My note");
        assert_eq!(s[0].body, "Intro text.");
    }

    #[test]
    fn a_heading_inside_a_code_fence_is_not_a_section() {
        let s = chunk_markdown("my-note", NOTE);
        assert!(s[1].body.contains("// ## not a heading"));
        assert_eq!(s.len(), 3);
    }

    #[test]
    fn the_real_notes_are_well_formed() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/docs");
        let sections = load_docs(&dir).unwrap();
        let mut ids = HashSet::new();
        for s in &sections {
            assert!(ids.insert(s.id.clone()), "duplicate id {}", s.id);
            assert!(s.body.len() > 40, "section {} is nearly empty", s.id);
        }
        let docs: HashSet<_> = sections.iter().map(|s| s.doc.as_str()).collect();
        assert!(docs.len() >= 12, "expected at least 12 notes");
    }
}
