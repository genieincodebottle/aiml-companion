//! Embedding vectors and the on-disk cache.
//!
//! `index` embeds every section once and saves the vectors. A section is re-embedded
//! only when its text changes, which is detected with a hash of the text.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::docs::Section;
use crate::gemini::{EMBED_DIMS, EMBED_MODEL, EmbedTask, LlmClient};

/// How many sections are sent in one batch request.
const BATCH: usize = 50;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheEntry {
    pub hash: String,
    pub vector: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbedCache {
    pub model: String,
    pub dims: usize,
    pub entries: BTreeMap<String, CacheEntry>,
}

impl EmbedCache {
    pub fn empty() -> Self {
        Self {
            model: EMBED_MODEL.to_string(),
            dims: EMBED_DIMS,
            entries: BTreeMap::new(),
        }
    }

    /// Returns `None` when the file does not exist or was made for another model.
    pub fn load(path: &Path) -> Result<Option<Self>> {
        if !path.exists() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("cannot read {}", path.display()))?;
        let cache: Self = serde_json::from_str(&text)
            .with_context(|| format!("{} is not a valid embedding cache", path.display()))?;
        if cache.model != EMBED_MODEL || cache.dims != EMBED_DIMS {
            return Ok(None);
        }
        Ok(Some(cache))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, serde_json::to_string(self)?)
            .with_context(|| format!("cannot write {}", path.display()))
    }

    /// One vector per section, in section order, or `None` if any section is missing
    /// or its text changed since it was embedded.
    pub fn vectors_for(&self, sections: &[Section]) -> Option<Vec<Vec<f32>>> {
        sections
            .iter()
            .map(|s| {
                self.entries
                    .get(&s.id)
                    .filter(|e| e.hash == section_hash(s))
                    .map(|e| e.vector.clone())
            })
            .collect()
    }
}

/// A short fingerprint of a section's text.
pub fn section_hash(section: &Section) -> String {
    let digest = Sha256::digest(section.index_text().as_bytes());
    digest.iter().take(8).map(|b| format!("{b:02x}")).collect()
}

pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

/// Scale a vector to length 1. Gemini only normalizes the full 3072 dimensions, so
/// the shorter vectors this project asks for must be normalized by hand.
pub fn normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

/// Bring the cache up to date: reuse unchanged sections, embed the rest.
/// Returns the new cache, how many sections were embedded, and how many were reused.
pub fn refresh(
    client: &dyn LlmClient,
    sections: &[Section],
    old: Option<EmbedCache>,
) -> Result<(EmbedCache, usize, usize)> {
    let old = old.unwrap_or_else(EmbedCache::empty);
    let mut cache = EmbedCache::empty();
    let mut todo: Vec<&Section> = Vec::new();
    let mut reused = 0;

    for s in sections {
        match old.entries.get(&s.id) {
            Some(e) if e.hash == section_hash(s) => {
                cache.entries.insert(s.id.clone(), e.clone());
                reused += 1;
            }
            _ => todo.push(s),
        }
    }

    for batch in todo.chunks(BATCH) {
        let texts: Vec<String> = batch.iter().map(|s| s.index_text()).collect();
        let vectors = client.embed(&texts, EmbedTask::Document)?;
        anyhow::ensure!(
            vectors.len() == batch.len(),
            "asked for {} embeddings, got {}",
            batch.len(),
            vectors.len()
        );
        for (s, vector) in batch.iter().zip(vectors) {
            cache.entries.insert(
                s.id.clone(),
                CacheEntry {
                    hash: section_hash(s),
                    vector,
                },
            );
        }
    }
    Ok((cache, todo.len(), reused))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gemini::GeminiError;
    use serde_json::Value;
    use std::cell::Cell;

    fn section(id: &str, body: &str) -> Section {
        Section {
            id: id.into(),
            doc: "d".into(),
            doc_title: "T".into(),
            heading: "H".into(),
            body: body.into(),
        }
    }

    struct CountingClient {
        calls: Cell<usize>,
    }

    impl LlmClient for CountingClient {
        fn generate(&self, _request: &Value) -> Result<Value, GeminiError> {
            unreachable!("not used")
        }
        fn embed(&self, texts: &[String], _task: EmbedTask) -> Result<Vec<Vec<f32>>, GeminiError> {
            self.calls.set(self.calls.get() + texts.len());
            Ok(texts.iter().map(|t| vec![t.len() as f32, 1.0]).collect())
        }
    }

    #[test]
    fn cosine_of_parallel_and_orthogonal_vectors() {
        assert!((cosine(&[1.0, 0.0], &[2.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!(cosine(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6);
        assert_eq!(cosine(&[0.0, 0.0], &[1.0, 1.0]), 0.0);
    }

    #[test]
    fn normalize_makes_unit_length() {
        let mut v = vec![3.0, 4.0];
        normalize(&mut v);
        assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn refresh_only_embeds_new_or_changed_sections() {
        let client = CountingClient {
            calls: Cell::new(0),
        };
        let first = vec![section("a#1", "one"), section("b#2", "two")];
        let (cache, embedded, reused) = refresh(&client, &first, None).unwrap();
        assert_eq!((embedded, reused), (2, 0));

        let second = vec![section("a#1", "one"), section("b#2", "two CHANGED")];
        let (cache2, embedded, reused) = refresh(&client, &second, Some(cache)).unwrap();
        assert_eq!((embedded, reused), (1, 1));
        assert_eq!(client.calls.get(), 3);
        assert!(cache2.vectors_for(&second).is_some());
        assert!(
            cache2.vectors_for(&first).is_none(),
            "old text no longer matches"
        );
    }

    #[test]
    fn cache_round_trips_through_a_file() {
        let client = CountingClient {
            calls: Cell::new(0),
        };
        let sections = vec![section("a#1", "one")];
        let (cache, _, _) = refresh(&client, &sections, None).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sub").join("cache.json");
        cache.save(&path).unwrap();
        let loaded = EmbedCache::load(&path).unwrap().unwrap();
        assert!(loaded.vectors_for(&sections).is_some());
        assert!(
            EmbedCache::load(&dir.path().join("nope.json"))
                .unwrap()
                .is_none()
        );
    }
}
