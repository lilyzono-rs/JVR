use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::Serialize;

use crate::validate::{has_cjk_han, has_kana, has_repetition_loop, normalize_whitespace};

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum CorpusFormat {
    Auto,
    Tsv,
    Jsonl,
}

#[derive(Clone, Debug, Serialize)]
pub struct CorpusPage {
    pub ja: Vec<String>,
    pub vi: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CorpusScene {
    pub id: String,
    pub pages: Vec<CorpusPage>,
}

pub fn strip_html_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_tag = false;
    for ch in input.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}

pub fn is_clean_pair(ja: &str, vi: &str) -> bool {
    let ja_s = normalize_whitespace(&strip_html_tags(ja));
    let vi_s = normalize_whitespace(&strip_html_tags(vi));
    if ja_s.is_empty() || vi_s.is_empty() {
        return false;
    }
    let ja_len = ja_s.chars().count();
    let vi_len = vi_s.chars().count();
    if ja_len > 200 || vi_len > 240 {
        return false;
    }
    if !has_kana(&ja_s) && !has_cjk_han(&ja_s) {
        return false;
    }
    if has_kana(&vi_s) || has_cjk_han(&vi_s) {
        return false;
    }
    if !vi_s.chars().any(|c| c.is_alphabetic()) {
        return false;
    }
    if has_repetition_loop(&vi_s) {
        return false;
    }
    let ratio = vi_len as f64 / (ja_len.max(1) as f64);
    (0.35..=6.0).contains(&ratio)
}

pub fn load_parallel_pairs(path: &Path, fmt: CorpusFormat) -> Result<Vec<(String, String)>> {
    let resolved = match fmt {
        CorpusFormat::Auto => {
            if path.extension().and_then(|s| s.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("jsonl")) {
                CorpusFormat::Jsonl
            } else {
                CorpusFormat::Tsv
            }
        }
        other => other,
    };

    let file = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
    let reader = BufReader::new(file);
    let mut pairs = Vec::new();

    for line_res in reader.lines() {
        let raw = line_res?;
        let trimmed = raw.trim_start_matches('\u{feff}');
        if trimmed.trim().is_empty() {
            continue;
        }
        let (ja, vi) = match resolved {
            CorpusFormat::Tsv => {
                let mut parts = trimmed.split('\t');
                let Some(j) = parts.next() else { continue };
                let Some(v) = parts.next() else { continue };
                (j.to_owned(), v.to_owned())
            }
            CorpusFormat::Jsonl => {
                let obj: serde_json::Value = serde_json::from_str(trimmed)?;
                let j = obj.get("ja").and_then(|v| v.as_str()).unwrap_or("").to_owned();
                let v = obj.get("vi").and_then(|v| v.as_str()).unwrap_or("").to_owned();
                (j, v)
            }
            CorpusFormat::Auto => unreachable!(),
        };
        if is_clean_pair(&ja, &vi) {
            pairs.push((
                normalize_whitespace(&strip_html_tags(&ja)),
                normalize_whitespace(&strip_html_tags(&vi)),
            ));
        }
    }

    Ok(pairs)
}

pub fn group_pairs_into_scenes(
    pairs: &[(String, String)],
    prefix: &str,
    bubbles_per_page: usize,
    pages_per_scene: usize,
    existing_pages: &HashSet<Vec<String>>,
) -> Result<Vec<CorpusScene>> {
    ensure!(bubbles_per_page >= 1 && pages_per_scene >= 1, "bubbles_per_page and pages_per_scene must be >= 1");
    let mut seen = existing_pages.clone();
    let mut scenes = Vec::new();
    let mut pages = Vec::new();
    let mut page_buf: Vec<&(String, String)> = Vec::new();

    let flush_page = |buf: &mut Vec<&(String, String)>, seen: &mut HashSet<Vec<String>>, pages: &mut Vec<CorpusPage>| {
        if buf.is_empty() {
            return;
        }
        let ja_vec: Vec<String> = buf.iter().map(|(j, _)| j.clone()).collect();
        let vi_vec: Vec<String> = buf.iter().map(|(_, v)| v.clone()).collect();
        buf.clear();
        if seen.insert(ja_vec.clone()) {
            pages.push(CorpusPage { ja: ja_vec, vi: vi_vec });
        }
    };

    for pair in pairs {
        page_buf.push(pair);
        if page_buf.len() < bubbles_per_page {
            continue;
        }
        flush_page(&mut page_buf, &mut seen, &mut pages);
        if pages.len() == pages_per_scene {
            scenes.push(CorpusScene {
                id: format!("{prefix}-{:05}", scenes.len() + 1),
                pages: std::mem::take(&mut pages),
            });
        }
    }

    flush_page(&mut page_buf, &mut seen, &mut pages);
    if !pages.is_empty() {
        scenes.push(CorpusScene {
            id: format!("{prefix}-{:05}", scenes.len() + 1),
            pages,
        });
    }

    Ok(scenes)
}
