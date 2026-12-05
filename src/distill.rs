use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::thread;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::data::{
    Page, SfxLexicon, koharu_keys, lilyzono_keys, parse_json_unique_keys, remap_keys,
};
use crate::prompt::{
    HISTORY_CHARS_LILYZONO, Message, PromptStyle, prompt_for, teacher_system_for_distill,
};
use crate::pronouns::{format_ja_pronoun_cues, summarize_pronoun_lock};
use crate::validate::validate_translation_full;

#[derive(Clone, Debug, Deserialize)]
pub struct RawPage {
    pub ja: Vec<String>,
    #[serde(default)]
    pub sfx: Vec<usize>,
    #[serde(default)]
    pub panels: Vec<Vec<usize>>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct RawScene {
    pub id: String,
    #[serde(default)]
    pub guide: String,
    #[serde(default)]
    pub glossary: serde_json::Map<String, serde_json::Value>,
    pub pages: Vec<RawPage>,
}

#[derive(Clone, Debug, Serialize)]
pub struct DistilledPage {
    pub ja: Vec<String>,
    pub vi: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub sfx: Vec<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub panels: Vec<Vec<usize>>,
}

#[derive(Clone, Debug, Serialize)]
pub struct DistilledScene {
    pub id: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub guide: String,
    #[serde(skip_serializing_if = "serde_json::Map::is_empty")]
    pub glossary: serde_json::Map<String, serde_json::Value>,
    pub pages: Vec<DistilledPage>,
}

pub fn read_raw_scenes(path: &Path) -> Result<Vec<RawScene>> {
    let file = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
    let reader = BufReader::new(file);
    let mut scenes = Vec::new();
    for (idx, line_res) in reader.lines().enumerate() {
        let line = line_res?;
        let trimmed = line.trim_start_matches('\u{feff}').trim();
        if trimmed.is_empty() {
            continue;
        }
        let val = parse_json_unique_keys(trimmed)
            .with_context(|| format!("{}:{}: invalid JSON", path.display(), idx + 1))?;
        let scene: RawScene = serde_json::from_value(val)
            .with_context(|| format!("{}:{}: invalid raw scene schema", path.display(), idx + 1))?;
        ensure!(!scene.id.trim().is_empty() && !scene.pages.is_empty(), "Missing scene id or pages");
        scenes.push(scene);
    }
    Ok(scenes)
}

pub fn read_done_ids(output_path: &Path) -> Result<HashSet<String>> {
    let mut done = HashSet::new();
    if !output_path.exists() {
        return Ok(done);
    }
    let file = File::open(output_path)?;
    let reader = BufReader::new(file);
    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed)
            && let Some(id) = val.get("id").and_then(|v| v.as_str())
        {
            done.insert(id.to_owned());
        }
    }
    Ok(done)
}

fn match_sfx_hints(ja_lines: &[String], lexicon: Option<&SfxLexicon>) -> Vec<(String, String)> {
    let Some(lex) = lexicon else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in &lex.entries {
        if ja_lines.iter().any(|line| line.contains(&entry.ja)) {
            out.push((entry.ja.clone(), entry.vi.clone()));
            if out.len() >= 12 {
                break;
            }
        }
    }
    out
}

pub fn distill_scene<F>(
    raw_scene: &RawScene,
    style: PromptStyle,
    sleep_duration: Duration,
    mut caller: F,
) -> Result<DistilledScene>
where
    F: FnMut(&[Message]) -> Result<String>,
{
    distill_scene_with_options(raw_scene, style, sleep_duration, None, true, true, &mut caller)
}

pub fn distill_scene_with_options<F>(
    raw_scene: &RawScene,
    style: PromptStyle,
    sleep_duration: Duration,
    lexicon: Option<&SfxLexicon>,
    strict_vi: bool,
    lock_pronouns: bool,
    mut caller: F,
) -> Result<DistilledScene>
where
    F: FnMut(&[Message]) -> Result<String>,
{
    let mut glossary_pairs = Vec::new();
    for (k, v) in &raw_scene.glossary {
        let s = v.as_str().context("glossary values must be strings")?.to_owned();
        glossary_pairs.push((k.clone(), s));
    }

    let all_ja: Vec<String> = raw_scene
        .pages
        .iter()
        .flat_map(|p| p.ja.iter().cloned())
        .collect();
    let sfx_hints = match_sfx_hints(&all_ja, lexicon);

    let mut history: Vec<Page> = Vec::new();
    let mut prev_vi_pages: Vec<Vec<String>> = Vec::new();
    let mut prev_source: Option<Vec<(String, String)>> = None;
    let mut prev_translation: Option<Vec<(String, String)>> = None;
    let mut out_pages = Vec::with_capacity(raw_scene.pages.len());

    for (page_idx, raw_page) in raw_scene.pages.iter().enumerate() {
        ensure!(!raw_page.ja.is_empty(), "{}/p{}: empty ja array", raw_scene.id, page_idx + 1);
        let k_keys = koharu_keys(raw_page.ja.len());
        let source_k: Vec<(String, String)> = k_keys.iter().cloned().zip(raw_page.ja.iter().cloned()).collect();
        let sfx_keys: Vec<String> = raw_page.sfx.iter().map(|&i| k_keys[i].clone()).collect();
        let panel_groups: Vec<Vec<String>> = raw_page
            .panels
            .iter()
            .map(|grp| grp.iter().map(|&i| k_keys[i].clone()).collect())
            .collect();

        let eval_source = match style {
            PromptStyle::Lilyzono => remap_keys(&source_k, &lilyzono_keys(raw_page.ja.len()))?,
            PromptStyle::Koharu => source_k.clone(),
        };

        let mut parsed_opt = None;
        let mut last_errors: Vec<String> = Vec::new();
        for attempt in 0..2 {
            if !sleep_duration.is_zero() && (page_idx > 0 || attempt > 0) {
                thread::sleep(sleep_duration);
            }
            let hist_slice: &[Page] = if attempt == 0 { &history } else { &[] };
            let mut messages = prompt_for(
                &source_k,
                hist_slice,
                style,
                &raw_scene.guide,
                &glossary_pairs,
                &sfx_keys,
                &panel_groups,
                None,
                HISTORY_CHARS_LILYZONO,
            );
            messages[0].content = teacher_system_for_distill(&messages[0].content, &sfx_hints);
            if lock_pronouns {
                if !prev_vi_pages.is_empty() {
                    let refs: Vec<&[String]> = prev_vi_pages.iter().map(Vec::as_slice).collect();
                    if let Some(lock_hint) = summarize_pronoun_lock(&refs) {
                        messages[0].content.push_str("\n\n");
                        messages[0].content.push_str(&lock_hint);
                    }
                }
                let ja_refs: Vec<&str> = raw_page.ja.iter().map(String::as_str).collect();
                if let Some(ja_cues) = format_ja_pronoun_cues(&ja_refs) {
                    messages[0].content.push_str("\n\n");
                    messages[0].content.push_str(&ja_cues);
                }
            }
            if attempt == 1 && !last_errors.is_empty() {
                messages[0].content.push_str(&format!(
                    "\n\n[Retry Correction]\nPrevious output failed validation checks: {}. Fix every listed issue and output valid JSON only.",
                    last_errors.join("; ")
                ));
            }
            let reply = caller(&messages)?;
            let check = validate_translation_full(
                &reply,
                &eval_source,
                prev_source.as_deref(),
                prev_translation.as_deref(),
                Some(&prev_vi_pages),
                &glossary_pairs,
                None,
                true,
                strict_vi,
            );
            if check.ok {
                parsed_opt = check.parsed;
                break;
            }
            last_errors = check.errors;
        }

        let Some(parsed) = parsed_opt else {
            bail!("{}/p{} failed distillation: {:?}", raw_scene.id, page_idx + 1, last_errors);
        };

        let vi_in_order: Vec<String> = parsed.iter().map(|(_, v)| v.clone()).collect();
        let vi_k: Vec<(String, String)> = k_keys.into_iter().zip(vi_in_order.iter().cloned()).collect();
        prev_vi_pages.push(vi_in_order.clone());
        history.push(Page::new(source_k, vi_k));
        prev_source = Some(eval_source);
        prev_translation = Some(parsed);

        out_pages.push(DistilledPage {
            ja: raw_page.ja.clone(),
            vi: vi_in_order,
            sfx: raw_page.sfx.clone(),
            panels: raw_page.panels.clone(),
        });
    }

    Ok(DistilledScene {
        id: raw_scene.id.clone(),
        guide: raw_scene.guide.clone(),
        glossary: raw_scene.glossary.clone(),
        pages: out_pages,
    })
}
