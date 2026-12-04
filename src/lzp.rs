use std::fs::File;
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::Serialize;
use zip::ZipArchive;

use crate::data::{
    Page, json_object, koharu_keys, lilyzono_keys, parse_json_unique_keys, remap_keys,
};
use crate::prompt::{HISTORY_CHARS_LILYZONO, Message, PromptStyle, prompt_for};
use crate::validate::validate_translation;

#[derive(Clone, Debug, Serialize)]
pub struct ExportedPage {
    pub ja: Vec<String>,
    pub vi: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub sfx: Vec<usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub panels: Vec<Vec<usize>>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ExportedScene {
    pub id: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub guide: String,
    #[serde(skip_serializing_if = "serde_json::Map::is_empty")]
    pub glossary: serde_json::Map<String, serde_json::Value>,
    pub pages: Vec<ExportedPage>,
}

#[derive(Clone, Debug, Serialize)]
pub struct DpoPair {
    pub id: String,
    pub style: String,
    pub prompt: Vec<Message>,
    pub chosen: String,
    pub rejected: String,
}

pub fn read_lzp_manifest(path: &Path) -> Result<serde_json::Value> {
    let file = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
    let mut archive = ZipArchive::new(file).with_context(|| format!("Invalid zip {}", path.display()))?;
    let mut entry = archive
        .by_name("project.json")
        .with_context(|| format!("{}: missing project.json", path.display()))?;
    let mut contents = String::new();
    entry.read_to_string(&mut contents)?;
    let manifest = parse_json_unique_keys(&contents)?;
    ensure!(
        manifest.get("app").and_then(|v| v.as_str()) == Some("Lilyzono")
            && manifest.get("version").and_then(|v| v.as_u64()) == Some(2),
        "{}: expected Lilyzono LZP v2 manifest",
        path.display()
    );
    let pages = manifest
        .get("pages")
        .and_then(|v| v.as_array())
        .with_context(|| format!("{}: missing pages array", path.display()))?;
    ensure!(!pages.is_empty(), "{}: project has no pages", path.display());
    Ok(manifest)
}

fn extract_page_metadata(entries: &[serde_json::Value]) -> (Vec<(String, String)>, Vec<usize>, Vec<Vec<usize>>) {
    let mut kept = Vec::new();
    let mut sfx_indices = Vec::new();
    let mut panel_buckets: Vec<(String, Vec<usize>)> = Vec::new();

    for entry in entries {
        let ja = entry.get("ja").and_then(|v| v.as_str()).unwrap_or("").trim();
        let vi = entry
            .get("translation")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if ja.is_empty() {
            continue;
        }
        let idx = kept.len();
        kept.push((ja.to_owned(), vi.to_owned()));
        if entry.get("kind").and_then(|v| v.as_str()) == Some("free_text") {
            sfx_indices.push(idx);
        }
        if let Some(panel) = entry.get("panel").and_then(|v| v.as_object())
            && let (Some(l), Some(t), Some(r), Some(b)) = (
                panel.get("left").and_then(|v| v.as_f64()),
                panel.get("top").and_then(|v| v.as_f64()),
                panel.get("right").and_then(|v| v.as_f64()),
                panel.get("bottom").and_then(|v| v.as_f64()),
            )
        {
            let key = format!("{l:.3},{t:.3},{r:.3},{b:.3}");
            if let Some((_, list)) = panel_buckets.iter_mut().find(|(k, _)| k == &key) {
                list.push(idx);
            } else {
                panel_buckets.push((key, vec![idx]));
            }
        }
    }

    let panels: Vec<Vec<usize>> = panel_buckets.into_iter().map(|(_, g)| g).collect();
    let panels_out = if panels.len() >= 2 { panels } else { Vec::new() };
    (kept, sfx_indices, panels_out)
}

pub fn lzp_to_scene(
    path: &Path,
    scene_id: Option<&str>,
    guide: &str,
    glossary: &[(String, String)],
    skip_invalid: bool,
) -> Result<ExportedScene> {
    let manifest = read_lzp_manifest(path)?;
    let pages = manifest["pages"].as_array().expect("checked in read_lzp_manifest");
    let mut pages_out = Vec::new();

    for (page_idx, page) in pages.iter().enumerate() {
        let Some(entries) = page.get("entries").and_then(|v| v.as_array()) else {
            continue;
        };
        let (kept, sfx_indices, panels) = extract_page_metadata(entries);
        if kept.is_empty() {
            continue;
        }
        let ja_list: Vec<String> = kept.iter().map(|(j, _)| j.clone()).collect();
        let vi_list: Vec<String> = kept.iter().map(|(_, v)| v.clone()).collect();
        if vi_list.iter().any(|v| v.is_empty()) {
            if skip_invalid {
                continue;
            }
            anyhow::bail!("{}: page {} has untranslated Japanese regions", path.display(), page_idx + 1);
        }

        let keys = koharu_keys(ja_list.len());
        let source: Vec<(String, String)> = keys.iter().cloned().zip(ja_list.iter().cloned()).collect();
        let candidate: Vec<(String, String)> = keys.into_iter().zip(vi_list.iter().cloned()).collect();
        let check = validate_translation(
            &json_object(&candidate),
            &source,
            None,
            None,
            glossary,
            false,
        );
        if !check.ok {
            if skip_invalid {
                continue;
            }
            anyhow::bail!(
                "{}: page {} failed validation: {:?}",
                path.display(),
                page_idx + 1,
                check.errors
            );
        }

        pages_out.push(ExportedPage {
            ja: ja_list,
            vi: vi_list,
            sfx: sfx_indices,
            panels,
        });
    }

    ensure!(!pages_out.is_empty(), "{}: no valid translated pages found", path.display());

    let mut gloss_map = serde_json::Map::new();
    for (k, v) in glossary {
        gloss_map.insert(k.clone(), serde_json::Value::String(v.clone()));
    }
    let resolved_id = scene_id
        .map(ToOwned::to_owned)
        .or_else(|| path.file_stem().and_then(|s| s.to_str()).map(ToOwned::to_owned))
        .unwrap_or_else(|| "lzp-scene".to_owned());

    Ok(ExportedScene {
        id: resolved_id,
        guide: guide.trim().to_owned(),
        glossary: gloss_map,
        pages: pages_out,
    })
}

pub fn extract_dpo_pairs(
    draft_path: &Path,
    proofread_path: &Path,
    style: PromptStyle,
    guide: &str,
    glossary: &[(String, String)],
) -> Result<Vec<DpoPair>> {
    let draft_manifest = read_lzp_manifest(draft_path)?;
    let proof_manifest = read_lzp_manifest(proofread_path)?;
    let draft_pages = draft_manifest["pages"].as_array().expect("checked");
    let proof_pages = proof_manifest["pages"].as_array().expect("checked");
    ensure!(
        draft_pages.len() == proof_pages.len(),
        "Draft and proofread LZP archives must have the same number of pages"
    );

    let mut pairs = Vec::new();
    let mut history: Vec<Page> = Vec::new();
    let scene_id = proofread_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("lzp");

    for (idx, (d_page, p_page)) in draft_pages.iter().zip(proof_pages.iter()).enumerate() {
        let d_entries = d_page.get("entries").and_then(|v| v.as_array()).map(Vec::as_slice).unwrap_or(&[]);
        let p_entries = p_page.get("entries").and_then(|v| v.as_array()).map(Vec::as_slice).unwrap_or(&[]);
        let (d_kept, _, _) = extract_page_metadata(d_entries);
        let (p_kept, sfx_indices, panels) = extract_page_metadata(p_entries);

        if p_kept.is_empty()
            || d_kept.len() != p_kept.len()
            || d_kept.iter().zip(p_kept.iter()).any(|((dj, _), (pj, _))| dj != pj)
        {
            continue;
        }
        if d_kept.iter().any(|(_, v)| v.is_empty()) || p_kept.iter().any(|(_, v)| v.is_empty()) {
            continue;
        }

        let k_keys = koharu_keys(p_kept.len());
        let source_k: Vec<(String, String)> = k_keys
            .iter()
            .cloned()
            .zip(p_kept.iter().map(|(ja, _)| ja.clone()))
            .collect();
        let chosen_k: Vec<(String, String)> = k_keys
            .iter()
            .cloned()
            .zip(p_kept.iter().map(|(_, vi)| vi.clone()))
            .collect();
        let rejected_k: Vec<(String, String)> = k_keys
            .iter()
            .cloned()
            .zip(d_kept.iter().map(|(_, vi)| vi.clone()))
            .collect();

        if chosen_k != rejected_k {
            let check = validate_translation(
                &json_object(&chosen_k),
                &source_k,
                None,
                None,
                glossary,
                false,
            );
            if check.ok {
                let sfx_keys: Vec<String> = sfx_indices.iter().map(|&i| k_keys[i].clone()).collect();
                let panel_groups: Vec<Vec<String>> = panels
                    .iter()
                    .map(|grp| grp.iter().map(|&i| k_keys[i].clone()).collect())
                    .collect();
                let messages = prompt_for(
                    &source_k,
                    &history,
                    style,
                    guide,
                    glossary,
                    &sfx_keys,
                    &panel_groups,
                    None,
                    HISTORY_CHARS_LILYZONO,
                );
                let (chosen_out, rejected_out) = match style {
                    PromptStyle::Lilyzono => {
                        let b_keys = lilyzono_keys(p_kept.len());
                        (
                            json_object(&remap_keys(&chosen_k, &b_keys)?),
                            json_object(&remap_keys(&rejected_k, &b_keys)?),
                        )
                    }
                    PromptStyle::Koharu => (json_object(&chosen_k), json_object(&rejected_k)),
                };
                pairs.push(DpoPair {
                    id: format!("{scene_id}-p{}", idx + 1),
                    style: style.as_str().to_owned(),
                    prompt: messages,
                    chosen: chosen_out,
                    rejected: rejected_out,
                });
            }
        }

        history.push(Page::new(source_k, chosen_k));
    }

    Ok(pairs)
}

pub fn load_glossary_file(path: Option<&Path>) -> Result<Vec<(String, String)>> {
    let Some(path) = path else {
        return Ok(Vec::new());
    };
    let text = std::fs::read_to_string(path)?;
    let val = parse_json_unique_keys(&text)?;
    let obj = val.as_object().context("Glossary file must be a JSON object")?;
    let mut out = Vec::with_capacity(obj.len());
    for (k, v) in obj {
        let vi = v.as_str().context("Glossary values must be strings")?.to_owned();
        out.push((k.clone(), vi));
    }
    Ok(out)
}
