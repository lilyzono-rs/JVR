use std::collections::HashSet;
use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::Result;

use crate::data::{
    Page, Scene, json_object, koharu_json_pretty, lilyzono_keys, remap_keys,
};
use crate::lzp::DpoPair;
use crate::prompt::{HISTORY_CHARS_LILYZONO, PromptStyle, prompt_for_with_format};
use crate::pronouns::{
    PronounRegister, classify_vi_registers, format_ja_pronoun_cues, summarize_pronoun_lock,
};
use crate::sft::SftStyle;
use crate::validate::{
    clean_vi_translation, is_short_kana_sfx, validate_translation_full,
};

#[derive(Clone, Debug)]
pub struct DpoExportOptions {
    pub style: SftStyle,
    pub lock_pronouns: bool,
    pub seed: u64,
}

impl Default for DpoExportOptions {
    fn default() -> Self {
        Self {
            style: SftStyle::Mixed,
            lock_pronouns: true,
            seed: 4126,
        }
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

fn capitalize_like(sample: &str, replacement: &str) -> String {
    let is_upper = sample.chars().next().is_some_and(|c| c.is_uppercase());
    if !is_upper {
        return replacement.to_owned();
    }
    let mut chars = replacement.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut out: String = first.to_uppercase().collect();
    out.push_str(chars.as_str());
    out
}

fn replace_whole_phrase_ci(text: &str, target_lower: &str, repl_lower: &str) -> String {
    let lower = text.to_lowercase();
    if !lower.contains(target_lower) {
        return text.to_owned();
    }
    let t_chars: Vec<char> = target_lower.chars().collect();
    let src_chars: Vec<char> = text.chars().collect();
    let lc_chars: Vec<char> = src_chars
        .iter()
        .map(|c| c.to_lowercase().next().unwrap_or(*c))
        .collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < src_chars.len() {
        if i + t_chars.len() <= lc_chars.len() && lc_chars[i..i + t_chars.len()] == t_chars[..] {
            let left_ok = i == 0 || !src_chars[i - 1].is_alphabetic();
            let right_idx = i + t_chars.len();
            let right_ok = right_idx == src_chars.len() || !src_chars[right_idx].is_alphabetic();
            if left_ok && right_ok {
                let sample: String = src_chars[i..right_idx].iter().collect();
                out.push_str(&capitalize_like(&sample, repl_lower));
                i = right_idx;
                continue;
            }
        }
        out.push(src_chars[i]);
        i += 1;
    }
    out
}

fn corrupt_pronoun_drift(page: &Page) -> Option<Vec<(String, String)>> {
    let mut out = page.vi.clone();
    let mut changed = false;

    for (idx, (_, ja)) in page.ja.iter().enumerate() {
        if ja.contains("そっち") || ja.contains("こっち") {
            let line = &mut out[idx].1;
            let orig = line.clone();
            let mut next = replace_whole_phrase_ci(line, "em", "bên đó");
            next = replace_whole_phrase_ci(&next, "cậu", "bên đó");
            next = replace_whole_phrase_ci(&next, "chị", "bên đó");
            next = replace_whole_phrase_ci(&next, "anh", "bên đó");
            if next == orig {
                next = format!("Bên đó sao rồi, {}", orig.trim());
            }
            *line = next;
            changed = true;
            break;
        }
    }

    if !changed {
        let vi_refs: Vec<&str> = page.vi.iter().map(|(_, v)| v.as_str()).collect();
        let regs = classify_vi_registers(&vi_refs);
        if regs.iter().all(|r| *r == PronounRegister::Neutral || *r == PronounRegister::ToiAnhChi) {
            return None;
        }
        const MULTI_TO_TOI: &[(&str, &str)] = &[
            ("tại hạ", "tôi"),
            ("lão phu", "tôi"),
            ("hạ thần", "tôi"),
            ("vi thần", "tôi"),
            ("thần thiếp", "tôi"),
        ];
        const MULTI_TO_BAN: &[(&str, &str)] = &[
            ("bệ hạ", "bạn"),
            ("điện hạ", "bạn"),
            ("các hạ", "bạn"),
            ("tiểu tử", "bạn"),
            ("tiểu thư", "bạn"),
            ("sư phụ", "bạn"),
        ];
        const SINGLE_TO_TOI: &[&str] = &[
            "tớ", "mình", "em", "con", "cháu", "tao", "thần", "trẫm", "ta", "huynh", "đệ", "muội",
        ];
        const SINGLE_TO_BAN: &[&str] = &[
            "cậu", "mày", "ngươi", "mi", "chị", "anh", "mẹ", "bố", "cha", "ông", "bà", "chú", "bác",
            "cô", "dì", "thầy",
        ];

        for (idx, (_, ja)) in page.ja.iter().enumerate() {
            if page.sfx_keys.iter().any(|k| k == &page.ja[idx].0) || is_short_kana_sfx(ja) {
                continue;
            }
            let orig = out[idx].1.clone();
            let mut next = orig.clone();
            for &(pat, rep) in MULTI_TO_TOI.iter().chain(MULTI_TO_BAN.iter()) {
                next = replace_whole_phrase_ci(&next, pat, rep);
            }
            for &pat in SINGLE_TO_TOI {
                next = replace_whole_phrase_ci(&next, pat, "tôi");
            }
            for &pat in SINGLE_TO_BAN {
                next = replace_whole_phrase_ci(&next, pat, "bạn");
            }
            if ja.contains("先輩") && !next.to_lowercase().contains("tiền bối") {
                next = format!("Tiền bối ơi, bạn ổn không? {next}");
            }
            if next != orig {
                out[idx].1 = next;
                changed = true;
            }
        }
        if !changed
            && let Some((idx, (_, _ja))) = page
                .ja
                .iter()
                .enumerate()
                .find(|(i, (_, j))| !page.sfx_keys.iter().any(|k| k == &page.ja[*i].0) && !is_short_kana_sfx(j))
        {
            out[idx].1 = format!("Bạn nghĩ sao hả? {}", out[idx].1);
            changed = true;
        }
    }

    changed.then_some(out)
}

fn corrupt_repetition_loop(page: &Page, variant: usize) -> Option<Vec<(String, String)>> {
    let target_idx = page
        .vi
        .iter()
        .enumerate()
        .filter(|(i, (_, v))| {
            !page.sfx_keys.iter().any(|k| k == &page.ja[*i].0)
                && !is_short_kana_sfx(&page.ja[*i].1)
                && v.split_whitespace().count() >= 2
        })
        .max_by_key(|(_, (_, v))| v.chars().count())
        .map(|(i, _)| i)?;

    let mut out = page.vi.clone();
    let orig = out[target_idx].1.trim().to_owned();
    let words: Vec<&str> = orig.split_whitespace().collect();

    let mutated = match variant % 3 {
        0 => {
            let first = words[0]
                .trim_matches(|c: char| !c.is_alphabetic())
                .to_lowercase();
            if first.is_empty() {
                format!("Không, không, không {orig}")
            } else {
                let cap = capitalize_like(words[0], &first);
                let rest = if words.len() > 1 {
                    words[1..].join(" ")
                } else {
                    String::new()
                };
                if rest.is_empty() {
                    format!("{cap} {first} {first} {first}")
                } else {
                    format!("{cap}, {first}, {first} {rest}")
                }
            }
        }
        1 => {
            let clean_body = orig.trim_end_matches(['.', '!', '?', '…']).trim();
            if clean_body.split_whitespace().count() >= 3 {
                format!("{clean_body}, {}, {}", clean_body.to_lowercase(), orig)
            } else {
                format!("{orig} {orig} {orig}")
            }
        }
        _ => {
            if variant % 2 == 0 {
                format!("{orig} tôitôitôitôi")
            } else {
                format!("{orig} àààààà!")
            }
        }
    };

    if mutated == out[target_idx].1 {
        return None;
    }
    out[target_idx].1 = mutated;
    Some(out)
}

fn corrupt_romaji_sfx(page: &Page, variant: usize) -> Option<Vec<(String, String)>> {
    const BAD_SFX: &[&str] = &["Doki-doki", "Ko-on", "Shiin", "Gatan"];
    let target_idx = page
        .ja
        .iter()
        .enumerate()
        .find(|(_, (_, j))| is_short_kana_sfx(j))
        .map(|(i, _)| i)?;
    let mut out = page.vi.clone();
    let bad = BAD_SFX[variant % BAD_SFX.len()];
    if out[target_idx].1 == bad {
        return None;
    }
    out[target_idx].1 = bad.to_owned();
    Some(out)
}

fn corrupt_cross_bubble_echo(page: &Page) -> Option<Vec<(String, String)>> {
    if page.vi.len() < 3 {
        return None;
    }
    let mut distinct_ja = HashSet::new();
    for (_, ja) in &page.ja {
        distinct_ja.insert(ja.trim());
    }
    if distinct_ja.len() < 3 {
        return None;
    }
    let template = page
        .vi
        .iter()
        .map(|(_, v)| clean_vi_translation(v))
        .find(|v| v.chars().count() >= 6)?;

    let mut out = page.vi.clone();
    let mut seen_ja = HashSet::new();
    let mut edited = 0usize;
    for (idx, (_, ja)) in page.ja.iter().enumerate() {
        if seen_ja.insert(ja.trim()) {
            out[idx].1 = template.clone();
            edited += 1;
            if edited >= 3 {
                break;
            }
        }
    }
    if edited >= 3 && out != page.vi {
        Some(out)
    } else {
        None
    }
}

fn render_output(entries: &[(String, String)], style: PromptStyle, pretty: bool) -> Result<String> {
    match style {
        PromptStyle::Koharu => {
            if pretty {
                Ok(koharu_json_pretty(entries))
            } else {
                Ok(json_object(entries))
            }
        }
        PromptStyle::Lilyzono => {
            let b_keys = lilyzono_keys(entries.len());
            Ok(json_object(&remap_keys(entries, &b_keys)?))
        }
    }
}

pub fn export_synthetic_dpo_pairs(
    scenes: &[Scene],
    opts: &DpoExportOptions,
) -> Result<Vec<DpoPair>> {
    let active_styles: &[PromptStyle] = match opts.style {
        SftStyle::Koharu => &[PromptStyle::Koharu],
        SftStyle::Lilyzono => &[PromptStyle::Lilyzono],
        SftStyle::Mixed => &[PromptStyle::Koharu, PromptStyle::Lilyzono],
    };

    let mut rng = SplitMix64(opts.seed);
    let mut pairs = Vec::new();

    for (scene_idx, scene) in scenes.iter().enumerate() {
        for (page_idx, page) in scene.pages.iter().enumerate() {
            let prev_vi_pages: Vec<Vec<String>> = scene.pages[..page_idx]
                .iter()
                .map(|p| p.vi.iter().map(|(_, v)| v.clone()).collect())
                .collect();
            let prev_vi_refs: Vec<&[String]> = prev_vi_pages.iter().map(Vec::as_slice).collect();
            let ja_refs: Vec<&str> = page.ja.iter().map(|(_, j)| j.as_str()).collect();

            let candidates: Vec<(&str, Option<Vec<(String, String)>>)> = vec![
                ("drift", corrupt_pronoun_drift(page)),
                ("repeat", corrupt_repetition_loop(page, scene_idx + page_idx)),
                ("sfx", corrupt_romaji_sfx(page, scene_idx + page_idx)),
                ("echo", corrupt_cross_bubble_echo(page)),
            ];

            for &current_style in active_styles {
                let koharu_pretty =
                    current_style == PromptStyle::Koharu && (scene_idx + page_idx) % 2 == 1;
                let mut messages = prompt_for_with_format(
                    &page.ja,
                    &scene.pages[..page_idx],
                    current_style,
                    &scene.guide,
                    &scene.glossary,
                    &page.sfx_keys,
                    &page.panels,
                    None,
                    HISTORY_CHARS_LILYZONO,
                    koharu_pretty,
                );
                if opts.lock_pronouns {
                    if !prev_vi_pages.is_empty()
                        && let Some(lock_hint) = summarize_pronoun_lock(&prev_vi_refs)
                    {
                        messages[0].content.push_str("\n\n");
                        messages[0].content.push_str(&lock_hint);
                    }
                    if let Some(ja_cues) = format_ja_pronoun_cues(&ja_refs) {
                        messages[0].content.push_str("\n\n");
                        messages[0].content.push_str(&ja_cues);
                    }
                }

                let eval_source = match current_style {
                    PromptStyle::Koharu => page.ja.clone(),
                    PromptStyle::Lilyzono => remap_keys(&page.ja, &lilyzono_keys(page.ja.len()))?,
                };
                let chosen = render_output(&page.vi, current_style, koharu_pretty)?;
                let chosen_check = validate_translation_full(
                    &chosen,
                    &eval_source,
                    None,
                    None,
                    Some(&prev_vi_pages),
                    &scene.glossary,
                    Some(&page.checks),
                    false,
                    true,
                );
                if !chosen_check.ok {
                    continue;
                }

                let style_label = if koharu_pretty {
                    "koharu-pretty"
                } else {
                    current_style.as_str()
                };

                for (kind, rejected_opt) in &candidates {
                    let Some(rejected_entries) = rejected_opt else {
                        continue;
                    };
                    let rejected = render_output(rejected_entries, current_style, koharu_pretty)?;
                    if chosen == rejected {
                        continue;
                    }
                    let rej_check = validate_translation_full(
                        &rejected,
                        &eval_source,
                        None,
                        None,
                        Some(&prev_vi_pages),
                        &scene.glossary,
                        Some(&page.checks),
                        false,
                        true,
                    );
                    if rej_check.json_valid && rej_check.keys_exact && !rej_check.ok {
                        pairs.push(DpoPair {
                            id: format!("{}-p{}-{}-{}", scene.id, page_idx + 1, style_label, kind),
                            style: style_label.to_owned(),
                            prompt: messages.clone(),
                            chosen: chosen.clone(),
                            rejected,
                        });
                    }
                }
            }
        }
    }

    rng.shuffle(&mut pairs);
    Ok(pairs)
}

pub fn write_dpo_jsonl(pairs: &[DpoPair], path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)?;
    let mut writer = BufWriter::new(file);
    for pair in pairs {
        serde_json::to_writer(&mut writer, pair)?;
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    Ok(())
}
