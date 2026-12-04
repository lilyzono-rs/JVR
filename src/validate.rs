use serde::Serialize;

use crate::data::{map_entries_to_map, parse_unique_json_object};

#[derive(Clone, Debug, Serialize)]
pub struct ValidationResult {
    pub ok: bool,
    pub parsed: Option<Vec<(String, String)>>,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    pub json_valid: bool,
    pub keys_exact: bool,
    pub kana_free: bool,
    pub cjk_free: bool,
    pub echo_free: bool,
    pub repetition_free: bool,
    pub glossary_hits: usize,
    pub glossary_total: usize,
}

pub fn is_kana(c: char) -> bool {
    matches!(
        c,
        '\u{3041}'..='\u{3096}'
            | '\u{30a1}'..='\u{30fa}'
            | '\u{31f0}'..='\u{31ff}'
            | '\u{ff66}'..='\u{ff9f}'
    )
}

pub fn has_kana(text: &str) -> bool {
    text.chars().any(is_kana)
}

pub fn is_cjk_han(c: char) -> bool {
    matches!(c, '\u{4e00}'..='\u{9fff}')
}

pub fn has_cjk_han(text: &str) -> bool {
    text.chars().any(is_cjk_han)
}

pub fn has_repetition_loop(text: &str) -> bool {
    let mut prev: Option<char> = None;
    let mut streak = 0usize;
    for ch in text.chars() {
        if Some(ch) == prev {
            streak += 1;
            if streak >= 12 {
                return true;
            }
        } else {
            prev = Some(ch);
            streak = 1;
        }
    }

    let words: Vec<String> = text.split_whitespace().map(|w| w.to_lowercase()).collect();
    for n in 2..=5 {
        if words.len() < n * 4 {
            continue;
        }
        for start in 0..=(words.len() - n * 4) {
            let chunk = &words[start..start + n];
            if (1..4).all(|k| &words[start + k * n..start + (k + 1) * n] == chunk) {
                return true;
            }
        }
    }
    false
}

pub fn extract_json_text(raw: &str) -> (&str, bool) {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        let after_lang = rest
            .strip_prefix("json")
            .or_else(|| rest.strip_prefix("JSON"))
            .unwrap_or(rest);
        if let Some(body) = after_lang.strip_suffix("```") {
            let cleaned = body.trim_start_matches(['\r', '\n', ' ', '\t']).trim_end();
            return (cleaned, true);
        }
    }
    (trimmed, false)
}

pub fn normalize_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn validate_translation(
    raw: &str,
    source: &[(String, String)],
    previous_source: Option<&[(String, String)]>,
    previous_translation: Option<&[(String, String)]>,
    glossary: &[(String, String)],
    allow_fences: bool,
) -> ValidationResult {
    let mut errors = Vec::new();
    let mut warnings = Vec::new();

    let (candidate_text, fenced) = if allow_fences {
        extract_json_text(raw)
    } else {
        (raw, false)
    };
    if fenced {
        warnings.push("wrapped_in_markdown_fence".to_owned());
    }

    let mut json_valid = false;
    let mut keys_exact = false;
    let mut parsed: Option<Vec<(String, String)>> = None;

    match parse_unique_json_object(candidate_text) {
        Err(err) => {
            errors.push(format!("invalid_json: {err}"));
        }
        Ok(loaded) => {
            json_valid = true;
            let loaded_map = map_entries_to_map(&loaded);
            let source_map = map_entries_to_map(source);
            let missing: Vec<&str> = source
                .iter()
                .filter(|(k, _)| !loaded_map.contains_key(k.as_str()))
                .map(|(k, _)| k.as_str())
                .collect();
            let extra: Vec<&str> = loaded
                .iter()
                .filter(|(k, _)| !source_map.contains_key(k.as_str()))
                .map(|(k, _)| k.as_str())
                .collect();
            if !missing.is_empty() || !extra.is_empty() {
                errors.push(format!("key_mismatch: missing={missing:?} extra={extra:?}"));
            } else {
                keys_exact = true;
                let ordered = source
                    .iter()
                    .map(|(k, _)| (k.clone(), normalize_whitespace(loaded_map[k.as_str()])))
                    .collect();
                parsed = Some(ordered);
            }
        }
    }

    let mut kana_free = true;
    let mut cjk_free = true;
    let mut repetition_free = true;
    let mut echo_free = true;
    let mut glossary_hits = 0usize;
    let mut glossary_total = 0usize;

    if let Some(ref tr_entries) = parsed {
        for (key, value) in tr_entries {
            if has_kana(value) {
                kana_free = false;
                errors.push(format!("kana_leakage: {key}"));
            }
            if has_cjk_han(value) {
                cjk_free = false;
                errors.push(format!("cjk_han_leakage: {key}"));
            }
            if has_repetition_loop(value) {
                repetition_free = false;
                errors.push(format!("repetition_loop: {key}"));
            }
        }

        if let (Some(prev_src), Some(prev_tr)) = (previous_source, previous_translation) {
            let prev_src_map = map_entries_to_map(prev_src);
            let prev_tr_map = map_entries_to_map(prev_tr);
            let echoed = source
                .iter()
                .zip(tr_entries.iter())
                .filter(|((k, ja), (_, vi))| {
                    prev_src_map.get(k.as_str()).is_some_and(|&pja| pja != ja.as_str())
                        && prev_tr_map.get(k.as_str()).is_some_and(|&pvi| pvi == vi.as_str())
                })
                .count();
            if echoed >= 2 && 2 * echoed >= source.len() {
                echo_free = false;
                errors.push(format!("echoed_previous_page: {echoed}/{}", source.len()));
            }
        }

        if !glossary.is_empty() {
            let tr_map = map_entries_to_map(tr_entries);
            for (ja_term, vi_term) in glossary {
                let target_lower = vi_term.to_lowercase();
                for (key, ja_line) in source {
                    if !ja_line.contains(ja_term.as_str()) {
                        continue;
                    }
                    glossary_total += 1;
                    if tr_map[key.as_str()].to_lowercase().contains(&target_lower) {
                        glossary_hits += 1;
                    } else {
                        warnings.push(format!("glossary_miss: {key} ({ja_term} -> {vi_term})"));
                    }
                }
            }
        }
    }

    let ok = parsed.is_some() && errors.is_empty();
    ValidationResult {
        ok,
        parsed,
        errors,
        warnings,
        json_valid,
        keys_exact,
        kana_free,
        cjk_free,
        echo_free,
        repetition_free,
        glossary_hits,
        glossary_total,
    }
}
