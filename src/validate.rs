use std::collections::{HashMap, HashSet};

use serde::Serialize;

use crate::data::{PageChecks, map_entries_to_map, parse_unique_json_object};
use crate::pronouns::{check_pronoun_drift, tokenize_vi_words};

const ROMAJI_SFX_TOKENS: &[&str] = &[
    "ko-on",
    "goon",
    "doki",
    "doki-doki",
    "dokidoki",
    "gatan",
    "shiiin",
    "shiin",
    "baki",
    "zaza",
    "zaaa",
    "pachin",
    "gogo",
    "gogogo",
    "kachi",
    "kachiri",
    "chirin",
    "fuwa",
    "saku",
    "pota",
    "kotsu",
    "pasha",
    "shuta",
    "kyu",
    "shupa",
    "gii",
    "gyooo",
    "pishii",
    "pishi",
    "zukyun",
    "bishi",
    "zashu",
    "dosa",
];

const MT_CALQUE_PHRASES: &[&str] = &[
    "bạn có ổn không",
    "đừng lo lắng, bạn",
    "không có vấn đề gì đâu bạn",
    "tôi hiểu rồi, bạn",
    "bạn của tôi ơi",
];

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
    pub romaji_sfx_free: bool,
    pub translationese_free: bool,
    pub conciseness_ok: bool,
    pub pronoun_consistent: bool,
    pub glossary_hits: usize,
    pub glossary_total: usize,
    pub cue_hits: usize,
    pub cue_total: usize,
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

pub fn is_short_kana_sfx(ja: &str) -> bool {
    let trimmed = ja.trim();
    let count = trimmed.chars().count();
    if count == 0 || count > 12 {
        return false;
    }
    let mut kana_count = 0usize;
    for ch in trimmed.chars() {
        if is_kana(ch) || ch == 'ー' {
            kana_count += 1;
        } else if ch.is_whitespace() || matches!(ch, '！' | '!' | '？' | '?' | '…' | '・' | '、' | '。' | 'っ' | 'ッ') {
            continue;
        } else {
            return false;
        }
    }
    kana_count >= 2
}

pub fn detect_romaji_sfx(vi: &str) -> Option<&'static str> {
    let tokens: Vec<String> = vi
        .split(|c: char| !c.is_alphanumeric() && c != '-')
        .filter(|s| !s.is_empty())
        .map(|s| s.to_lowercase())
        .collect();
    for &bad in ROMAJI_SFX_TOKENS {
        if tokens.iter().any(|tok| tok == bad) {
            return Some(bad);
        }
    }
    None
}

pub fn detect_translationese<'a>(vi: &str, glossary: &[(String, String)]) -> Option<&'a str> {
    const EN_FUNCTION_WORDS: &[&str] = &[
        "the", "is", "are", "was", "were", "this", "that", "should", "would", "could", "seems",
        "inside", "active", "strong", "with", "from", "have", "has", "been", "will", "your",
        "they", "them", "their", "there", "here", "what", "where", "when", "which", "just",
        "like", "but", "and", "for", "into", "about",
    ];
    let lower = vi.to_lowercase();
    for &calque in MT_CALQUE_PHRASES {
        if lower.contains(calque) {
            return Some(calque);
        }
    }

    let words: Vec<&str> = vi
        .split_whitespace()
        .filter(|w| w.chars().any(|c| c.is_alphabetic()))
        .collect();
    if words.len() >= 4 && vi.is_ascii() {
        let mentions_glossary = glossary
            .iter()
            .any(|(_, target)| !target.is_empty() && lower.contains(&target.to_lowercase()));
        if !mentions_glossary {
            return Some("unaccented_ascii_sentence");
        }
    }
    let alpha_tokens = tokenize_vi_words(vi);
    if alpha_tokens.len() >= 4 {
        let en_hits = alpha_tokens
            .iter()
            .filter(|w| EN_FUNCTION_WORDS.contains(&w.as_str()))
            .count();
        if en_hits >= 2 {
            return Some("english_leak");
        }
    }
    None
}

pub fn is_bloated_balloon(ja: &str, vi: &str) -> bool {
    let vi_len = vi.chars().count();
    let ja_len = ja.chars().count().max(1);
    vi_len > 75 && (vi_len as f64) > (ja_len as f64) * 4.5
}

fn has_ja_triple_repeat(ja: &str) -> bool {
    let chars: Vec<char> = ja.trim().chars().collect();
    for w in 1..=3 {
        if chars.len() < w * 3 {
            continue;
        }
        for i in 0..=(chars.len() - w * 3) {
            if (1..3).all(|k| chars[i..i + w] == chars[i + k * w..i + (k + 1) * w]) {
                return true;
            }
        }
    }
    false
}

fn has_ja_dup_clause(ja: &str) -> bool {
    let chars: Vec<char> = ja.trim().chars().collect();
    if chars.len() < 8 {
        return false;
    }
    for len in 4..=(chars.len() / 2) {
        for i in 0..=(chars.len() - len * 2) {
            if chars[i..i + len] == chars[i + len..i + len * 2] {
                return true;
            }
        }
    }
    false
}

fn has_nospace_syllable_loop(token: &str) -> bool {
    let chars: Vec<char> = token.chars().collect();
    for len in 2..=4 {
        if chars.len() < len * 4 {
            continue;
        }
        for i in 0..=(chars.len() - len * 4) {
            let chunk = &chars[i..i + len];
            if (1..4).all(|k| &chars[i + k * len..i + (k + 1) * len] == chunk) {
                return true;
            }
        }
    }
    false
}

pub fn clean_vi_translation(text: &str) -> String {
    let mut s = normalize_whitespace(text);
    if s.len() >= 2
        && s.starts_with('"')
        && s.ends_with('"')
        && !s[1..s.len() - 1].contains('"')
    {
        s = s[1..s.len() - 1].trim().to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if matches!(ch, '.' | '!' | '?') {
            let start = i;
            while i < chars.len() && chars[i] == ch {
                i += 1;
            }
            let count = i - start;
            if ch == '.' && count >= 4 {
                out.push('…');
            } else if matches!(ch, '!' | '?') && count >= 4 {
                out.push(ch);
                out.push(ch);
            } else {
                for _ in 0..count {
                    out.push(ch);
                }
            }
        } else {
            out.push(ch);
            i += 1;
        }
    }
    out.trim().to_owned()
}

pub fn has_repetition_loop_for_source(vi: &str, ja: &str) -> bool {
    let cleaned = clean_vi_translation(vi);
    if cleaned.is_empty() {
        return false;
    }

    let mut prev: Option<char> = None;
    let mut streak = 0usize;
    for ch in cleaned.chars() {
        if ch.is_alphabetic() {
            let lc = ch.to_lowercase().next();
            if lc == prev {
                streak += 1;
                if streak >= 6 {
                    return true;
                }
            } else {
                prev = lc;
                streak = 1;
            }
        } else {
            prev = None;
            streak = 0;
        }
    }

    let ja_has_laugh = [
        "ハハ", "フフ", "ホホ", "アハ", "クス", "はは", "ふふ", "わは", "あは", "くす", "へへ", "笑",
    ]
    .iter()
    .any(|pat| ja.contains(pat));
    let words = tokenize_vi_words(&cleaned);
    if words.is_empty() {
        return false;
    }

    if !ja_has_laugh && words.iter().any(|w| has_nospace_syllable_loop(w)) {
        return true;
    }

    let ja_has_triple = has_ja_triple_repeat(ja);
    let short_sfx = is_short_kana_sfx(ja) && words.len() <= 4;
    let mut run = 1usize;
    for i in 1..words.len() {
        if words[i] == words[i - 1] {
            run += 1;
            if run >= 4 {
                return true;
            }
            let laugh_tok = matches!(
                words[i].as_str(),
                "ha" | "hi" | "hu" | "hê" | "hô" | "hà" | "hì" | "khà"
            );
            let interjection = laugh_tok
                || matches!(
                    words[i].as_str(),
                    "a" | "à" | "á" | "ơ" | "ư" | "không" | "khoan" | "đừng" | "đợi" | "ầm"
                );
            let sfx_ok = (words[i] == "ầm" && words.len() <= 4 && cleaned == cleaned.to_uppercase())
                || short_sfx;
            if run >= 3
                && !(ja_has_triple && interjection)
                && !(ja_has_laugh && laugh_tok)
                && !sfx_ok
            {
                return true;
            }
        } else {
            run = 1;
        }
    }

    // Repeated 2-word phrases occurring 3+ times consecutively.
    if words.len() >= 6 {
        for start in 0..=(words.len() - 6) {
            let chunk = &words[start..start + 2];
            if (1..3).all(|k| &words[start + k * 2..start + (k + 1) * 2] == chunk) {
                return true;
            }
        }
    }

    // Bridged 2-word near-repeats ("hôm nay của hôm nay").
    const NEAR_CONNECTORS: &[&str] = &["của", "và", "là", "ở", "cho", "với", "trong", "đã", "đang"];
    if words.len() >= 5 {
        for start in 0..=(words.len() - 5) {
            if NEAR_CONNECTORS.contains(&words[start + 2].as_str())
                && words[start] == words[start + 3]
                && words[start + 1] == words[start + 4]
            {
                return true;
            }
        }
    }

    // Repeated 3-8 word phrases occurring 2+ times consecutively.
    if !has_ja_dup_clause(ja) {
        for n in 3..=8 {
            if words.len() < n * 2 {
                continue;
            }
            for start in 0..=(words.len() - n * 2) {
                let chunk = &words[start..start + n];
                if &words[start + n..start + n * 2] == chunk {
                    return true;
                }
            }
        }
    }

    if words.len() >= 10 {
        let unique: HashSet<&str> = words.iter().map(String::as_str).collect();
        if (unique.len() as f64) / (words.len() as f64) < 0.42 {
            return true;
        }
    }

    false
}

pub fn has_repetition_loop(text: &str) -> bool {
    has_repetition_loop_for_source(text, "")
}

struct WordSpan {
    lower: String,
    end: usize,
}

fn word_spans(text: &str) -> Vec<WordSpan> {
    let mut spans = Vec::new();
    let mut active = false;
    let mut buf = String::new();
    for (idx, ch) in text.char_indices() {
        if ch.is_alphabetic() {
            active = true;
            for lc in ch.to_lowercase() {
                buf.push(lc);
            }
        } else if active {
            active = false;
            spans.push(WordSpan {
                lower: std::mem::take(&mut buf),
                end: idx,
            });
        }
    }
    if active {
        spans.push(WordSpan {
            lower: buf,
            end: text.len(),
        });
    }
    spans
}

fn collapse_char_streaks(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_alphabetic() {
            let lc = ch.to_lowercase().next();
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_alphabetic() && chars[j].to_lowercase().next() == lc {
                j += 1;
            }
            let keep = if j - i >= 6 { i + 3 } else { j };
            for &c in &chars[i..keep] {
                out.push(c);
            }
            i = j;
        } else {
            out.push(ch);
            i += 1;
        }
    }
    out
}

fn collapse_nospace_syllable_token(token: &str) -> String {
    let chars: Vec<char> = token.chars().collect();
    let lower_chars: Vec<char> = chars
        .iter()
        .map(|c| c.to_lowercase().next().unwrap_or(*c))
        .collect();
    for len in 2..=4 {
        if chars.len() < len * 4 {
            continue;
        }
        let mut i = 0usize;
        while i + len * 4 <= chars.len() {
            let chunk = &lower_chars[i..i + len];
            if (1..4).all(|k| &lower_chars[i + k * len..i + (k + 1) * len] == chunk) {
                let mut reps = 4usize;
                while i + (reps + 1) * len <= chars.len()
                    && &lower_chars[i + reps * len..i + (reps + 1) * len] == chunk
                {
                    reps += 1;
                }
                let mut rebuilt = String::new();
                for &c in &chars[..i + len] {
                    rebuilt.push(c);
                }
                for &c in &chars[i + reps * len..] {
                    rebuilt.push(c);
                }
                return collapse_nospace_syllable_token(&rebuilt);
            }
            i += 1;
        }
    }
    token.to_owned()
}

fn collapse_nospace_loops_in_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut alpha_buf = String::new();
    for ch in text.chars() {
        if ch.is_alphabetic() {
            alpha_buf.push(ch);
        } else {
            if !alpha_buf.is_empty() {
                out.push_str(&collapse_nospace_syllable_token(&alpha_buf));
                alpha_buf.clear();
            }
            out.push(ch);
        }
    }
    if !alpha_buf.is_empty() {
        out.push_str(&collapse_nospace_syllable_token(&alpha_buf));
    }
    out
}

pub fn repair_vi_translation(vi: &str, ja: &str) -> String {
    let mut s = clean_vi_translation(vi);
    if s.is_empty() {
        return s;
    }

    s = collapse_char_streaks(&s);

    let ja_has_laugh = [
        "ハハ", "フフ", "ホホ", "アハ", "クス", "はは", "ふふ", "わは", "あは", "くす", "へへ", "笑",
    ]
    .iter()
    .any(|pat| ja.contains(pat));
    let ja_has_triple = has_ja_triple_repeat(ja);

    if !ja_has_laugh {
        s = collapse_nospace_loops_in_text(&s);
    }

    // Collapse consecutive duplicate clauses of 3..=8 words (longest first).
    if !has_ja_dup_clause(ja) {
        loop {
            let spans = word_spans(&s);
            let mut replaced = false;
            for n in (3..=8).rev() {
                if spans.len() < n * 2 {
                    continue;
                }
                for start in 0..=(spans.len() - n * 2) {
                    let matches = (0..n).all(|k| spans[start + k].lower == spans[start + n + k].lower);
                    if matches {
                        let cut_start = spans[start + n - 1].end;
                        let cut_end = spans[start + n * 2 - 1].end;
                        let mut next_s = String::with_capacity(s.len());
                        next_s.push_str(&s[..cut_start]);
                        next_s.push_str(&s[cut_end..]);
                        s = next_s;
                        replaced = true;
                        break;
                    }
                }
                if replaced {
                    break;
                }
            }
            if !replaced {
                break;
            }
        }
    }

    // Collapse 3+ consecutive identical word stutters when not legitimately repeated in source.
    loop {
        let spans = word_spans(&s);
        let short_sfx = is_short_kana_sfx(ja) && spans.len() <= 4;
        let uppercase_sfx = s == s.to_uppercase();
        let mut replaced = false;
        let mut i = 0usize;
        while i < spans.len() {
            let mut j = i + 1;
            while j < spans.len() && spans[j].lower == spans[i].lower {
                j += 1;
            }
            let run = j - i;
            if run >= 3 {
                let word = spans[i].lower.as_str();
                let laugh_tok = matches!(
                    word,
                    "ha" | "hi" | "hu" | "hê" | "hô" | "hà" | "hì" | "khà"
                );
                let interjection = laugh_tok
                    || matches!(
                        word,
                        "a" | "à" | "á" | "ơ" | "ư" | "không" | "khoan" | "đừng" | "đợi" | "ầm"
                    );
                let sfx_ok = (word == "ầm" && spans.len() <= 4 && uppercase_sfx) || short_sfx;
                let exempt =
                    run < 4 && ((ja_has_triple && interjection) || (ja_has_laugh && laugh_tok) || sfx_ok);
                if !exempt {
                    let keep_end = if (ja_has_triple && interjection) || (ja_has_laugh && laugh_tok) || sfx_ok {
                        spans[i + 2].end
                    } else {
                        spans[i].end
                    };
                    let skip_end = spans[j - 1].end;
                    let mut next_s = String::with_capacity(s.len());
                    next_s.push_str(&s[..keep_end]);
                    next_s.push_str(&s[skip_end..]);
                    s = next_s;
                    replaced = true;
                    break;
                }
            }
            i = j;
        }
        if !replaced {
            break;
        }
    }

    // Collapse bridged 2-word near-repeats ("hôm nay của hôm nay" -> "hôm nay").
    const NEAR_CONNECTORS: &[&str] = &["của", "và", "là", "ở", "cho", "với", "trong", "đã", "đang"];
    loop {
        let spans = word_spans(&s);
        let mut replaced = false;
        if spans.len() >= 5 {
            for i in 0..=(spans.len() - 5) {
                if NEAR_CONNECTORS.contains(&spans[i + 2].lower.as_str())
                    && spans[i].lower == spans[i + 3].lower
                    && spans[i + 1].lower == spans[i + 4].lower
                {
                    let keep_end = spans[i + 1].end;
                    let skip_end = spans[i + 4].end;
                    let mut next_s = String::with_capacity(s.len());
                    next_s.push_str(&s[..keep_end]);
                    next_s.push_str(&s[skip_end..]);
                    s = next_s;
                    replaced = true;
                    break;
                }
            }
        }
        if !replaced {
            break;
        }
    }

    clean_vi_translation(&s)
}

pub fn has_page_cross_bubble_repetition(
    source: &[(String, String)],
    tr_entries: &[(String, String)],
) -> bool {
    let mut seen: HashMap<String, HashSet<&str>> = HashMap::new();
    for ((_, ja), (_, vi)) in source.iter().zip(tr_entries.iter()) {
        let norm_vi = clean_vi_translation(vi).to_lowercase();
        let norm_ja = ja.trim();
        if norm_vi.chars().count() >= 6 && !norm_ja.is_empty() {
            let entry = seen.entry(norm_vi).or_default();
            entry.insert(norm_ja);
            if entry.len() >= 3 {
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
    validate_translation_with_checks(
        raw,
        source,
        previous_source,
        previous_translation,
        glossary,
        None,
        allow_fences,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn validate_translation_with_checks(
    raw: &str,
    source: &[(String, String)],
    previous_source: Option<&[(String, String)]>,
    previous_translation: Option<&[(String, String)]>,
    glossary: &[(String, String)],
    checks: Option<&PageChecks>,
    allow_fences: bool,
    strict_vi: bool,
) -> ValidationResult {
    validate_translation_full(
        raw,
        source,
        previous_source,
        previous_translation,
        None,
        glossary,
        checks,
        allow_fences,
        strict_vi,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn validate_translation_full(
    raw: &str,
    source: &[(String, String)],
    previous_source: Option<&[(String, String)]>,
    previous_translation: Option<&[(String, String)]>,
    previous_vi_pages: Option<&[Vec<String>]>,
    glossary: &[(String, String)],
    checks: Option<&PageChecks>,
    allow_fences: bool,
    strict_vi: bool,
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
    let mut romaji_sfx_free = true;
    let mut translationese_free = true;
    let mut conciseness_ok = true;
    let mut pronoun_consistent = true;
    let mut glossary_hits = 0usize;
    let mut glossary_total = 0usize;
    let mut cue_hits = 0usize;
    let mut cue_total = 0usize;

    if let Some(ref tr_entries) = parsed {
        for ((key, ja_text), (_, value)) in source.iter().zip(tr_entries.iter()) {
            if has_kana(value) {
                kana_free = false;
                errors.push(format!("kana_leakage: {key}"));
            }
            if has_cjk_han(value) {
                cjk_free = false;
                errors.push(format!("cjk_han_leakage: {key}"));
            }
            if has_repetition_loop_for_source(value, ja_text) {
                repetition_free = false;
                errors.push(format!("repetition_loop: {key}"));
            }
            if is_short_kana_sfx(ja_text)
                && let Some(token) = detect_romaji_sfx(value)
            {
                romaji_sfx_free = false;
                let msg = format!("romaji_sfx: {key} ({token})");
                if strict_vi {
                    errors.push(msg);
                } else {
                    warnings.push(msg);
                }
            }
            if let Some(calque) = detect_translationese(value, glossary) {
                translationese_free = false;
                let msg = format!("translationese: {key} ({calque})");
                if strict_vi {
                    errors.push(msg);
                } else {
                    warnings.push(msg);
                }
            }
            if is_bloated_balloon(ja_text, value) {
                conciseness_ok = false;
                let msg = format!("bloated_balloon: {key}");
                if strict_vi {
                    errors.push(msg);
                } else {
                    warnings.push(msg);
                }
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

        if has_page_cross_bubble_repetition(source, tr_entries) {
            repetition_free = false;
            errors.push("cross_bubble_repetition".to_owned());
        }

        if let Some(prev_pages) = previous_vi_pages
            && !prev_pages.is_empty()
        {
            let prev_refs: Vec<&[String]> = prev_pages.iter().map(Vec::as_slice).collect();
            let curr_ja: Vec<String> = source.iter().map(|(_, j)| j.clone()).collect();
            let curr_vi: Vec<String> = tr_entries.iter().map(|(_, v)| v.clone()).collect();
            if let Some(drift_msg) = check_pronoun_drift(&prev_refs, &curr_vi, &curr_ja) {
                pronoun_consistent = false;
                if strict_vi {
                    errors.push(drift_msg);
                } else {
                    warnings.push(drift_msg);
                }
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

        if let Some(page_checks) = checks
            && !page_checks.is_empty()
        {
            let joined_lower = tr_entries
                .iter()
                .map(|(_, v)| v.as_str())
                .collect::<Vec<_>>()
                .join("\n")
                .to_lowercase();

            for group in &page_checks.must_contain_any {
                if group.is_empty() {
                    continue;
                }
                cue_total += 1;
                if group.iter().any(|opt| joined_lower.contains(&opt.to_lowercase())) {
                    cue_hits += 1;
                } else {
                    let msg = format!("cue_miss: expected one of {group:?}");
                    if strict_vi {
                        errors.push(msg);
                    } else {
                        warnings.push(msg);
                    }
                }
            }
            for forbidden in &page_checks.must_not_contain {
                if forbidden.is_empty() {
                    continue;
                }
                cue_total += 1;
                if !joined_lower.contains(&forbidden.to_lowercase()) {
                    cue_hits += 1;
                } else {
                    let msg = format!("forbidden_term_hit: {forbidden}");
                    if strict_vi {
                        errors.push(msg);
                    } else {
                        warnings.push(msg);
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
        romaji_sfx_free,
        translationese_free,
        conciseness_ok,
        pronoun_consistent,
        glossary_hits,
        glossary_total,
        cue_hits,
        cue_total,
    }
}
