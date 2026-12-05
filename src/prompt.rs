use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::data::{Page, json_object, koharu_json_pretty, lilyzono_keys, remap_keys};

pub const SYSTEM_KOHARU: &str = "Translate the manga text in each message into Vietnamese. Each message is a page's texts as a JSON object, numbered in reading order: translate only the values, and never alter the structure or the keys. Output only the translated JSON, without any explanation. Use earlier pages for names, terms, tone, and forms of address. Keep the dialogue concise, preserve uncertainty, and never repeat words, syllables, or phrases in a loop.";
pub const HISTORY_PAGES_KOHARU: usize = 2;
pub const HISTORY_PAGES_LILYZONO: usize = 4;
pub const HISTORY_CHARS_LILYZONO: usize = 4500;

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum PromptStyle {
    Koharu,
    Lilyzono,
}

impl PromptStyle {
    pub fn as_str(self) -> &'static str {
        match self {
            PromptStyle::Koharu => "koharu",
            PromptStyle::Lilyzono => "lilyzono",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
}

impl Message {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".to_owned(),
            content: content.into(),
        }
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_owned(),
            content: content.into(),
        }
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".to_owned(),
            content: content.into(),
        }
    }
}

fn map_key_refs(source_keys: &[String], target_keys: &[String], refs: &[String]) -> Vec<String> {
    let lookup: HashMap<&str, &str> = source_keys
        .iter()
        .zip(target_keys.iter())
        .map(|(s, t)| (s.as_str(), t.as_str()))
        .collect();
    refs.iter()
        .filter_map(|k| lookup.get(k.as_str()).map(|&v| v.to_owned()))
        .collect()
}

pub fn system_for(
    style: PromptStyle,
    guide: &str,
    glossary: &[(String, String)],
    sfx_keys: &[String],
    panels: &[Vec<String>],
) -> String {
    match style {
        PromptStyle::Koharu => {
            let mut parts = vec![SYSTEM_KOHARU.to_owned()];
            let mut extra = Vec::new();
            if !glossary.is_empty() {
                let items: Vec<String> = glossary
                    .iter()
                    .map(|(k, v)| format!("- {k} -> {v}"))
                    .collect();
                extra.push(format!("Glossary:\n{}", items.join("\n")));
            }
            let trimmed_guide = guide.trim();
            if !trimmed_guide.is_empty() {
                extra.push(trimmed_guide.to_owned());
            }
            if !extra.is_empty() {
                parts.push(extra.join("\n\n"));
            }
            parts.join("\n\n")
        }
        PromptStyle::Lilyzono => {
            let mut lines = vec![
                "Translate Japanese manga dialogue, narration and sound effects into natural Vietnamese.".to_owned(),
                "Preserve meaning, tone, uncertainty and the numbered JSON keys. Use the reading order and earlier pages as context.".to_owned(),
                "Keep each balloon concise. Use the provided forms of address and names exactly.".to_owned(),
                "When the relationship is unclear, use neutral wording or omit the subject naturally. Never invent a speaker, gender or relationship.".to_owned(),
                "Keep Vietnamese pronouns and honorifics consistent within each panel and across connected pages; NEVER use stiff \"bạn\" for close peers/siblings, and resolve そっち/こっち by pronoun instead of literal \"bên đó/bên này\".".to_owned(),
                "NEVER repeat the same word, syllable, or phrase in a loop; NEVER output identical translations for unrelated lines.".to_owned(),
            ];
            if panels.len() >= 2 {
                let desc: Vec<String> = panels
                    .iter()
                    .enumerate()
                    .map(|(idx, group)| format!("Panel {}: {}", idx + 1, group.join(", ")))
                    .collect();
                lines.push(format!("Panel grouping (reading order): {}", desc.join("; ")));
            }
            if !sfx_keys.is_empty() {
                lines.push(format!(
                    "Off-bubble sound effects or scene text keys: {}. Translate them as concise natural manga sound effects/captions.",
                    sfx_keys.join(", ")
                ));
            }
            lines.push("Return exactly one string per input key, with no remarks or markdown.".to_owned());
            if !glossary.is_empty() {
                let terms: Vec<String> = glossary
                    .iter()
                    .map(|(ja, vi)| format!("{ja} → {vi}"))
                    .collect();
                lines.push(format!("[Chapter recurring terms]\n{}", terms.join("\n")));
            }
            let trimmed_guide = guide.trim();
            if !trimmed_guide.is_empty() {
                lines.push(format!(
                    "[Hard Constraint] Names, terms and forms of address:\n{trimmed_guide}"
                ));
            }
            lines.join("\n")
        }
    }
}

pub fn teacher_system_for_distill(base_system: &str, sfx_hints: &[(String, String)]) -> String {
    let mut parts = vec![
        base_system.to_owned(),
        "[Vietnamese Localization Guidelines]\n\
         - Use natural spoken Vietnamese pronouns matched to relationship & age (tớ–cậu, tao–mày, em–anh/chị, con–mẹ/bố, thần–bệ hạ, ta–ngươi, tại hạ–các hạ); omit pronouns neutrally when unknown.\n\
         - Resolve omitted Japanese subjects (そっち/こっち) from earlier pages cleanly instead of literal 'bên đó'.\n\
         - Localize Japanese idioms and sentence-final particles (よ/ね/ぞ/じゃん/もん -> nhé/đấy/chứ/kìa/ấy chứ) naturally.\n\
         - NEVER transliterate Japanese SFX into romaji (e.g. never 'Ko-on', 'Doki', 'Gatan', 'Shiin'); localize into crisp Vietnamese comic SFX (BOONG, THÌNH THỊCH, CỘP, IM PHĂNG PHẮC).\n\
         - Avoid stiff machine-translation calques ('bạn có ổn không', 'bạn của tôi') and keep every balloon concise.\n\
         - NEVER repeat the same word, syllable, or phrase in a loop; NEVER duplicate the same translation across unrelated bubbles."
            .to_owned(),
    ];
    if !sfx_hints.is_empty() {
        let hints: Vec<String> = sfx_hints
            .iter()
            .map(|(ja, vi)| format!("{ja} -> {vi}"))
            .collect();
        parts.push(format!("[SFX Lexicon Hints]\n{}", hints.join("\n")));
    }
    parts.join("\n\n")
}

#[allow(clippy::too_many_arguments)]
pub fn prompt_for(
    source: &[(String, String)],
    history: &[Page],
    style: PromptStyle,
    guide: &str,
    glossary: &[(String, String)],
    sfx_keys: &[String],
    panels: &[Vec<String>],
    history_pages: Option<usize>,
    history_chars: usize,
) -> Vec<Message> {
    prompt_for_with_format(
        source,
        history,
        style,
        guide,
        glossary,
        sfx_keys,
        panels,
        history_pages,
        history_chars,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn prompt_for_with_format(
    source: &[(String, String)],
    history: &[Page],
    style: PromptStyle,
    guide: &str,
    glossary: &[(String, String)],
    sfx_keys: &[String],
    panels: &[Vec<String>],
    history_pages: Option<usize>,
    history_chars: usize,
    koharu_pretty: bool,
) -> Vec<Message> {
    match style {
        PromptStyle::Koharu => {
            let fmt = |entries: &[(String, String)]| {
                if koharu_pretty {
                    koharu_json_pretty(entries)
                } else {
                    json_object(entries)
                }
            };
            let limit = history_pages.unwrap_or(HISTORY_PAGES_KOHARU);
            let system = system_for(PromptStyle::Koharu, guide, glossary, &[], &[]);
            let mut messages = vec![Message::system(system)];
            if limit > 0 {
                let start = history.len().saturating_sub(limit);
                for prev in &history[start..] {
                    messages.push(Message::user(fmt(&prev.ja)));
                    messages.push(Message::assistant(fmt(&prev.vi)));
                }
            }
            messages.push(Message::user(fmt(source)));
            messages
        }
        PromptStyle::Lilyzono => {
            let limit = history_pages.unwrap_or(HISTORY_PAGES_LILYZONO);
            let src_keys: Vec<String> = source.iter().map(|(k, _)| k.clone()).collect();
            let b_keys = lilyzono_keys(src_keys.len());
            let mapped_sfx = map_key_refs(&src_keys, &b_keys, sfx_keys);
            let mapped_panels: Vec<Vec<String>> = panels
                .iter()
                .map(|grp| map_key_refs(&src_keys, &b_keys, grp))
                .filter(|grp| !grp.is_empty())
                .collect();

            let system = system_for(
                PromptStyle::Lilyzono,
                guide,
                glossary,
                &mapped_sfx,
                &mapped_panels,
            );

            let mut turns = Vec::new();
            let mut total_chars = 0usize;
            if limit > 0 {
                let start = history.len().saturating_sub(limit);
                for prev in history[start..].iter().rev() {
                    let prev_keys = lilyzono_keys(prev.ja.len());
                    let prev_in = json_object(&remap_keys(&prev.ja, &prev_keys).expect("equal length"));
                    let prev_out = json_object(&remap_keys(&prev.vi, &prev_keys).expect("equal length"));
                    total_chars += prev_in.chars().count() + prev_out.chars().count();
                    if total_chars > history_chars {
                        break;
                    }
                    turns.push((prev_in, prev_out));
                }
                turns.reverse();
            }

            let mut messages = vec![Message::system(system)];
            for (prev_in, prev_out) in turns {
                messages.push(Message::user(prev_in));
                messages.push(Message::assistant(prev_out));
            }
            let current = remap_keys(source, &b_keys).expect("equal length");
            messages.push(Message::user(json_object(&current)));
            messages
        }
    }
}
