use std::fs::OpenOptions;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Result, ensure};
use serde::Serialize;

use crate::data::{
    Scene, json_object, koharu_json_pretty, lilyzono_keys, remap_keys,
};
use crate::prompt::{
    HISTORY_CHARS_LILYZONO, Message, PromptStyle, prompt_for_with_format,
};
use crate::pronouns::{format_ja_pronoun_cues, summarize_pronoun_lock};

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum SftStyle {
    Koharu,
    Lilyzono,
    Mixed,
}

#[derive(Clone, Debug)]
pub struct SftExportOptions {
    pub style: SftStyle,
    pub cold_start_ratio: f64,
    pub glossary_dropout: f64,
    pub pronoun_lock_ratio: f64,
    pub seed: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct SftExample {
    pub id: String,
    pub scene: String,
    pub page: usize,
    pub style: String,
    pub messages: Vec<Message>,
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

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

pub fn export_sft_examples(
    scenes: &[Scene],
    style: SftStyle,
    cold_start_ratio: f64,
    glossary_dropout: f64,
    seed: u64,
) -> Result<Vec<SftExample>> {
    export_sft_examples_with_options(
        scenes,
        &SftExportOptions {
            style,
            cold_start_ratio,
            glossary_dropout,
            pronoun_lock_ratio: 0.65,
            seed,
        },
    )
}

pub fn export_sft_examples_with_options(
    scenes: &[Scene],
    opts: &SftExportOptions,
) -> Result<Vec<SftExample>> {
    ensure!(
        (0.0..=1.0).contains(&opts.cold_start_ratio),
        "cold_start_ratio must be in [0.0, 1.0]"
    );
    ensure!(
        (0.0..=1.0).contains(&opts.glossary_dropout),
        "glossary_dropout must be in [0.0, 1.0]"
    );
    ensure!(
        (0.0..=1.0).contains(&opts.pronoun_lock_ratio),
        "pronoun_lock_ratio must be in [0.0, 1.0]"
    );

    let active_styles: &[PromptStyle] = match opts.style {
        SftStyle::Koharu => &[PromptStyle::Koharu],
        SftStyle::Lilyzono => &[PromptStyle::Lilyzono],
        SftStyle::Mixed => &[PromptStyle::Koharu, PromptStyle::Lilyzono],
    };

    let mut rng = SplitMix64(opts.seed);
    let mut examples = Vec::new();

    for (scene_idx, scene) in scenes.iter().enumerate() {
        for (page_idx, page) in scene.pages.iter().enumerate() {
            let prev_vi_pages: Vec<Vec<String>> = scene.pages[..page_idx]
                .iter()
                .map(|p| p.vi.iter().map(|(_, v)| v.clone()).collect())
                .collect();
            let prev_vi_refs: Vec<&[String]> = prev_vi_pages.iter().map(Vec::as_slice).collect();
            let ja_refs: Vec<&str> = page.ja.iter().map(|(_, j)| j.as_str()).collect();

            for &current_style in active_styles {
                let koharu_pretty = current_style == PromptStyle::Koharu && (scene_idx + page_idx) % 2 == 1;
                let drop_guide = (!scene.guide.is_empty() || !scene.glossary.is_empty())
                    && page_idx > 0
                    && rng.next_f64() < opts.glossary_dropout;
                let guide_slice = if drop_guide { "" } else { scene.guide.as_str() };
                let gloss_slice: &[(String, String)] = if drop_guide { &[] } else { &scene.glossary };

                let mut messages = prompt_for_with_format(
                    &page.ja,
                    &scene.pages[..page_idx],
                    current_style,
                    guide_slice,
                    gloss_slice,
                    &page.sfx_keys,
                    &page.panels,
                    None,
                    HISTORY_CHARS_LILYZONO,
                    koharu_pretty,
                );
                if opts.pronoun_lock_ratio > 0.0 && rng.next_f64() < opts.pronoun_lock_ratio {
                    if page_idx > 0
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
                let assistant_content = match current_style {
                    PromptStyle::Koharu => {
                        if koharu_pretty {
                            koharu_json_pretty(&page.vi)
                        } else {
                            json_object(&page.vi)
                        }
                    }
                    PromptStyle::Lilyzono => {
                        let b_keys = lilyzono_keys(page.vi.len());
                        json_object(&remap_keys(&page.vi, &b_keys)?)
                    }
                };
                messages.push(Message::assistant(assistant_content.clone()));
                let style_label = if koharu_pretty {
                    "koharu-pretty"
                } else {
                    current_style.as_str()
                };
                examples.push(SftExample {
                    id: format!("{}-p{}-{}", scene.id, page_idx + 1, style_label),
                    scene: scene.id.clone(),
                    page: page_idx + 1,
                    style: style_label.to_owned(),
                    messages,
                });

                if page_idx > 0 && rng.next_f64() < opts.cold_start_ratio {
                    let mut cold_msgs = prompt_for_with_format(
                        &page.ja,
                        &[],
                        current_style,
                        &scene.guide,
                        &scene.glossary,
                        &page.sfx_keys,
                        &page.panels,
                        Some(0),
                        HISTORY_CHARS_LILYZONO,
                        koharu_pretty,
                    );
                    if opts.pronoun_lock_ratio > 0.0
                        && rng.next_f64() < opts.pronoun_lock_ratio
                        && let Some(ja_cues) = format_ja_pronoun_cues(&ja_refs)
                    {
                        cold_msgs[0].content.push_str("\n\n");
                        cold_msgs[0].content.push_str(&ja_cues);
                    }
                    cold_msgs.push(Message::assistant(assistant_content));
                    examples.push(SftExample {
                        id: format!("{}-p{}-{}-cold", scene.id, page_idx + 1, style_label),
                        scene: scene.id.clone(),
                        page: page_idx + 1,
                        style: format!("{style_label}-cold"),
                        messages: cold_msgs,
                    });
                }
            }
        }
    }

    rng.shuffle(&mut examples);
    Ok(examples)
}

pub fn write_sft_jsonl(examples: &[SftExample], path: &Path) -> Result<()> {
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
    for ex in examples {
        serde_json::to_writer(&mut writer, ex)?;
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    Ok(())
}
