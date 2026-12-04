use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, ensure};
use serde::Serialize;
use zip::ZipArchive;

use crate::corpus::{is_clean_pair, strip_html_tags};
use crate::pronouns::{PronounRegister, primary_register};
use crate::validate::{detect_romaji_sfx, detect_translationese, normalize_whitespace};

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum OpusDataset {
    Opensubtitles2024,
    Opensubtitles2018,
    Tatoeba,
    Ted2020,
}

impl OpusDataset {
    pub fn url(self) -> &'static str {
        match self {
            Self::Opensubtitles2024 => "https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2024/moses/ja-vi.txt.zip",
            Self::Opensubtitles2018 => "https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2018/moses/ja-vi.txt.zip",
            Self::Tatoeba => "https://object.pouta.csc.fi/OPUS-Tatoeba/v2023-04-12/moses/ja-vi.txt.zip",
            Self::Ted2020 => "https://object.pouta.csc.fi/OPUS-TED2020/v1/moses/ja-vi.txt.zip",
        }
    }

    pub fn filename(self) -> &'static str {
        match self {
            Self::Opensubtitles2024 => "opus-opensubtitles-2024-ja-vi.zip",
            Self::Opensubtitles2018 => "opus-opensubtitles-2018-ja-vi.zip",
            Self::Tatoeba => "opus-tatoeba-ja-vi.zip",
            Self::Ted2020 => "opus-ted2020-ja-vi.zip",
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            Self::Opensubtitles2024 => "opus-sub24",
            Self::Opensubtitles2018 => "opus-sub18",
            Self::Tatoeba => "opus-tatoeba",
            Self::Ted2020 => "opus-ted20",
        }
    }
}

#[derive(Clone, Debug)]
pub struct OpusMineOptions {
    pub prefix: String,
    pub bubbles_per_page: usize,
    pub pages_per_scene: usize,
    pub max_scenes: usize,
    pub max_per_register: usize,
    pub infer_guide: bool,
    pub existing_pages: HashSet<Vec<String>>,
}

#[derive(Clone, Debug, Serialize)]
pub struct OpusPage {
    pub ja: Vec<String>,
    pub vi: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct OpusScene {
    pub id: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub guide: String,
    pub pages: Vec<OpusPage>,
}

#[derive(Clone, Debug)]
pub struct OpusMineReport {
    pub total_lines: usize,
    pub clean_pairs: usize,
    pub scenes: Vec<OpusScene>,
    pub register_pair_counts: Vec<(&'static str, usize)>,
}

pub fn clean_subtitle_line(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.contains('♪')
        || trimmed.contains('♫')
        || (trimmed.starts_with('[') && trimmed.ends_with(']'))
        || (trimmed.starts_with('(') && trimmed.ends_with(')'))
    {
        return String::new();
    }
    let no_html = strip_html_tags(raw);
    let mut s = no_html.trim();
    if let Some(rest) = s.strip_prefix("- ") {
        s = rest.trim_start();
    }
    normalize_whitespace(s)
}

pub fn download_opus_zip(dataset: OpusDataset, cache_dir: &Path) -> Result<PathBuf> {
    std::fs::create_dir_all(cache_dir)?;
    let dest = cache_dir.join(dataset.filename());
    if dest.exists() && dest.metadata()?.len() > 0 {
        return Ok(dest);
    }

    let tmp_dest = cache_dir.join(format!("{}.part", dataset.filename()));
    let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
    let status = Command::new(curl_bin)
        .args(["-fSL", "--retry", "3", "-o"])
        .arg(&tmp_dest)
        .arg(dataset.url())
        .status()
        .with_context(|| format!("Failed to spawn {curl_bin} to download {}", dataset.url()))?;
    ensure!(status.success(), "Download failed from {} ({status})", dataset.url());
    std::fs::rename(&tmp_dest, &dest)?;
    Ok(dest)
}

fn find_moses_entries(archive: &ZipArchive<File>) -> Result<(String, String)> {
    let mut ja_name = None;
    let mut vi_name = None;
    for i in 0..archive.len() {
        let name = archive.name_for_index(i).unwrap_or("");
        if name.ends_with(".ja") {
            ja_name = Some(name.to_owned());
        } else if name.ends_with(".vi") {
            vi_name = Some(name.to_owned());
        }
    }
    Ok((
        ja_name.context("Moses zip missing *.ja entry")?,
        vi_name.context("Moses zip missing *.vi entry")?,
    ))
}

pub fn mine_opus_moses_zip(zip_path: &Path, opts: &OpusMineOptions) -> Result<OpusMineReport> {
    ensure!(
        opts.bubbles_per_page >= 1 && opts.pages_per_scene >= 1,
        "bubbles_per_page and pages_per_scene must be >= 1"
    );

    let file_meta = File::open(zip_path).with_context(|| format!("Failed to open {}", zip_path.display()))?;
    let archive_meta = ZipArchive::new(file_meta)?;
    let (ja_entry_name, vi_entry_name) = find_moses_entries(&archive_meta)?;
    drop(archive_meta);

    let mut arch_ja = ZipArchive::new(File::open(zip_path)?)?;
    let mut arch_vi = ZipArchive::new(File::open(zip_path)?)?;
    let ja_reader = BufReader::new(arch_ja.by_name(&ja_entry_name)?);
    let vi_reader = BufReader::new(arch_vi.by_name(&vi_entry_name)?);

    let mut total_lines = 0usize;
    let mut clean_pairs = 0usize;
    let mut reg_pair_counts: HashMap<PronounRegister, usize> = HashMap::new();
    let mut by_register: HashMap<PronounRegister, Vec<(String, String)>> = HashMap::new();

    for (ja_res, vi_res) in ja_reader.lines().zip(vi_reader.lines()) {
        let ja_raw = ja_res?;
        let vi_raw = vi_res?;
        total_lines += 1;

        let ja = clean_subtitle_line(&ja_raw);
        let vi = clean_subtitle_line(&vi_raw);
        if !is_clean_pair(&ja, &vi) {
            continue;
        }
        if detect_translationese(&vi, &[]).is_some() || detect_romaji_sfx(&vi).is_some() {
            continue;
        }

        let reg = primary_register(&[vi.as_str()]);
        *reg_pair_counts.entry(reg).or_insert(0) += 1;
        clean_pairs += 1;

        let max_pairs_for_reg = if opts.max_per_register > 0 {
            opts.max_per_register * opts.bubbles_per_page * opts.pages_per_scene
        } else {
            usize::MAX
        };
        let bucket = by_register.entry(reg).or_default();
        if bucket.len() < max_pairs_for_reg {
            bucket.push((ja, vi));
        }
    }

    let mut seen_pages = opts.existing_pages.clone();
    let mut scenes = Vec::new();
    let mut reg_scene_counts: HashMap<PronounRegister, usize> = HashMap::new();

    // Round-robin across registers so rare pronoun pairs (tao-may, chi-em, con-cha-me, ...) stay balanced.
    let mut reg_order: Vec<PronounRegister> = PronounRegister::ALL
        .iter()
        .copied()
        .filter(|r| by_register.contains_key(r))
        .collect();
    let mut offsets: HashMap<PronounRegister, usize> = HashMap::new();
    let chunk_size = opts.bubbles_per_page * opts.pages_per_scene;

    loop {
        if opts.max_scenes > 0 && scenes.len() >= opts.max_scenes {
            break;
        }
        let mut progressed = false;
        for &reg in &reg_order {
            if opts.max_scenes > 0 && scenes.len() >= opts.max_scenes {
                break;
            }
            if opts.max_per_register > 0
                && reg_scene_counts.get(&reg).copied().unwrap_or(0) >= opts.max_per_register
            {
                continue;
            }
            let bucket = &by_register[&reg];
            let start = offsets.get(&reg).copied().unwrap_or(0);
            if start >= bucket.len() {
                continue;
            }
            let end = (start + chunk_size).min(bucket.len());
            offsets.insert(reg, end);
            progressed = true;

            let slice = &bucket[start..end];
            let mut pages = Vec::new();
            for chunk in slice.chunks(opts.bubbles_per_page) {
                let ja_vec: Vec<String> = chunk.iter().map(|(j, _)| j.clone()).collect();
                let vi_vec: Vec<String> = chunk.iter().map(|(_, v)| v.clone()).collect();
                if seen_pages.insert(ja_vec.clone()) {
                    pages.push(OpusPage { ja: ja_vec, vi: vi_vec });
                }
            }
            if pages.is_empty() {
                continue;
            }

            let guide = if opts.infer_guide && reg.is_strong_lockable() {
                format!("Ngữ cảnh hội thoại dùng cặp xưng hô: {}.", reg.label())
            } else {
                String::new()
            };

            *reg_scene_counts.entry(reg).or_insert(0) += 1;
            scenes.push(OpusScene {
                id: format!("{}-{}-{:05}", opts.prefix, reg.slug(), scenes.len() + 1),
                guide,
                pages,
            });
        }
        reg_order.retain(|r| offsets.get(r).copied().unwrap_or(0) < by_register[r].len());
        if !progressed || reg_order.is_empty() {
            break;
        }
    }

    let register_pair_counts = PronounRegister::ALL
        .iter()
        .filter_map(|&reg| reg_pair_counts.get(&reg).map(|&cnt| (reg.slug(), cnt)))
        .collect();

    Ok(OpusMineReport {
        total_lines,
        clean_pairs,
        scenes,
        register_pair_counts,
    })
}
