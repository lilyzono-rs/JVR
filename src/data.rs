use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde::de::{self, Deserializer, MapAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Serialize};

pub const BASE_MODEL: &str = "tencent/Hy-MT3-7B";
pub const BASE_REVISION: &str = "769b1a2c00af445807aa1b623a43f21549b9feae";
pub const BASE_MODEL_1_8B: &str = "tencent/Hy-MT3-1.8B";
pub const BASE_MODEL_4B: &str = "Qwen/Qwen3-4B-Instruct-2507";

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PageChecks {
    #[serde(default)]
    pub must_contain_any: Vec<Vec<String>>,
    #[serde(default)]
    pub must_not_contain: Vec<String>,
}

impl PageChecks {
    pub fn is_empty(&self) -> bool {
        self.must_contain_any.is_empty() && self.must_not_contain.is_empty()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Page {
    pub ja: Vec<(String, String)>,
    pub vi: Vec<(String, String)>,
    pub sfx_keys: Vec<String>,
    pub panels: Vec<Vec<String>>,
    pub checks: PageChecks,
}

impl Page {
    pub fn new(ja: Vec<(String, String)>, vi: Vec<(String, String)>) -> Self {
        Self {
            ja,
            vi,
            sfx_keys: Vec::new(),
            panels: Vec::new(),
            checks: PageChecks::default(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scene {
    pub id: String,
    pub pages: Vec<Page>,
    pub guide: String,
    pub glossary: Vec<(String, String)>,
}

impl Scene {
    pub fn new(id: impl Into<String>, pages: Vec<Page>) -> Self {
        Self {
            id: id.into(),
            pages,
            guide: String::new(),
            glossary: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SfxEntry {
    pub ja: String,
    pub vi: String,
    pub category: String,
    pub nuance: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct SfxLexicon {
    pub version: u32,
    pub description: String,
    pub romaji_blacklist: Vec<String>,
    pub entries: Vec<SfxEntry>,
}

pub fn load_sfx_lexicon(path: &Path) -> Result<SfxLexicon> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read SFX lexicon {}", path.display()))?;
    let lex: SfxLexicon = serde_json::from_str(&text)
        .with_context(|| format!("Invalid SFX lexicon JSON in {}", path.display()))?;
    ensure!(!lex.entries.is_empty(), "SFX lexicon entries cannot be empty");
    Ok(lex)
}

pub fn koharu_keys(count: usize) -> Vec<String> {
    let width = count.to_string().len();
    (1..=count)
        .map(|n| format!("{n:0width$}"))
        .collect()
}

pub fn lilyzono_keys(count: usize) -> Vec<String> {
    (1..=count).map(|n| format!("B{n:03}")).collect()
}

pub fn remap_keys(entries: &[(String, String)], target_keys: &[String]) -> Result<Vec<(String, String)>> {
    ensure!(
        entries.len() == target_keys.len(),
        "Expected {} values, got {}",
        target_keys.len(),
        entries.len()
    );
    Ok(target_keys
        .iter()
        .zip(entries.iter())
        .map(|(key, (_, val))| (key.clone(), val.clone()))
        .collect())
}

struct OrderedPairs<'a>(&'a [(String, String)]);

impl Serialize for OrderedPairs<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (k, v) in self.0 {
            map.serialize_entry(k, v)?;
        }
        map.end()
    }
}

pub fn json_object(entries: &[(String, String)]) -> String {
    serde_json::to_string(&OrderedPairs(entries)).expect("in-memory serialization cannot fail")
}

pub fn koharu_json_pretty(entries: &[(String, String)]) -> String {
    serde_json::to_string_pretty(&OrderedPairs(entries)).expect("in-memory serialization cannot fail")
}

struct UniqueObjectVisitor;

impl<'de> Visitor<'de> for UniqueObjectVisitor {
    type Value = Vec<(String, String)>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON object with unique keys and non-empty string values")
    }

    fn visit_map<M: MapAccess<'de>>(self, mut access: M) -> std::result::Result<Self::Value, M::Error> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        while let Some((key, value)) = access.next_entry::<String, serde_json::Value>()? {
            if !seen.insert(key.clone()) {
                return Err(de::Error::custom(format!("Duplicate JSON key: {key}")));
            }
            match value {
                serde_json::Value::String(text) => {
                    if text.trim().is_empty() {
                        return Err(de::Error::custom(format!("Blank string value for key: {key}")));
                    }
                    out.push((key, text));
                }
                _ => {
                    return Err(de::Error::custom(format!("Value for key {key} is not a string")));
                }
            }
        }
        Ok(out)
    }
}

pub fn parse_unique_json_object(raw: &str) -> Result<Vec<(String, String)>> {
    let mut de = serde_json::Deserializer::from_str(raw);
    let pairs = de
        .deserialize_map(UniqueObjectVisitor)
        .context("Invalid JSON object")?;
    de.end().context("Trailing characters after JSON object")?;
    Ok(pairs)
}

#[derive(Clone, Debug)]
struct RawValue(serde_json::Value);

impl<'de> serde::Deserialize<'de> for RawValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct UniqueValueVisitor;
        impl<'de> Visitor<'de> for UniqueValueVisitor {
            type Value = RawValue;
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("any valid JSON value with unique object keys")
            }
            fn visit_bool<E: de::Error>(self, v: bool) -> std::result::Result<Self::Value, E> {
                Ok(RawValue(serde_json::Value::Bool(v)))
            }
            fn visit_i64<E: de::Error>(self, v: i64) -> std::result::Result<Self::Value, E> {
                Ok(RawValue(serde_json::Value::Number(v.into())))
            }
            fn visit_u64<E: de::Error>(self, v: u64) -> std::result::Result<Self::Value, E> {
                Ok(RawValue(serde_json::Value::Number(v.into())))
            }
            fn visit_f64<E: de::Error>(self, v: f64) -> std::result::Result<Self::Value, E> {
                let num = serde_json::Number::from_f64(v)
                    .ok_or_else(|| de::Error::custom("Invalid float"))?;
                Ok(RawValue(serde_json::Value::Number(num)))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Self::Value, E> {
                Ok(RawValue(serde_json::Value::String(v.to_owned())))
            }
            fn visit_unit<E: de::Error>(self) -> std::result::Result<Self::Value, E> {
                Ok(RawValue(serde_json::Value::Null))
            }
            fn visit_seq<A: de::SeqAccess<'de>>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error> {
                let mut items = Vec::new();
                while let Some(elem) = seq.next_element::<RawValue>()? {
                    items.push(elem.0);
                }
                Ok(RawValue(serde_json::Value::Array(items)))
            }
            fn visit_map<M: MapAccess<'de>>(self, mut access: M) -> std::result::Result<Self::Value, M::Error> {
                let mut map = serde_json::Map::new();
                while let Some((k, v)) = access.next_entry::<String, RawValue>()? {
                    if map.insert(k.clone(), v.0).is_some() {
                        return Err(de::Error::custom(format!("Duplicate JSON key: {k}")));
                    }
                }
                Ok(RawValue(serde_json::Value::Object(map)))
            }
        }
        deserializer.deserialize_any(UniqueValueVisitor)
    }
}

pub fn parse_json_unique_keys(raw: &str) -> Result<serde_json::Value> {
    let trimmed = raw.trim_start_matches('\u{feff}');
    let val: RawValue = serde_json::from_str(trimmed).context("Invalid JSON")?;
    Ok(val.0)
}

pub fn aligned_page(
    ja: &[String],
    vi: &[String],
    sfx: Option<&[usize]>,
    panels: Option<&[Vec<usize>]>,
) -> Result<Page> {
    ensure!(
        !ja.is_empty() && ja.len() == vi.len(),
        "Expected equal, nonempty Japanese and Vietnamese line arrays"
    );
    ensure!(
        ja.iter().chain(vi.iter()).all(|line| !line.trim().is_empty()),
        "Every line must contain text"
    );
    let keys = koharu_keys(ja.len());

    let mut sfx_keys = Vec::new();
    if let Some(indices) = sfx {
        for &idx in indices {
            ensure!(idx < ja.len(), "SFX index {idx} out of range");
            sfx_keys.push(keys[idx].clone());
        }
    }

    let mut panel_groups = Vec::new();
    if let Some(groups) = panels {
        for group in groups {
            ensure!(!group.is_empty(), "Panel group must not be empty");
            let mut mapped = Vec::with_capacity(group.len());
            for &idx in group {
                ensure!(idx < ja.len(), "Panel index {idx} out of range");
                mapped.push(keys[idx].clone());
            }
            panel_groups.push(mapped);
        }
    }

    Ok(Page {
        ja: keys.iter().cloned().zip(ja.iter().cloned()).collect(),
        vi: keys.into_iter().zip(vi.iter().cloned()).collect(),
        sfx_keys,
        panels: panel_groups,
        checks: PageChecks::default(),
    })
}

fn parse_string_array(value: Option<&serde_json::Value>, field: &str) -> Result<Vec<String>> {
    let arr = value
        .and_then(|v| v.as_array())
        .with_context(|| format!("Expected array for `{field}`"))?;
    arr.iter()
        .map(|item| {
            item.as_str()
                .map(ToOwned::to_owned)
                .with_context(|| format!("Expected string element in `{field}`"))
        })
        .collect()
}

fn parse_usize_array(value: &serde_json::Value, field: &str) -> Result<Vec<usize>> {
    let arr = value
        .as_array()
        .with_context(|| format!("Expected array for `{field}`"))?;
    arr.iter()
        .map(|item| {
            let n = item
                .as_u64()
                .with_context(|| format!("Expected non-negative integer in `{field}`"))?;
            usize::try_from(n).context("Index overflow")
        })
        .collect()
}

pub fn read_scenes(path: &Path) -> Result<Vec<Scene>> {
    let file = File::open(path).with_context(|| format!("Failed to open {}", path.display()))?;
    let reader = BufReader::new(file);
    let mut scenes = Vec::new();

    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res.with_context(|| format!("{}:{}: read error", path.display(), line_idx + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let record = parse_json_unique_keys(trimmed)
            .with_context(|| format!("{}:{}: invalid JSON", path.display(), line_idx + 1))?;
        let obj = record
            .as_object()
            .with_context(|| format!("{}:{}: expected JSON object", path.display(), line_idx + 1))?;

        let scene_id = obj
            .get("id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .with_context(|| format!("{}:{}: expected non-empty scene `id`", path.display(), line_idx + 1))?
            .to_owned();

        let guide = match obj.get("guide") {
            None => String::new(),
            Some(v) => v
                .as_str()
                .with_context(|| format!("{}:{}: `guide` must be a string", path.display(), line_idx + 1))?
                .to_owned(),
        };

        let mut glossary = Vec::new();
        if let Some(gloss_val) = obj.get("glossary") {
            let gloss_obj = gloss_val
                .as_object()
                .with_context(|| format!("{}:{}: `glossary` must be an object", path.display(), line_idx + 1))?;
            for (k, v) in gloss_obj {
                let target = v.as_str().with_context(|| "glossary values must be strings")?;
                ensure!(!k.trim().is_empty() && !target.trim().is_empty(), "glossary entries must be non-empty");
                glossary.push((k.clone(), target.to_owned()));
            }
        }

        let pages_val = obj
            .get("pages")
            .and_then(|v| v.as_array())
            .with_context(|| format!("{}:{}: expected `pages` array", path.display(), line_idx + 1))?;
        ensure!(!pages_val.is_empty(), "{}:{}: expected at least one page", path.display(), line_idx + 1);

        let mut pages = Vec::with_capacity(pages_val.len());
        for page_val in pages_val {
            let page_obj = page_val
                .as_object()
                .with_context(|| format!("{}:{}: page must be an object", path.display(), line_idx + 1))?;
            let ja = parse_string_array(page_obj.get("ja"), "ja")?;
            let vi = parse_string_array(page_obj.get("vi"), "vi")?;
            let sfx = match page_obj.get("sfx") {
                None => None,
                Some(v) => Some(parse_usize_array(v, "sfx")?),
            };
            let panels = match page_obj.get("panels") {
                None => None,
                Some(v) => {
                    let outer = v.as_array().context("`panels` must be an array")?;
                    let mut groups = Vec::with_capacity(outer.len());
                    for item in outer {
                        groups.push(parse_usize_array(item, "panels[]")?);
                    }
                    Some(groups)
                }
            };
            let mut page = aligned_page(&ja, &vi, sfx.as_deref(), panels.as_deref())?;
            if let Some(checks_val) = page_obj.get("checks") {
                page.checks = serde_json::from_value(checks_val.clone())
                    .with_context(|| format!("{}:{}: invalid `checks`", path.display(), line_idx + 1))?;
            }
            pages.push(page);
        }

        scenes.push(Scene {
            id: scene_id,
            pages,
            guide,
            glossary,
        });
    }

    ensure!(!scenes.is_empty(), "No scenes in {}", path.display());
    Ok(scenes)
}

pub fn check_corpus(train: &[Scene], heldout: &[Scene]) -> Result<()> {
    let mut ids = HashSet::new();
    for scene in train.iter().chain(heldout.iter()) {
        if !ids.insert(scene.id.as_str()) {
            bail!("Scene IDs must be unique across training and evaluation: {}", scene.id);
        }
    }

    let train_pages: HashSet<Vec<&str>> = train
        .iter()
        .flat_map(|scene| scene.pages.iter())
        .map(|page| page.ja.iter().map(|(_, v)| v.as_str()).collect())
        .collect();

    for scene in heldout {
        for page in &scene.pages {
            let sig: Vec<&str> = page.ja.iter().map(|(_, v)| v.as_str()).collect();
            if train_pages.contains(&sig) {
                bail!("A source page occurs in both training and evaluation (scene {})", scene.id);
            }
        }
    }
    Ok(())
}

pub fn read_corpus(train_paths: &[&Path], eval_paths: &[&Path]) -> Result<(Vec<Scene>, Vec<Scene>)> {
    let mut train = Vec::new();
    for path in train_paths {
        train.extend(read_scenes(path)?);
    }
    let mut heldout = Vec::new();
    for path in eval_paths {
        heldout.extend(read_scenes(path)?);
    }
    check_corpus(&train, &heldout)?;
    Ok((train, heldout))
}

pub fn existing_source_pages(paths: &[&Path]) -> Result<HashSet<Vec<String>>> {
    let mut seen = HashSet::new();
    for path in paths {
        if !path.exists() {
            continue;
        }
        for scene in read_scenes(path)? {
            for page in scene.pages {
                seen.insert(page.ja.into_iter().map(|(_, v)| v).collect());
            }
        }
    }
    Ok(seen)
}

pub fn map_entries_to_map(entries: &[(String, String)]) -> HashMap<&str, &str> {
    entries.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect()
}
