use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, ensure};
use serde::Serialize;

use crate::data::{Page, Scene, koharu_keys, lilyzono_keys, map_entries_to_map, remap_keys};
use crate::prompt::{HISTORY_CHARS_LILYZONO, Message, PromptStyle, prompt_for};
use crate::validate::validate_translation_with_checks;

#[derive(Clone, Debug, Serialize)]
pub struct PageEvalResult {
    pub scene: String,
    pub page: usize,
    pub style: String,
    pub reference: serde_json::Value,
    pub prediction: Option<serde_json::Value>,
    pub strict_ok: bool,
    pub romaji_sfx_free: bool,
    pub translationese_free: bool,
    pub concise: bool,
    pub cue_hits: usize,
    pub cue_total: usize,
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
    pub raw_if_invalid: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct EvalReport {
    pub style: String,
    pub valid_pages: usize,
    pub strict_pass_pages: usize,
    pub pages: usize,
    pub balloons: usize,
    pub covered_balloons: usize,
    pub exact_reference_matches: usize,
    pub kana_free_pages: usize,
    pub cjk_free_pages: usize,
    pub echo_free_pages: usize,
    pub repetition_free_pages: usize,
    pub romaji_sfx_free_pages: usize,
    pub translationese_free_pages: usize,
    pub concise_pages: usize,
    pub glossary_hits: usize,
    pub glossary_total: usize,
    pub cue_hits: usize,
    pub cue_total: usize,
    pub results: Vec<PageEvalResult>,
}

fn pairs_to_json_value(pairs: &[(String, String)]) -> serde_json::Value {
    let mut map = serde_json::Map::new();
    for (k, v) in pairs {
        map.insert(k.clone(), serde_json::Value::String(v.clone()));
    }
    serde_json::Value::Object(map)
}

fn evaluate_single_scene<F>(
    scene: &Scene,
    style: PromptStyle,
    mut generate: F,
) -> Result<(Vec<PageEvalResult>, SceneStats)>
where
    F: FnMut(&[Message]) -> Result<String>,
{
    let mut results = Vec::with_capacity(scene.pages.len());
    let mut stats = SceneStats::default();
    let mut history: Vec<Page> = Vec::new();
    let mut prev_source: Option<Vec<(String, String)>> = None;
    let mut prev_translation: Option<Vec<(String, String)>> = None;

    for (idx, page) in scene.pages.iter().enumerate() {
        let page_num = idx + 1;
        let (source, reference) = match style {
            PromptStyle::Lilyzono => {
                let keys = lilyzono_keys(page.ja.len());
                (remap_keys(&page.ja, &keys)?, remap_keys(&page.vi, &keys)?)
            }
            PromptStyle::Koharu => (page.ja.clone(), page.vi.clone()),
        };
        stats.balloons += reference.len();

        let messages = prompt_for(
            &page.ja,
            &history,
            style,
            &scene.guide,
            &scene.glossary,
            &page.sfx_keys,
            &page.panels,
            None,
            HISTORY_CHARS_LILYZONO,
        );
        let raw = generate(&messages)?;
        let check = validate_translation_with_checks(
            &raw,
            &source,
            prev_source.as_deref(),
            prev_translation.as_deref(),
            &scene.glossary,
            Some(&page.checks),
            true,
            false,
        );

        if check.kana_free {
            stats.kana_free_pages += 1;
        }
        if check.cjk_free {
            stats.cjk_free_pages += 1;
        }
        if check.echo_free {
            stats.echo_free_pages += 1;
        }
        if check.repetition_free {
            stats.repetition_free_pages += 1;
        }
        if check.romaji_sfx_free {
            stats.romaji_sfx_free_pages += 1;
        }
        if check.translationese_free {
            stats.translationese_free_pages += 1;
        }
        if check.conciseness_ok {
            stats.concise_pages += 1;
        }
        if check.ok {
            stats.strict_pass_pages += 1;
        }
        stats.glossary_hits += check.glossary_hits;
        stats.glossary_total += check.glossary_total;
        stats.cue_hits += check.cue_hits;
        stats.cue_total += check.cue_total;

        let pred_json = if let Some(ref pred) = check.parsed {
            stats.valid_pages += 1;
            stats.covered_balloons += pred.len();
            let ref_map = map_entries_to_map(&reference);
            stats.exact += pred
                .iter()
                .filter(|(k, v)| ref_map.get(k.as_str()).is_some_and(|&r| v.trim() == r))
                .count();

            let k_keys = koharu_keys(page.ja.len());
            let pred_k = remap_keys(pred, &k_keys)?;
            history.push(Page::new(page.ja.clone(), pred_k));
            prev_source = Some(source.clone());
            prev_translation = Some(pred.clone());
            Some(pairs_to_json_value(pred))
        } else {
            None
        };

        results.push(PageEvalResult {
            scene: scene.id.clone(),
            page: page_num,
            style: style.as_str().to_owned(),
            reference: pairs_to_json_value(&reference),
            prediction: pred_json.clone(),
            strict_ok: check.ok,
            romaji_sfx_free: check.romaji_sfx_free,
            translationese_free: check.translationese_free,
            concise: check.conciseness_ok,
            cue_hits: check.cue_hits,
            cue_total: check.cue_total,
            errors: check.errors,
            warnings: check.warnings,
            raw_if_invalid: if pred_json.is_none() { Some(raw) } else { None },
        });
    }

    Ok((results, stats))
}

#[derive(Default)]
struct SceneStats {
    valid_pages: usize,
    strict_pass_pages: usize,
    balloons: usize,
    covered_balloons: usize,
    exact: usize,
    kana_free_pages: usize,
    cjk_free_pages: usize,
    echo_free_pages: usize,
    repetition_free_pages: usize,
    romaji_sfx_free_pages: usize,
    translationese_free_pages: usize,
    concise_pages: usize,
    glossary_hits: usize,
    glossary_total: usize,
    cue_hits: usize,
    cue_total: usize,
}

impl SceneStats {
    fn accumulate(&mut self, other: &SceneStats) {
        self.valid_pages += other.valid_pages;
        self.strict_pass_pages += other.strict_pass_pages;
        self.balloons += other.balloons;
        self.covered_balloons += other.covered_balloons;
        self.exact += other.exact;
        self.kana_free_pages += other.kana_free_pages;
        self.cjk_free_pages += other.cjk_free_pages;
        self.echo_free_pages += other.echo_free_pages;
        self.repetition_free_pages += other.repetition_free_pages;
        self.romaji_sfx_free_pages += other.romaji_sfx_free_pages;
        self.translationese_free_pages += other.translationese_free_pages;
        self.concise_pages += other.concise_pages;
        self.glossary_hits += other.glossary_hits;
        self.glossary_total += other.glossary_total;
        self.cue_hits += other.cue_hits;
        self.cue_total += other.cue_total;
    }
}

pub fn evaluate_scenes<F>(scenes: &[Scene], style: PromptStyle, mut generate: F) -> Result<EvalReport>
where
    F: FnMut(&[Message]) -> Result<String>,
{
    let mut results = Vec::new();
    let mut total = SceneStats::default();

    for scene in scenes {
        let (page_results, stats) = evaluate_single_scene(scene, style, &mut generate)?;
        for r in &page_results {
            let status = if r.strict_ok && r.romaji_sfx_free && r.translationese_free {
                "valid"
            } else if r.prediction.is_some() {
                "json-ok/issues"
            } else {
                "invalid"
            };
            println!("[{}] {}/{}: {}", style.as_str(), r.scene, r.page, status);
        }
        total.accumulate(&stats);
        results.extend(page_results);
    }

    Ok(EvalReport {
        style: style.as_str().to_owned(),
        valid_pages: total.valid_pages,
        strict_pass_pages: total.strict_pass_pages,
        pages: results.len(),
        balloons: total.balloons,
        covered_balloons: total.covered_balloons,
        exact_reference_matches: total.exact,
        kana_free_pages: total.kana_free_pages,
        cjk_free_pages: total.cjk_free_pages,
        echo_free_pages: total.echo_free_pages,
        repetition_free_pages: total.repetition_free_pages,
        romaji_sfx_free_pages: total.romaji_sfx_free_pages,
        translationese_free_pages: total.translationese_free_pages,
        concise_pages: total.concise_pages,
        glossary_hits: total.glossary_hits,
        glossary_total: total.glossary_total,
        cue_hits: total.cue_hits,
        cue_total: total.cue_total,
        results,
    })
}

pub fn evaluate_scenes_concurrent<F>(
    scenes: &[Scene],
    style: PromptStyle,
    concurrency: usize,
    generate: &F,
) -> Result<EvalReport>
where
    F: Fn(&[Message]) -> Result<String> + Sync,
{
    if concurrency <= 1 || scenes.len() <= 1 {
        return evaluate_scenes(scenes, style, |msgs| generate(msgs));
    }

    let workers = concurrency.min(scenes.len());
    let next_idx = AtomicUsize::new(0);
    let mut slots: Vec<Option<Result<(Vec<PageEvalResult>, SceneStats)>>> =
        (0..scenes.len()).map(|_| None).collect();
    let slots_mutex = std::sync::Mutex::new(&mut slots);

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                if idx >= scenes.len() {
                    break;
                }
                let res = evaluate_single_scene(&scenes[idx], style, |msgs| generate(msgs));
                let mut guard = slots_mutex.lock().unwrap();
                guard[idx] = Some(res);
            });
        }
    });

    let mut results = Vec::new();
    let mut total = SceneStats::default();
    for slot in slots {
        let (page_results, stats) = slot.expect("every scene slot populated")?;
        for r in &page_results {
            let status = if r.strict_ok && r.romaji_sfx_free && r.translationese_free {
                "valid"
            } else if r.prediction.is_some() {
                "json-ok/issues"
            } else {
                "invalid"
            };
            println!("[{}] {}/{}: {}", style.as_str(), r.scene, r.page, status);
        }
        total.accumulate(&stats);
        results.extend(page_results);
    }

    Ok(EvalReport {
        style: style.as_str().to_owned(),
        valid_pages: total.valid_pages,
        strict_pass_pages: total.strict_pass_pages,
        pages: results.len(),
        balloons: total.balloons,
        covered_balloons: total.covered_balloons,
        exact_reference_matches: total.exact,
        kana_free_pages: total.kana_free_pages,
        cjk_free_pages: total.cjk_free_pages,
        echo_free_pages: total.echo_free_pages,
        repetition_free_pages: total.repetition_free_pages,
        romaji_sfx_free_pages: total.romaji_sfx_free_pages,
        translationese_free_pages: total.translationese_free_pages,
        concise_pages: total.concise_pages,
        glossary_hits: total.glossary_hits,
        glossary_total: total.glossary_total,
        cue_hits: total.cue_hits,
        cue_total: total.cue_total,
        results,
    })
}

pub fn call_openai_chat(
    base_url: &str,
    api_key: Option<&str>,
    model: &str,
    messages: &[Message],
    temperature: f64,
    max_tokens: u32,
    timeout_secs: u64,
) -> Result<String> {
    let url = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    let body = serde_json::to_vec(&serde_json::json!({
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }))?;

    let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
    let mut cmd = Command::new(curl_bin);
    cmd.args([
        "-sS",
        "--max-time",
        &timeout_secs.to_string(),
        "-X",
        "POST",
        "-H",
        "Content-Type: application/json",
    ]);
    if let Some(key) = api_key.filter(|k| !k.is_empty()) {
        cmd.arg("-H").arg(format!("Authorization: Bearer {key}"));
    }
    cmd.args(["--data-binary", "@-", "-w", "\n%{http_code}", &url])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .with_context(|| format!("Failed to spawn {curl_bin} for {url}"))?;
    {
        let mut stdin = child.stdin.take().context("Missing stdin pipe")?;
        stdin.write_all(&body)?;
    }
    let output = child.wait_with_output()?;
    ensure!(
        output.status.success(),
        "{curl_bin} failed for {url}: {}",
        String::from_utf8_lossy(&output.stderr).trim()
    );

    let stdout_text = String::from_utf8(output.stdout).context("Non-UTF8 response from endpoint")?;
    let (resp_body, status_str) = stdout_text
        .rsplit_once('\n')
        .context("Missing HTTP status line from curl")?;
    let status_code: u16 = status_str
        .trim()
        .parse()
        .with_context(|| format!("Invalid HTTP status code: {status_str}"))?;
    ensure!(
        (200..300).contains(&status_code),
        "Endpoint {url} returned HTTP {status_code}: {resp_body}"
    );

    let payload: serde_json::Value = serde_json::from_str(resp_body)
        .with_context(|| format!("Invalid JSON response from {url}"))?;
    let content = payload["choices"][0]["message"]["content"]
        .as_str()
        .context("Response missing choices[0].message.content")?;
    Ok(content.to_owned())
}

pub fn format_markdown_summary(model: &str, reports: &[&EvalReport]) -> String {
    let mut lines = vec![
        "# Evaluation Summary".to_owned(),
        String::new(),
        format!("- Model: `{model}`"),
        String::new(),
        "| Style | Valid JSON | Strict Pass | Balloons | Kana-Free | CJK-Free | Echo-Free | Romaji-Free | No-MT-Calque | Glossary | VI-Cues |".to_owned(),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |".to_owned(),
    ];
    for item in reports {
        let glossary = if item.glossary_total > 0 {
            format!("{}/{}", item.glossary_hits, item.glossary_total)
        } else {
            "n/a".to_owned()
        };
        let cues = if item.cue_total > 0 {
            format!("{}/{}", item.cue_hits, item.cue_total)
        } else {
            "n/a".to_owned()
        };
        lines.push(format!(
            "| {} | {}/{} | {}/{} | {}/{} | {}/{} | {}/{} | {}/{} | {}/{} | {}/{} | {} | {} |",
            item.style,
            item.valid_pages,
            item.pages,
            item.strict_pass_pages,
            item.pages,
            item.covered_balloons,
            item.balloons,
            item.kana_free_pages,
            item.pages,
            item.cjk_free_pages,
            item.pages,
            item.echo_free_pages,
            item.pages,
            item.romaji_sfx_free_pages,
            item.pages,
            item.translationese_free_pages,
            item.pages,
            glossary,
            cues,
        ));
    }
    lines.push(String::new());
    lines.join("\n")
}

pub fn write_json_new(path: &Path, value: &serde_json::Value) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("Failed to create {}", path.display()))?;
    serde_json::to_writer_pretty(&mut file, value)?;
    file.write_all(b"\n")?;
    Ok(())
}
