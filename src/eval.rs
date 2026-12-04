use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use anyhow::{Context, Result, ensure};
use serde::Serialize;

use crate::data::{Page, Scene, koharu_keys, lilyzono_keys, map_entries_to_map, remap_keys};
use crate::prompt::{HISTORY_CHARS_LILYZONO, Message, PromptStyle, prompt_for};
use crate::validate::validate_translation;

#[derive(Clone, Debug, Serialize)]
pub struct PageEvalResult {
    pub scene: String,
    pub page: usize,
    pub style: String,
    pub reference: serde_json::Value,
    pub prediction: Option<serde_json::Value>,
    pub strict_ok: bool,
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
    pub glossary_hits: usize,
    pub glossary_total: usize,
    pub results: Vec<PageEvalResult>,
}

fn pairs_to_json_value(pairs: &[(String, String)]) -> serde_json::Value {
    let mut map = serde_json::Map::new();
    for (k, v) in pairs {
        map.insert(k.clone(), serde_json::Value::String(v.clone()));
    }
    serde_json::Value::Object(map)
}

pub fn evaluate_scenes<F>(scenes: &[Scene], style: PromptStyle, mut generate: F) -> Result<EvalReport>
where
    F: FnMut(&[Message]) -> Result<String>,
{
    let mut results = Vec::new();
    let mut valid_pages = 0usize;
    let mut strict_pass_pages = 0usize;
    let mut balloons = 0usize;
    let mut covered_balloons = 0usize;
    let mut exact = 0usize;
    let mut kana_free_pages = 0usize;
    let mut cjk_free_pages = 0usize;
    let mut echo_free_pages = 0usize;
    let mut repetition_free_pages = 0usize;
    let mut glossary_hits = 0usize;
    let mut glossary_total = 0usize;

    for scene in scenes {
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
            balloons += reference.len();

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
            let check = validate_translation(
                &raw,
                &source,
                prev_source.as_deref(),
                prev_translation.as_deref(),
                &scene.glossary,
                true,
            );

            if check.kana_free {
                kana_free_pages += 1;
            }
            if check.cjk_free {
                cjk_free_pages += 1;
            }
            if check.echo_free {
                echo_free_pages += 1;
            }
            if check.repetition_free {
                repetition_free_pages += 1;
            }
            if check.ok {
                strict_pass_pages += 1;
            }
            glossary_hits += check.glossary_hits;
            glossary_total += check.glossary_total;

            let pred_json = if let Some(ref pred) = check.parsed {
                valid_pages += 1;
                covered_balloons += pred.len();
                let ref_map = map_entries_to_map(&reference);
                exact += pred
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

            let status = if check.ok {
                "valid"
            } else if pred_json.is_some() {
                "json-ok/issues"
            } else {
                "invalid"
            };
            println!("[{}] {}/{}: {}", style.as_str(), scene.id, page_num, status);

            results.push(PageEvalResult {
                scene: scene.id.clone(),
                page: page_num,
                style: style.as_str().to_owned(),
                reference: pairs_to_json_value(&reference),
                prediction: pred_json.clone(),
                strict_ok: check.ok,
                errors: check.errors,
                warnings: check.warnings,
                raw_if_invalid: if pred_json.is_none() { Some(raw) } else { None },
            });
        }
    }

    Ok(EvalReport {
        style: style.as_str().to_owned(),
        valid_pages,
        strict_pass_pages,
        pages: results.len(),
        balloons,
        covered_balloons,
        exact_reference_matches: exact,
        kana_free_pages,
        cjk_free_pages,
        echo_free_pages,
        repetition_free_pages,
        glossary_hits,
        glossary_total,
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
        "| Style | Valid JSON Pages | Strict Pass Pages | Covered Balloons | Kana-Free | CJK-Free | Echo-Free | Glossary Hits |".to_owned(),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |".to_owned(),
    ];
    for item in reports {
        let glossary = if item.glossary_total > 0 {
            format!("{}/{}", item.glossary_hits, item.glossary_total)
        } else {
            "n/a".to_owned()
        };
        lines.push(format!(
            "| {} | {}/{} | {}/{} | {}/{} | {}/{} | {}/{} | {}/{} | {} |",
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
            glossary,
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
