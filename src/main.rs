use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};

use manga_ja_vi::corpus::{CorpusFormat, group_pairs_into_scenes, load_parallel_pairs};
use manga_ja_vi::data::{
    BASE_MODEL, BASE_REVISION, existing_source_pages, json_object, read_corpus,
};
use manga_ja_vi::distill::{distill_scene, read_done_ids, read_raw_scenes};
use manga_ja_vi::eval::{
    call_openai_chat, evaluate_scenes, format_markdown_summary, write_json_new,
};
use manga_ja_vi::gguf::run_export_pipeline;
use manga_ja_vi::lzp::{extract_dpo_pairs, load_glossary_file, lzp_to_scene};
use manga_ja_vi::prompt::PromptStyle;
use manga_ja_vi::validate::validate_translation;

#[derive(Parser)]
#[command(name = "manga-ja-vi", version, about = "Fast Rust CLI for JA->VI manga translation models (Koharu & Lilyzono)")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum EvalStyleArg {
    Koharu,
    Lilyzono,
    Both,
}

#[derive(Subcommand)]
enum Commands {
    /// Validate corpus integrity and print scene/page/balloon counts.
    Stats {
        /// Also include data/train_extended.jsonl and data/eval_extended.jsonl and validate every page.
        #[arg(long)]
        all: bool,
    },
    /// Evaluate a local or remote OpenAI-compatible model endpoint.
    Eval {
        #[arg(long, default_value = "http://127.0.0.1:8787/v1")]
        base_url: String,
        #[arg(long, default_value = BASE_MODEL)]
        model: String,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long, value_enum, default_value_t = EvalStyleArg::Koharu)]
        style: EvalStyleArg,
        #[arg(long = "eval-file")]
        eval_files: Vec<PathBuf>,
        #[arg(long, default_value_t = 512)]
        max_tokens: u32,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        markdown_out: Option<PathBuf>,
    },
    /// Convert translated Lilyzono .lzp v2 archives into scene JSONL.
    ImportLzp {
        inputs: Vec<PathBuf>,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        guide: Option<PathBuf>,
        #[arg(long)]
        glossary: Option<PathBuf>,
        #[arg(long)]
        skip_invalid: bool,
    },
    /// Extract DPO preference pairs by diffing a draft .lzp against a proofread .lzp.
    DpoDiff {
        #[arg(long)]
        draft: PathBuf,
        #[arg(long)]
        proofread: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, value_enum, default_value_t = PromptStyle::Lilyzono)]
        style: PromptStyle,
        #[arg(long)]
        guide: Option<PathBuf>,
        #[arg(long)]
        glossary: Option<PathBuf>,
    },
    /// Filter parallel JA-VI TSV/JSONL dialogue corpora and group into multi-page scenes.
    ImportCorpus {
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, value_enum, default_value_t = CorpusFormat::Auto)]
        format: CorpusFormat,
        #[arg(long, default_value = "corpus")]
        prefix: String,
        #[arg(long, default_value_t = 4)]
        bubbles_per_page: usize,
        #[arg(long, default_value_t = 3)]
        pages_per_scene: usize,
        #[arg(long, default_value_t = 0)]
        max_scenes: usize,
        #[arg(long = "dedup-against")]
        dedup_against: Vec<PathBuf>,
    },
    /// Zero-budget distillation from a free OpenAI-compatible teacher endpoint with checkpoint resume.
    Distill {
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value = "https://generativelanguage.googleapis.com/v1beta/openai")]
        base_url: String,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long)]
        model: String,
        #[arg(long, value_enum, default_value_t = PromptStyle::Lilyzono)]
        style: PromptStyle,
        #[arg(long, default_value_t = 10.0)]
        rpm: f64,
        #[arg(long, default_value_t = 200)]
        daily_limit: usize,
    },
    /// Merge a PEFT LoRA adapter, convert to GGUF via llama.cpp, and optionally upload to Hugging Face.
    ExportGguf {
        #[arg(long, default_value = BASE_MODEL)]
        base_model: String,
        #[arg(long, default_value = BASE_REVISION)]
        base_revision: String,
        #[arg(long)]
        adapter_dir: PathBuf,
        #[arg(long)]
        merged_dir: PathBuf,
        #[arg(long)]
        gguf_dir: Option<PathBuf>,
        #[arg(long, default_value = "Hy-MT3-7B-Manga-Ja-Vi")]
        model_name: String,
        #[arg(long, default_value = "llama.cpp")]
        llama_cpp_dir: PathBuf,
        #[arg(long, default_value = "Q4_K_M,Q8_0")]
        quants: String,
        #[arg(long)]
        hf_repo: Option<String>,
        #[arg(long)]
        dry_run: bool,
    },
}

fn read_optional_guide(path: Option<&Path>) -> Result<String> {
    let Some(p) = path else {
        return Ok(String::new());
    };
    let text = std::fs::read_to_string(p)?;
    Ok(text.trim_start_matches('\u{feff}').trim().to_owned())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Stats { all } => {
            let mut train_paths = vec![PathBuf::from("data/train.jsonl")];
            let mut eval_paths = vec![PathBuf::from("data/eval.jsonl")];
            if all {
                train_paths.push(PathBuf::from("data/train_extended.jsonl"));
                eval_paths.push(PathBuf::from("data/eval_extended.jsonl"));
            }
            let train_refs: Vec<&Path> = train_paths.iter().map(PathBuf::as_path).collect();
            let eval_refs: Vec<&Path> = eval_paths.iter().map(PathBuf::as_path).collect();
            let (train, eval_set) = read_corpus(&train_refs, &eval_refs)?;

            if all {
                for scene in train.iter().chain(eval_set.iter()) {
                    for (idx, page) in scene.pages.iter().enumerate() {
                        let check = validate_translation(
                            &json_object(&page.vi),
                            &page.ja,
                            None,
                            None,
                            &scene.glossary,
                            false,
                        );
                        if !check.ok || !check.warnings.is_empty() {
                            bail!(
                                "{}/p{} failed check: errors={:?} warnings={:?}",
                                scene.id,
                                idx + 1,
                                check.errors,
                                check.warnings
                            );
                        }
                    }
                }
            }

            let train_pages: usize = train.iter().map(|s| s.pages.len()).sum();
            let train_balloons: usize = train.iter().flat_map(|s| s.pages.iter()).map(|p| p.ja.len()).sum();
            let eval_pages: usize = eval_set.iter().map(|s| s.pages.len()).sum();
            let eval_balloons: usize = eval_set.iter().flat_map(|s| s.pages.iter()).map(|p| p.ja.len()).sum();
            println!("train: {} scenes, {train_pages} pages, {train_balloons} balloons", train.len());
            println!("eval: {} scenes, {eval_pages} pages, {eval_balloons} balloons", eval_set.len());
        }
        Commands::Eval {
            base_url,
            model,
            api_key,
            style,
            eval_files,
            max_tokens,
            output,
            markdown_out,
        } => {
            if output.exists() {
                bail!("Output already exists: {}", output.display());
            }
            if let Some(ref md) = markdown_out
                && md.exists()
            {
                bail!("Markdown output already exists: {}", md.display());
            }

            let files = if eval_files.is_empty() {
                vec![PathBuf::from("data/eval.jsonl")]
            } else {
                eval_files
            };
            let refs: Vec<&Path> = files.iter().map(PathBuf::as_path).collect();
            let (_, heldout) = read_corpus(&[], &refs)?;

            let mut call = |messages: &[manga_ja_vi::prompt::Message]| {
                call_openai_chat(&base_url, api_key.as_deref(), &model, messages, 0.0, max_tokens, 90)
            };

            let (report_json, md_text) = match style {
                EvalStyleArg::Both => {
                    let koharu = evaluate_scenes(&heldout, PromptStyle::Koharu, &mut call)?;
                    let lilyzono = evaluate_scenes(&heldout, PromptStyle::Lilyzono, &mut call)?;
                    let md = format_markdown_summary(&model, &[&koharu, &lilyzono]);
                    let val = serde_json::json!({
                        "model": model,
                        "styles": {
                            "koharu": koharu,
                            "lilyzono": lilyzono,
                        },
                        "valid_pages": koharu.valid_pages + lilyzono.valid_pages,
                        "strict_pass_pages": koharu.strict_pass_pages + lilyzono.strict_pass_pages,
                        "pages": koharu.pages + lilyzono.pages,
                        "balloons": koharu.balloons + lilyzono.balloons,
                        "covered_balloons": koharu.covered_balloons + lilyzono.covered_balloons,
                    });
                    (val, md)
                }
                EvalStyleArg::Koharu | EvalStyleArg::Lilyzono => {
                    let st = if matches!(style, EvalStyleArg::Koharu) {
                        PromptStyle::Koharu
                    } else {
                        PromptStyle::Lilyzono
                    };
                    let report = evaluate_scenes(&heldout, st, &mut call)?;
                    let md = format_markdown_summary(&model, &[&report]);
                    let mut val = serde_json::to_value(&report)?;
                    val.as_object_mut()
                        .context("report must be object")?
                        .insert("model".to_owned(), serde_json::Value::String(model));
                    (val, md)
                }
            };

            write_json_new(&output, &report_json)?;
            if let Some(md_path) = markdown_out {
                if let Some(parent) = md_path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&md_path, md_text)?;
            }
        }
        Commands::ImportLzp {
            inputs,
            output,
            guide,
            glossary,
            skip_invalid,
        } => {
            let guide_text = read_optional_guide(guide.as_deref())?;
            let gloss = load_glossary_file(glossary.as_deref())?;
            if let Some(parent) = output.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            let mut out = OpenOptions::new().write(true).create(true).truncate(true).open(&output)?;
            let mut count = 0usize;
            for path in &inputs {
                let scene = lzp_to_scene(path, None, &guide_text, &gloss, skip_invalid)?;
                writeln!(out, "{}", serde_json::to_string(&scene)?)?;
                count += 1;
            }
            println!("Imported {count} scene(s) -> {}", output.display());
        }
        Commands::DpoDiff {
            draft,
            proofread,
            output,
            style,
            guide,
            glossary,
        } => {
            let guide_text = read_optional_guide(guide.as_deref())?;
            let gloss = load_glossary_file(glossary.as_deref())?;
            let pairs = extract_dpo_pairs(&draft, &proofread, style, &guide_text, &gloss)?;
            if let Some(parent) = output.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            let mut out = OpenOptions::new().write(true).create(true).truncate(true).open(&output)?;
            for pair in &pairs {
                writeln!(out, "{}", serde_json::to_string(pair)?)?;
            }
            println!("Extracted {} DPO pair(s) -> {}", pairs.len(), output.display());
        }
        Commands::ImportCorpus {
            input,
            output,
            format,
            prefix,
            bubbles_per_page,
            pages_per_scene,
            max_scenes,
            dedup_against,
        } => {
            let dedup_paths = if dedup_against.is_empty() {
                vec![PathBuf::from("data/train.jsonl"), PathBuf::from("data/eval.jsonl")]
            } else {
                dedup_against
            };
            let refs: Vec<&Path> = dedup_paths.iter().map(PathBuf::as_path).collect();
            let existing = existing_source_pages(&refs)?;
            let pairs = load_parallel_pairs(&input, format)?;
            let mut scenes = group_pairs_into_scenes(
                &pairs,
                &prefix,
                bubbles_per_page,
                pages_per_scene,
                &existing,
            )?;
            if max_scenes > 0 {
                scenes.truncate(max_scenes);
            }
            if let Some(parent) = output.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            let mut out = OpenOptions::new().write(true).create(true).truncate(true).open(&output)?;
            for scene in &scenes {
                writeln!(out, "{}", serde_json::to_string(scene)?)?;
            }
            println!(
                "Kept {} clean pair(s) -> {} scene(s) in {}",
                pairs.len(),
                scenes.len(),
                output.display()
            );
        }
        Commands::Distill {
            input,
            output,
            base_url,
            api_key,
            model,
            style,
            rpm,
            daily_limit,
        } => {
            let resolved_key = api_key.or_else(|| std::env::var("DISTILL_API_KEY").ok());
            let sleep_dur = if rpm > 0.0 {
                Duration::from_secs_f64(60.0 / rpm)
            } else {
                Duration::ZERO
            };
            let scenes = read_raw_scenes(&input)?;
            let done_ids = read_done_ids(&output)?;
            let pending: Vec<_> = scenes
                .into_iter()
                .filter(|s| !done_ids.contains(&s.id))
                .take(daily_limit)
                .collect();

            if let Some(parent) = output.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            let mut out = OpenOptions::new().create(true).append(true).open(&output)?;
            let mut completed = 0usize;
            let mut skipped = 0usize;
            let total = pending.len();

            for scene in &pending {
                let res = distill_scene(scene, style, sleep_dur, |messages| {
                    call_openai_chat(&base_url, resolved_key.as_deref(), &model, messages, 0.1, 1024, 90)
                });
                match res {
                    Ok(distilled) => {
                        writeln!(out, "{}", serde_json::to_string(&distilled)?)?;
                        out.flush()?;
                        completed += 1;
                        println!("[ok] {} ({completed}/{total})", scene.id);
                        if !sleep_dur.is_zero() {
                            std::thread::sleep(sleep_dur);
                        }
                    }
                    Err(err) => {
                        skipped += 1;
                        eprintln!("[skip] {}: {err}", scene.id);
                    }
                }
            }
            println!("Distilled {completed} scene(s), skipped {skipped}, already done {}.", done_ids.len());
        }
        Commands::ExportGguf {
            base_model,
            base_revision,
            adapter_dir,
            merged_dir,
            gguf_dir,
            model_name,
            llama_cpp_dir,
            quants,
            hf_repo,
            dry_run,
        } => {
            let quant_list: Vec<String> = quants
                .split(',')
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect();
            run_export_pipeline(
                &base_model,
                &base_revision,
                &adapter_dir,
                &merged_dir,
                gguf_dir.as_deref(),
                &model_name,
                &llama_cpp_dir,
                &quant_list,
                hf_repo.as_deref(),
                dry_run,
            )?;
        }
    }
    Ok(())
}
