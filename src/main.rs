use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};

use manga_ja_vi::corpus::{CorpusFormat, group_pairs_into_scenes, load_parallel_pairs};
use manga_ja_vi::data::{
    BASE_MODEL, BASE_REVISION, existing_source_pages, json_object, load_sfx_lexicon, read_corpus,
};
use manga_ja_vi::distill::{distill_scene_with_options, read_done_ids, read_raw_scenes};
use manga_ja_vi::dpo::{DpoExportOptions, export_synthetic_dpo_pairs, write_dpo_jsonl};
use manga_ja_vi::eval::{
    call_openai_chat_with_client, evaluate_scenes_concurrent_with_client, format_markdown_summary,
    write_json_new,
};
use manga_ja_vi::gguf::run_export_pipeline;
use manga_ja_vi::http::HttpClient;
use manga_ja_vi::lzp::{extract_dpo_pairs, load_glossary_file, lzp_to_scene};
use manga_ja_vi::opus::{OpusDataset, OpusMineOptions, download_opus_zip, mine_opus_moses_zip};
use manga_ja_vi::prompt::PromptStyle;
use manga_ja_vi::pronouns::{PronounRegister, classify_vi_registers};
use manga_ja_vi::sft::{SftExportOptions, SftStyle, export_sft_examples_with_options, write_sft_jsonl};
use manga_ja_vi::validate::validate_translation_with_checks;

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
    /// Validate corpus integrity and print scene/page/balloon counts + pronoun register coverage.
    Stats {
        /// Include extended + mastery + pronoun-complex corpora and validate every page + cue check.
        #[arg(long)]
        all: bool,
    },
    /// Export single-source-of-truth ChatML SFT JSONL for train.py (--sft-train).
    ExportSft {
        #[arg(long = "train-file")]
        train_files: Vec<PathBuf>,
        #[arg(long = "eval-file")]
        eval_files: Vec<PathBuf>,
        /// Include all curated training files (base + extended + mastery + pronoun-complex).
        #[arg(long)]
        all: bool,
        #[arg(long, value_enum, default_value_t = SftStyle::Mixed)]
        style: SftStyle,
        #[arg(long, default_value_t = 0.15)]
        cold_start_ratio: f64,
        #[arg(long, default_value_t = 0.2)]
        glossary_dropout: f64,
        #[arg(long, default_value_t = 0.65)]
        pronoun_lock_ratio: f64,
        #[arg(long, default_value_t = 4126)]
        seed: u64,
        #[arg(long)]
        output: PathBuf,
    },
    /// Export synthetic anti-repetition & anti-pronoun-drift DPO preference pairs from curated scenes.
    ExportDpo {
        #[arg(long = "train-file")]
        train_files: Vec<PathBuf>,
        #[arg(long = "eval-file")]
        eval_files: Vec<PathBuf>,
        /// Include all curated training files.
        #[arg(long)]
        all: bool,
        #[arg(long, value_enum, default_value_t = SftStyle::Mixed)]
        style: SftStyle,
        #[arg(long, default_value_t = true)]
        lock_pronouns: bool,
        #[arg(long, default_value_t = 4126)]
        seed: u64,
        #[arg(long)]
        output: PathBuf,
    },
    /// Download and mine real Japanese->Vietnamese parallel corpora from OPUS with pronoun balancing.
    FetchOpus {
        #[arg(long, value_enum, default_value_t = OpusDataset::Opensubtitles2024)]
        dataset: OpusDataset,
        /// Optional pre-downloaded Moses .zip file (skips download when provided).
        #[arg(long)]
        zip_path: Option<PathBuf>,
        #[arg(long, default_value = "data/raw/cache")]
        cache_dir: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        prefix: Option<String>,
        #[arg(long, default_value_t = 4)]
        bubbles_per_page: usize,
        #[arg(long, default_value_t = 3)]
        pages_per_scene: usize,
        #[arg(long, default_value_t = 2000)]
        max_scenes: usize,
        #[arg(long, default_value_t = 250)]
        max_per_register: usize,
        #[arg(long, default_value_t = true)]
        infer_guide: bool,
        #[arg(long = "dedup-against")]
        dedup_against: Vec<PathBuf>,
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
        #[arg(long, default_value_t = 1)]
        concurrency: usize,
        /// Inject active Vietnamese pronoun lock from earlier pages on pages 2..N.
        #[arg(long)]
        lock_pronouns: bool,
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
        #[arg(long, default_value_t = 1)]
        concurrency: usize,
        #[arg(long, default_value_t = true)]
        strict_vi: bool,
        #[arg(long, default_value_t = true)]
        lock_pronouns: bool,
        #[arg(long)]
        sfx_lexicon: Option<PathBuf>,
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

fn all_curated_train_files() -> Vec<PathBuf> {
    let mut files = vec![PathBuf::from("data/train.jsonl")];
    for candidate in [
        "data/train_extended.jsonl",
        "data/train_vietnamese_mastery.jsonl",
        "data/train_pronoun_complex.jsonl",
        "data/train_jvr_v2_mastery.jsonl",
    ] {
        let path = PathBuf::from(candidate);
        if path.exists() {
            files.push(path);
        }
    }
    files
}

fn all_curated_eval_files() -> Vec<PathBuf> {
    let mut files = vec![PathBuf::from("data/eval.jsonl")];
    let ext = PathBuf::from("data/eval_extended.jsonl");
    if ext.exists() {
        files.push(ext);
    }
    files
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Stats { all } => {
            let train_paths = if all {
                all_curated_train_files()
            } else {
                vec![PathBuf::from("data/train.jsonl")]
            };
            let eval_paths = if all {
                all_curated_eval_files()
            } else {
                vec![PathBuf::from("data/eval.jsonl")]
            };
            let train_refs: Vec<&Path> = train_paths.iter().map(PathBuf::as_path).collect();
            let eval_refs: Vec<&Path> = eval_paths.iter().map(PathBuf::as_path).collect();
            let (train, eval_set) = read_corpus(&train_refs, &eval_refs)?;

            if all {
                for scene in train.iter().chain(eval_set.iter()) {
                    for (idx, page) in scene.pages.iter().enumerate() {
                        let check = validate_translation_with_checks(
                            &json_object(&page.vi),
                            &page.ja,
                            None,
                            None,
                            &scene.glossary,
                            Some(&page.checks),
                            false,
                            true,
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

            if all {
                let mut reg_counts: HashMap<PronounRegister, usize> = HashMap::new();
                for scene in train.iter().chain(eval_set.iter()) {
                    let lines: Vec<&str> = scene
                        .pages
                        .iter()
                        .flat_map(|p| p.vi.iter().map(|(_, v)| v.as_str()))
                        .collect();
                    for reg in classify_vi_registers(&lines) {
                        *reg_counts.entry(reg).or_insert(0) += 1;
                    }
                }
                let summary: Vec<String> = PronounRegister::ALL
                    .iter()
                    .filter_map(|reg| reg_counts.get(reg).map(|cnt| format!("{}={cnt}", reg.slug())))
                    .collect();
                println!("pronoun_registers (scenes): {}", summary.join(", "));
            }
        }
        Commands::ExportSft {
            train_files,
            eval_files,
            all,
            style,
            cold_start_ratio,
            glossary_dropout,
            pronoun_lock_ratio,
            seed,
            output,
        } => {
            let train_paths = if !train_files.is_empty() {
                train_files
            } else if all {
                all_curated_train_files()
            } else {
                vec![PathBuf::from("data/train.jsonl")]
            };
            let eval_paths = if !eval_files.is_empty() {
                eval_files
            } else if all {
                all_curated_eval_files()
            } else {
                vec![PathBuf::from("data/eval.jsonl")]
            };
            let train_refs: Vec<&Path> = train_paths.iter().map(PathBuf::as_path).collect();
            let eval_refs: Vec<&Path> = eval_paths.iter().map(PathBuf::as_path).collect();
            let (train_scenes, _) = read_corpus(&train_refs, &eval_refs)?;
            let examples = export_sft_examples_with_options(
                &train_scenes,
                &SftExportOptions {
                    style,
                    cold_start_ratio,
                    glossary_dropout,
                    pronoun_lock_ratio,
                    seed,
                },
            )?;
            write_sft_jsonl(&examples, &output)?;
            println!(
                "Exported {} SFT turn(s) from {} scene(s) -> {}",
                examples.len(),
                train_scenes.len(),
                output.display()
            );
        }
        Commands::ExportDpo {
            train_files,
            eval_files,
            all,
            style,
            lock_pronouns,
            seed,
            output,
        } => {
            let train_paths = if !train_files.is_empty() {
                train_files
            } else if all {
                all_curated_train_files()
            } else {
                vec![PathBuf::from("data/train.jsonl")]
            };
            let eval_paths = if !eval_files.is_empty() {
                eval_files
            } else if all {
                all_curated_eval_files()
            } else {
                vec![PathBuf::from("data/eval.jsonl")]
            };
            let train_refs: Vec<&Path> = train_paths.iter().map(PathBuf::as_path).collect();
            let eval_refs: Vec<&Path> = eval_paths.iter().map(PathBuf::as_path).collect();
            let (train_scenes, _) = read_corpus(&train_refs, &eval_refs)?;
            let pairs = export_synthetic_dpo_pairs(
                &train_scenes,
                &DpoExportOptions {
                    style,
                    lock_pronouns,
                    seed,
                },
            )?;
            write_dpo_jsonl(&pairs, &output)?;
            println!(
                "Exported {} DPO preference pair(s) from {} scene(s) -> {}",
                pairs.len(),
                train_scenes.len(),
                output.display()
            );
        }
        Commands::FetchOpus {
            dataset,
            zip_path,
            cache_dir,
            output,
            prefix,
            bubbles_per_page,
            pages_per_scene,
            max_scenes,
            max_per_register,
            infer_guide,
            dedup_against,
        } => {
            let resolved_zip = match zip_path {
                Some(p) => p,
                None => download_opus_zip(dataset, &cache_dir)?,
            };
            let dedup_paths = if dedup_against.is_empty() {
                let mut paths = all_curated_train_files();
                paths.extend(all_curated_eval_files());
                paths
            } else {
                dedup_against
            };
            let refs: Vec<&Path> = dedup_paths.iter().map(PathBuf::as_path).collect();
            let existing = existing_source_pages(&refs)?;

            let report = mine_opus_moses_zip(
                &resolved_zip,
                &OpusMineOptions {
                    prefix: prefix.unwrap_or_else(|| dataset.slug().to_owned()),
                    bubbles_per_page,
                    pages_per_scene,
                    max_scenes,
                    max_per_register,
                    infer_guide,
                    existing_pages: existing,
                },
            )?;

            if let Some(parent) = output.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            let mut out = OpenOptions::new().write(true).create(true).truncate(true).open(&output)?;
            for scene in &report.scenes {
                writeln!(out, "{}", serde_json::to_string(scene)?)?;
            }
            let reg_str: Vec<String> = report
                .register_pair_counts
                .iter()
                .map(|(slug, cnt)| format!("{slug}={cnt}"))
                .collect();
            println!(
                "OPUS mined {} clean pair(s) from {} total line(s) -> {} balanced scene(s) in {}",
                report.clean_pairs,
                report.total_lines,
                report.scenes.len(),
                output.display()
            );
            println!("register_pairs: {}", reg_str.join(", "));
        }
        Commands::Eval {
            base_url,
            model,
            api_key,
            style,
            eval_files,
            max_tokens,
            concurrency,
            lock_pronouns,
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

            let make_worker = |_| {
                let mut client = HttpClient::new(90);
                let base_u = base_url.clone();
                let key_opt = api_key.clone();
                let mdl = model.clone();
                move |messages: &[manga_ja_vi::prompt::Message]| {
                    call_openai_chat_with_client(
                        &mut client,
                        &base_u,
                        key_opt.as_deref(),
                        &mdl,
                        messages,
                        0.0,
                        max_tokens,
                    )
                }
            };

            let (report_json, md_text) = match style {
                EvalStyleArg::Both => {
                    let koharu = evaluate_scenes_concurrent_with_client(
                        &heldout,
                        PromptStyle::Koharu,
                        concurrency,
                        lock_pronouns,
                        make_worker,
                    )?;
                    let lilyzono = evaluate_scenes_concurrent_with_client(
                        &heldout,
                        PromptStyle::Lilyzono,
                        concurrency,
                        lock_pronouns,
                        make_worker,
                    )?;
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
                        "romaji_sfx_free_pages": koharu.romaji_sfx_free_pages + lilyzono.romaji_sfx_free_pages,
                        "translationese_free_pages": koharu.translationese_free_pages + lilyzono.translationese_free_pages,
                        "pronoun_consistent_pages": koharu.pronoun_consistent_pages + lilyzono.pronoun_consistent_pages,
                        "cue_hits": koharu.cue_hits + lilyzono.cue_hits,
                        "cue_total": koharu.cue_total + lilyzono.cue_total,
                    });
                    (val, md)
                }
                EvalStyleArg::Koharu | EvalStyleArg::Lilyzono => {
                    let st = if matches!(style, EvalStyleArg::Koharu) {
                        PromptStyle::Koharu
                    } else {
                        PromptStyle::Lilyzono
                    };
                    let report = evaluate_scenes_concurrent_with_client(
                        &heldout,
                        st,
                        concurrency,
                        lock_pronouns,
                        make_worker,
                    )?;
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
                let mut paths = all_curated_train_files();
                paths.extend(all_curated_eval_files());
                paths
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
            concurrency,
            strict_vi,
            lock_pronouns,
            sfx_lexicon,
        } => {
            let resolved_key = api_key.or_else(|| std::env::var("DISTILL_API_KEY").ok());
            let min_gap = if rpm > 0.0 {
                Duration::from_secs_f64(60.0 / rpm)
            } else {
                Duration::ZERO
            };
            let lexicon_path = sfx_lexicon.or_else(|| {
                let p = PathBuf::from("data/sfx_lexicon.json");
                p.exists().then_some(p)
            });
            let lexicon = lexicon_path.as_deref().map(load_sfx_lexicon).transpose()?;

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
            let out_file = OpenOptions::new().create(true).append(true).open(&output)?;
            let out_mutex = Mutex::new(out_file);
            let rate_mutex = Mutex::new(Option::<Instant>::None);
            let next_idx = AtomicUsize::new(0);
            let completed = AtomicUsize::new(0);
            let skipped = AtomicUsize::new(0);
            let total = pending.len();
            let workers = concurrency.max(1).min(total.max(1));

            std::thread::scope(|scope| {
                for _ in 0..workers {
                    scope.spawn(|| {
                        let mut client = HttpClient::new(90);
                        loop {
                            let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                            if idx >= pending.len() {
                                break;
                            }
                            let scene = &pending[idx];
                            let res = distill_scene_with_options(
                                scene,
                                style,
                                Duration::ZERO,
                                lexicon.as_ref(),
                                strict_vi,
                                lock_pronouns,
                                |messages| {
                                    if !min_gap.is_zero() {
                                        let mut last_guard = rate_mutex.lock().unwrap();
                                        if let Some(last) = *last_guard {
                                            let elapsed = last.elapsed();
                                            if elapsed < min_gap {
                                                std::thread::sleep(min_gap - elapsed);
                                            }
                                        }
                                        *last_guard = Some(Instant::now());
                                    }
                                    call_openai_chat_with_client(
                                        &mut client,
                                        &base_url,
                                        resolved_key.as_deref(),
                                        &model,
                                        messages,
                                        0.1,
                                        1024,
                                    )
                                },
                            );
                            match res {
                                Ok(distilled) => {
                                    let line = serde_json::to_string(&distilled).expect("serializable");
                                    {
                                        let mut guard = out_mutex.lock().unwrap();
                                        let _ = writeln!(guard, "{line}");
                                        let _ = guard.flush();
                                    }
                                    let done_now = completed.fetch_add(1, Ordering::Relaxed) + 1;
                                    println!("[ok] {} ({done_now}/{total})", scene.id);
                                }
                                Err(err) => {
                                    skipped.fetch_add(1, Ordering::Relaxed);
                                    eprintln!("[skip] {}: {err}", scene.id);
                                }
                            }
                        }
                    });
                }
            });

            println!(
                "Distilled {} scene(s), skipped {}, already done {}.",
                completed.load(Ordering::Relaxed),
                skipped.load(Ordering::Relaxed),
                done_ids.len()
            );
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
