use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, ensure};

pub fn build_merge_python_snippet(
    base_model: &str,
    base_revision: &str,
    adapter_dir: &Path,
    merged_dir: &Path,
) -> String {
    format!(
        "import torch; from peft import PeftModel; from transformers import AutoModelForCausalLM, AutoTokenizer; \
         tok = AutoTokenizer.from_pretrained({base_model:?}, revision={base_revision:?}); \
         base = AutoModelForCausalLM.from_pretrained({base_model:?}, revision={base_revision:?}, torch_dtype=torch.bfloat16, device_map='auto'); \
         merged = PeftModel.from_pretrained(base, {adapter:?}).merge_and_unload(); \
         merged.save_pretrained({merged:?}, safe_serialization=True); tok.save_pretrained({merged:?})",
        base_model = base_model,
        base_revision = base_revision,
        adapter = adapter_dir.to_string_lossy(),
        merged = merged_dir.to_string_lossy(),
    )
}

pub fn build_gguf_commands(
    merged_dir: &Path,
    gguf_dir: &Path,
    model_name: &str,
    llama_cpp_dir: &Path,
    quants: &[String],
) -> Vec<(String, Vec<String>)> {
    let convert_script: PathBuf = llama_cpp_dir.join("convert_hf_to_gguf.py");
    let quantize_bin: PathBuf = llama_cpp_dir.join("build").join("bin").join("llama-quantize");
    let f16_path = gguf_dir.join(format!("{model_name}-F16.gguf"));

    let mut commands = vec![(
        "python".to_owned(),
        vec![
            convert_script.to_string_lossy().into_owned(),
            merged_dir.to_string_lossy().into_owned(),
            "--outfile".to_owned(),
            f16_path.to_string_lossy().into_owned(),
            "--outtype".to_owned(),
            "f16".to_owned(),
        ],
    )];

    for quant in quants {
        let q_upper = quant.trim().to_uppercase();
        if q_upper.is_empty() || q_upper == "F16" {
            continue;
        }
        let q_path = gguf_dir.join(format!("{model_name}-{q_upper}.gguf"));
        commands.push((
            quantize_bin.to_string_lossy().into_owned(),
            vec![
                f16_path.to_string_lossy().into_owned(),
                q_path.to_string_lossy().into_owned(),
                q_upper,
            ],
        ));
    }

    commands
}

pub fn run_export_pipeline(
    base_model: &str,
    base_revision: &str,
    adapter_dir: &Path,
    merged_dir: &Path,
    gguf_dir: Option<&Path>,
    model_name: &str,
    llama_cpp_dir: &Path,
    quants: &[String],
    hf_repo: Option<&str>,
    dry_run: bool,
) -> Result<()> {
    let py_code = build_merge_python_snippet(base_model, base_revision, adapter_dir, merged_dir);
    if dry_run {
        println!(
            "[dry-run] merge {base_model}@{base_revision} + {} -> {}",
            adapter_dir.display(),
            merged_dir.display()
        );
        if let Some(gdir) = gguf_dir {
            for (prog, args) in build_gguf_commands(merged_dir, gdir, model_name, llama_cpp_dir, quants) {
                println!("[dry-run] cmd: {prog} {}", args.join(" "));
            }
        }
        if let Some(repo) = hf_repo {
            let src = gguf_dir.unwrap_or(merged_dir);
            println!("[dry-run] upload {} -> hf://{repo}", src.display());
        }
        return Ok(());
    }

    std::fs::create_dir_all(merged_dir)?;
    let merge_status = Command::new("python")
        .arg("-c")
        .arg(&py_code)
        .status()
        .context("Failed to launch python for PEFT LoRA merge")?;
    ensure!(merge_status.success(), "PEFT merge failed with {merge_status}");

    if let Some(gdir) = gguf_dir {
        std::fs::create_dir_all(gdir)?;
        for (prog, args) in build_gguf_commands(merged_dir, gdir, model_name, llama_cpp_dir, quants) {
            let status = Command::new(&prog)
                .args(&args)
                .status()
                .with_context(|| format!("Failed to run {prog}"))?;
            ensure!(status.success(), "Command {prog} failed with {status}");
        }
    }

    if let Some(repo) = hf_repo {
        let src = gguf_dir.unwrap_or(merged_dir);
        let status = Command::new("huggingface-cli")
            .args(["upload", repo, &src.to_string_lossy(), "--repo-type", "model"])
            .status()
            .context("Failed to run huggingface-cli upload")?;
        ensure!(status.success(), "huggingface-cli upload failed with {status}");
    }

    Ok(())
}
