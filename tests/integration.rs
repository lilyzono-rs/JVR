use std::collections::HashSet;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new() -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("manga-ja-vi-test-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

use zip::ZipWriter;
use zip::write::SimpleFileOptions;

use manga_ja_vi::corpus::{group_pairs_into_scenes, is_clean_pair};
use manga_ja_vi::data::{
    Page, Scene, json_object, koharu_keys, lilyzono_keys, read_corpus, remap_keys,
};
use manga_ja_vi::distill::{RawPage, RawScene, distill_scene};
use manga_ja_vi::eval::{evaluate_scenes, format_markdown_summary};
use manga_ja_vi::gguf::build_gguf_commands;
use manga_ja_vi::lzp::{extract_dpo_pairs, lzp_to_scene};
use manga_ja_vi::prompt::{
    HISTORY_CHARS_LILYZONO, HISTORY_PAGES_KOHARU, PromptStyle, SYSTEM_KOHARU, prompt_for,
    system_for,
};
use manga_ja_vi::validate::validate_translation;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn write_lzp(path: &Path, pages: serde_json::Value) {
    let file = File::create(path).unwrap();
    let mut writer = ZipWriter::new(file);
    writer
        .start_file("project.json", SimpleFileOptions::default())
        .unwrap();
    let manifest = serde_json::json!({
        "app": "Lilyzono",
        "version": 2,
        "pages": pages,
    });
    writer
        .write_all(serde_json::to_string(&manifest).unwrap().as_bytes())
        .unwrap();
    writer.finish().unwrap();
}

#[test]
fn base_and_extended_corpora_are_disjoint_and_valid() {
    let root = repo_root();
    let (base_train, base_eval) = read_corpus(
        &[&root.join("data/train.jsonl")],
        &[&root.join("data/eval.jsonl")],
    )
    .unwrap();
    assert_eq!(base_train.len(), 10);
    assert_eq!(base_eval.len(), 4);
    assert_eq!(base_train.iter().map(|s| s.pages.len()).sum::<usize>(), 30);
    assert_eq!(base_eval.iter().map(|s| s.pages.len()).sum::<usize>(), 12);

    let (train, eval_set) = read_corpus(
        &[
            &root.join("data/train.jsonl"),
            &root.join("data/train_extended.jsonl"),
        ],
        &[
            &root.join("data/eval.jsonl"),
            &root.join("data/eval_extended.jsonl"),
        ],
    )
    .unwrap();
    assert_eq!(train.len(), 30);
    assert_eq!(eval_set.len(), 12);

    for scene in train.iter().chain(eval_set.iter()) {
        for page in &scene.pages {
            let check = validate_translation(
                &json_object(&page.vi),
                &page.ja,
                None,
                None,
                &scene.glossary,
                false,
            );
            assert!(check.ok, "{}: {:?}", scene.id, check.errors);
            assert!(check.warnings.is_empty(), "{}: {:?}", scene.id, check.warnings);
        }
    }
}

#[test]
fn prompt_formats_match_koharu_and_lilyzono_contracts() {
    assert_eq!(koharu_keys(3), vec!["1", "2", "3"]);
    assert_eq!(koharu_keys(10)[0], "01");
    assert_eq!(lilyzono_keys(3), vec!["B001", "B002", "B003"]);

    let root = repo_root();
    let (train, _) = read_corpus(&[&root.join("data/train.jsonl")], &[]).unwrap();
    let scene = &train[0];
    let messages = prompt_for(
        &scene.pages[2].ja,
        &scene.pages[..2],
        PromptStyle::Koharu,
        "",
        &[],
        &[],
        &[],
        None,
        HISTORY_CHARS_LILYZONO,
    );
    assert_eq!(messages[0].role, "system");
    assert_eq!(messages[0].content, SYSTEM_KOHARU);
    assert_eq!(messages.len(), 1 + 2 * HISTORY_PAGES_KOHARU + 1);

    let page1 = Page::new(
        vec![("1".into(), "あ".into()), ("2".into(), "い".into())],
        vec![("1".into(), "A".into()), ("2".into(), "B".into())],
    );
    let page2 = Page {
        ja: vec![
            ("1".into(), "ドン".into()),
            ("2".into(), "行くぞ".into()),
            ("3".into(), "待て".into()),
        ],
        vi: vec![
            ("1".into(), "RẦM".into()),
            ("2".into(), "Đi thôi".into()),
            ("3".into(), "Đợi đã".into()),
        ],
        sfx_keys: vec!["1".into()],
        panels: vec![vec!["1".into(), "2".into()], vec!["3".into()]],
    };
    let lily_msgs = prompt_for(
        &page2.ja,
        &[page1],
        PromptStyle::Lilyzono,
        "A xưng tớ - cậu",
        &[("蒼穹石".into(), "Lam Khung Thạch".into())],
        &page2.sfx_keys,
        &page2.panels,
        None,
        HISTORY_CHARS_LILYZONO,
    );
    let sys = &lily_msgs[0].content;
    assert!(sys.contains("Panel grouping (reading order): Panel 1: B001, B002; Panel 2: B003"));
    assert!(sys.contains("Off-bubble sound effects or scene text keys: B001"));
    assert!(sys.contains("[Chapter recurring terms]\n蒼穹石 → Lam Khung Thạch"));
    assert!(sys.contains("[Hard Constraint] Names, terms and forms of address:\nA xưng tớ - cậu"));

    let big_page = Page::new(
        vec![("1".into(), "あ".repeat(1200))],
        vec![("1".into(), "a".repeat(1200))],
    );
    let big_history = vec![big_page.clone(), big_page.clone(), big_page.clone(), big_page];
    let capped = prompt_for(
        &[("1".into(), "テスト".into())],
        &big_history,
        PromptStyle::Lilyzono,
        "",
        &[],
        &[],
        &[],
        None,
        2600,
    );
    assert_eq!(capped.len(), 4);

    let koharu_sys = system_for(
        PromptStyle::Koharu,
        "Giu nguyen ten",
        &[("星".into(), "Sao".into())],
        &[],
        &[],
    );
    assert!(koharu_sys.starts_with(SYSTEM_KOHARU));
    assert!(koharu_sys.contains("- 星 -> Sao"));
}

#[test]
fn validator_catches_all_failure_modes() {
    let source = vec![
        ("B001".into(), "行くぞ".into()),
        ("B002".into(), "蒼穹石だ".into()),
    ];
    let gloss = vec![("蒼穹石".into(), "Lam Khung Thạch".into())];

    let fenced = "```json\n{\"B001\": \"Đi thôi\", \"B002\": \"Là Lam Khung Thạch đấy\"}\n```";
    let ok = validate_translation(fenced, &source, None, None, &gloss, true);
    assert!(ok.ok);
    assert_eq!(ok.glossary_hits, 1);
    assert_eq!(ok.glossary_total, 1);
    assert!(ok.warnings.contains(&"wrapped_in_markdown_fence".to_owned()));

    let dup = r#"{"B001": "A", "B001": "B", "B002": "C"}"#;
    assert!(!validate_translation(dup, &source, None, None, &[], true).ok);

    let kana = r#"{"B001": "Đi thôi ぞ", "B002": "Lam Khung Thạch"}"#;
    let kana_res = validate_translation(kana, &source, None, None, &[], true);
    assert!(!kana_res.ok && !kana_res.kana_free);

    let cjk = r#"{"B001": "Đi thôi 行く", "B002": "Lam Khung Thạch"}"#;
    let cjk_res = validate_translation(cjk, &source, None, None, &[], true);
    assert!(!cjk_res.ok && !cjk_res.cjk_free);

    let prev_src = vec![
        ("B001".into(), "おはよう".into()),
        ("B002".into(), "寒いね".into()),
    ];
    let prev_tr = vec![
        ("B001".into(), "Chào buổi sáng".into()),
        ("B002".into(), "Lạnh quá nhỉ".into()),
    ];
    let echoed = r#"{"B001": "Chào buổi sáng", "B002": "Lạnh quá nhỉ"}"#;
    let echo_res = validate_translation(echoed, &source, Some(&prev_src), Some(&prev_tr), &[], true);
    assert!(!echo_res.ok && !echo_res.echo_free);

    let loop_chars = r#"{"B001": "aaaaaaaaaaaaaaa", "B002": "Lam Khung Thạch"}"#;
    let loop_res = validate_translation(loop_chars, &source, None, None, &[], true);
    assert!(!loop_res.ok && !loop_res.repetition_free);

    let loop_words = r#"{"B001": "đi thôi đi thôi đi thôi đi thôi", "B002": "Lam Khung Thạch"}"#;
    let loop_words_res = validate_translation(loop_words, &source, None, None, &[], true);
    assert!(!loop_words_res.ok && !loop_words_res.repetition_free);
}

#[test]
fn evaluate_scenes_works_in_both_styles() {
    let scenes = vec![Scene {
        id: "mock-scene".into(),
        guide: "Xưng tớ - cậu".into(),
        glossary: vec![("蒼穹石".into(), "Lam Khung Thạch".into())],
        pages: vec![
            Page {
                ja: vec![("1".into(), "蒼穹石だ".into()), ("2".into(), "ドン".into())],
                vi: vec![
                    ("1".into(), "Là Lam Khung Thạch".into()),
                    ("2".into(), "RẦM".into()),
                ],
                sfx_keys: vec!["2".into()],
                panels: Vec::new(),
            },
            Page::new(
                vec![("1".into(), "すごいな".into())],
                vec![("1".into(), "Tuyệt thật đấy".into())],
            ),
        ],
    }];

    let report_k = evaluate_scenes(&scenes, PromptStyle::Koharu, |msgs| {
        let user_obj: serde_json::Value = serde_json::from_str(&msgs.last().unwrap().content).unwrap();
        if user_obj.get("1").and_then(|v| v.as_str()) == Some("蒼穹石だ") {
            Ok(json_object(&remap_keys(&scenes[0].pages[0].vi, &["1".into(), "2".into()]).unwrap()))
        } else {
            Ok(json_object(&scenes[0].pages[1].vi))
        }
    })
    .unwrap();
    assert_eq!(report_k.valid_pages, 2);
    assert_eq!(report_k.strict_pass_pages, 2);
    assert_eq!(report_k.glossary_hits, 1);
    assert_eq!(report_k.exact_reference_matches, 3);

    let report_l = evaluate_scenes(&scenes, PromptStyle::Lilyzono, |msgs| {
        let user_obj: serde_json::Value = serde_json::from_str(&msgs.last().unwrap().content).unwrap();
        assert!(user_obj.get("B001").is_some());
        if user_obj.get("B001").and_then(|v| v.as_str()) == Some("蒼穹石だ") {
            Ok(json_object(&[
                ("B001".into(), "Là Lam Khung Thạch".into()),
                ("B002".into(), "RẦM".into()),
            ]))
        } else {
            Ok(json_object(&[("B001".into(), "Tuyệt thật đấy".into())]))
        }
    })
    .unwrap();
    assert_eq!(report_l.valid_pages, 2);
    assert_eq!(report_l.strict_pass_pages, 2);

    let md = format_markdown_summary("mock-model", &[&report_k, &report_l]);
    assert!(md.contains("| koharu | 2/2 | 2/2 |"));
    assert!(md.contains("| lilyzono | 2/2 | 2/2 |"));
}

#[test]
fn lzp_import_and_dpo_diff_work() {
    let dir = TempDir::new();
    let draft = dir.path().join("draft.lzp");
    let proof = dir.path().join("proof.lzp");

    write_lzp(
        &draft,
        serde_json::json!([
            {
                "name": "001.png",
                "entries": [
                    {"ja": "行くぞ", "translation": "Tôi đi đây", "kind": "dialogue", "panel": {"left": 0.0, "top": 0.0, "right": 0.5, "bottom": 0.5}},
                    {"ja": "ドン", "translation": "Đoàng", "kind": "free_text", "panel": {"left": 0.5, "top": 0.5, "right": 1.0, "bottom": 1.0}}
                ]
            },
            {
                "name": "002.png",
                "entries": [{"ja": "わかった", "translation": "Hiểu rồi", "kind": "dialogue"}]
            }
        ]),
    );
    write_lzp(
        &proof,
        serde_json::json!([
            {
                "name": "001.png",
                "entries": [
                    {"ja": "行くぞ", "translation": "Đi thôi nào", "kind": "dialogue", "panel": {"left": 0.0, "top": 0.0, "right": 0.5, "bottom": 0.5}},
                    {"ja": "ドン", "translation": "RẦM", "kind": "free_text", "panel": {"left": 0.5, "top": 0.5, "right": 1.0, "bottom": 1.0}}
                ]
            },
            {
                "name": "002.png",
                "entries": [{"ja": "わかった", "translation": "Hiểu rồi", "kind": "dialogue"}]
            }
        ]),
    );

    let scene = lzp_to_scene(&proof, Some("lzp-test"), "Xưng tớ - cậu", &[], false).unwrap();
    assert_eq!(scene.id, "lzp-test");
    assert_eq!(scene.pages[0].sfx, vec![1]);
    assert_eq!(scene.pages[0].panels, vec![vec![0], vec![1]]);
    assert_eq!(scene.pages[0].vi, vec!["Đi thôi nào", "RẦM"]);

    let dpo = extract_dpo_pairs(&draft, &proof, PromptStyle::Lilyzono, "", &[]).unwrap();
    assert_eq!(dpo.len(), 1);
    assert_eq!(dpo[0].chosen, r#"{"B001":"Đi thôi nào","B002":"RẦM"}"#);
    assert_eq!(dpo[0].rejected, r#"{"B001":"Tôi đi đây","B002":"Đoàng"}"#);
}

#[test]
fn corpus_distill_and_gguf_commands_work() {
    assert!(is_clean_pair("おはよう", "Chào buổi sáng"));
    assert!(!is_clean_pair("おはよう", "Chào おはよう"));
    assert!(!is_clean_pair("おはよう", "你好"));
    assert!(!is_clean_pair("12345", "12345"));

    let pairs: Vec<(String, String)> = (0..5)
        .map(|i| (format!("テスト{i}"), format!("Thử nghiệm {i}")))
        .collect();
    let scenes = group_pairs_into_scenes(&pairs, "corpus", 2, 2, &HashSet::new()).unwrap();
    assert_eq!(scenes.len(), 2);
    assert_eq!(scenes[0].pages.len(), 2);
    assert_eq!(scenes[1].pages[0].ja, vec!["テスト4"]);

    let mut gloss = serde_json::Map::new();
    gloss.insert("聖紋".into(), serde_json::Value::String("Thánh Ấn".into()));
    let raw_scene = RawScene {
        id: "raw-1".into(),
        guide: "Xưng tớ - cậu".into(),
        glossary: gloss,
        pages: vec![
            RawPage {
                ja: vec!["聖紋が光った".into()],
                sfx: Vec::new(),
                panels: Vec::new(),
            },
            RawPage {
                ja: vec!["すごいな".into()],
                sfx: Vec::new(),
                panels: Vec::new(),
            },
        ],
    };
    let mut calls = 0usize;
    let distilled = distill_scene(&raw_scene, PromptStyle::Lilyzono, Duration::ZERO, |msgs| {
        calls += 1;
        let payload: serde_json::Value = serde_json::from_str(&msgs.last().unwrap().content).unwrap();
        if payload["B001"] == "聖紋が光った" {
            Ok(json_object(&[("B001".into(), "Thánh Ấn phát sáng rồi".into())]))
        } else if calls == 2 {
            Ok(json_object(&[("B001".into(), "Tuyệt quá な".into())]))
        } else {
            Ok(json_object(&[("B001".into(), "Tuyệt quá đi".into())]))
        }
    })
    .unwrap();
    assert_eq!(calls, 3);
    assert_eq!(distilled.pages[1].vi, vec!["Tuyệt quá đi"]);

    let cmds = build_gguf_commands(
        Path::new("runs/merged"),
        Path::new("runs/gguf"),
        "Hy-MT3-7B-Manga-Ja-Vi",
        Path::new("llama.cpp"),
        &["Q4_K_M".into(), "Q8_0".into()],
    );
    assert_eq!(cmds.len(), 3);
    assert!(cmds[0].1[0].ends_with("convert_hf_to_gguf.py"));
    assert_eq!(cmds[1].1[2], "Q4_K_M");
    assert_eq!(cmds[2].1[2], "Q8_0");
}

#[test]
fn notebooks_docs_and_integrations_are_valid() {
    let root = repo_root();
    for nb_name in ["01_train_hymt3_kaggle.ipynb", "02_dpo_refine_kaggle.ipynb"] {
        let content = std::fs::read_to_string(root.join("notebooks").join(nb_name)).unwrap();
        let val: serde_json::Value = serde_json::from_str(&content).unwrap();
        assert_eq!(val["nbformat"], 4);
        assert!(!val["cells"].as_array().unwrap().is_empty());
    }
    assert!(root.join("docs/koharu-lilyzono-contract.md").exists());
    assert!(root.join("integrations/koharu_catalog_entry.rs").exists());
    assert!(root.join("integrations/lilyzono_browser_model.ts").exists());
    assert!(root.join("integrations/MODEL_CARD_TEMPLATE.md").exists());
}
