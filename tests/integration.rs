use std::collections::HashSet;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use zip::ZipWriter;
use zip::write::SimpleFileOptions;

use manga_ja_vi::corpus::{group_pairs_into_scenes, is_clean_pair};
use manga_ja_vi::data::{
    Page, PageChecks, Scene, json_object, koharu_keys, lilyzono_keys, load_sfx_lexicon,
    read_corpus,
};
use manga_ja_vi::distill::{RawPage, RawScene, distill_scene_with_options};
use manga_ja_vi::eval::{evaluate_scenes, evaluate_scenes_concurrent, format_markdown_summary};
use manga_ja_vi::gguf::build_gguf_commands;
use manga_ja_vi::lzp::{extract_dpo_pairs, lzp_to_scene};
use manga_ja_vi::prompt::{
    HISTORY_CHARS_LILYZONO, HISTORY_PAGES_KOHARU, PromptStyle, SYSTEM_KOHARU, prompt_for,
    system_for,
};
use manga_ja_vi::sft::{SftStyle, export_sft_examples, write_sft_jsonl};
use manga_ja_vi::validate::{validate_translation, validate_translation_with_checks};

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
fn sfx_lexicon_and_all_corpora_are_disjoint_and_valid() {
    let root = repo_root();
    let lex = load_sfx_lexicon(&root.join("data/sfx_lexicon.json")).unwrap();
    assert!(lex.entries.len() >= 100);
    assert!(lex.romaji_blacklist.iter().any(|s| s == "ko-on"));

    let (base_train, base_eval) = read_corpus(
        &[&root.join("data/train.jsonl")],
        &[&root.join("data/eval.jsonl")],
    )
    .unwrap();
    assert_eq!(base_train.len(), 10);
    assert_eq!(base_eval.len(), 4);

    let (train, eval_set) = read_corpus(
        &[
            &root.join("data/train.jsonl"),
            &root.join("data/train_extended.jsonl"),
            &root.join("data/train_vietnamese_mastery.jsonl"),
        ],
        &[
            &root.join("data/eval.jsonl"),
            &root.join("data/eval_extended.jsonl"),
        ],
    )
    .unwrap();
    assert_eq!(train.len(), 60);
    assert_eq!(eval_set.len(), 16);

    let mut total_cues = 0usize;
    let mut total_hits = 0usize;
    for scene in train.iter().chain(eval_set.iter()) {
        for page in &scene.pages {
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
            assert!(check.ok, "{}: {:?}", scene.id, check.errors);
            assert!(check.warnings.is_empty(), "{}: {:?}", scene.id, check.warnings);
            assert!(check.romaji_sfx_free);
            assert!(check.translationese_free);
            assert!(check.conciseness_ok);
            total_cues += check.cue_total;
            total_hits += check.cue_hits;
        }
    }
    assert!(total_cues > 0);
    assert_eq!(total_hits, total_cues);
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

    let mut page2 = Page::new(
        vec![
            ("1".into(), "ドン".into()),
            ("2".into(), "行くぞ".into()),
            ("3".into(), "待て".into()),
        ],
        vec![
            ("1".into(), "RẦM".into()),
            ("2".into(), "Đi thôi".into()),
            ("3".into(), "Đợi đã".into()),
        ],
    );
    page2.sfx_keys = vec!["1".into()];
    page2.panels = vec![vec!["1".into(), "2".into()], vec!["3".into()]];

    let page1 = Page::new(
        vec![("1".into(), "あ".into()), ("2".into(), "い".into())],
        vec![("1".into(), "A".into()), ("2".into(), "B".into())],
    );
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
fn validator_catches_structural_and_vietnamese_quality_issues() {
    let source = vec![
        ("B001".into(), "ゴーン".into()),
        ("B002".into(), "蒼穹石だ".into()),
    ];
    let gloss = vec![("蒼穹石".into(), "Lam Khung Thạch".into())];
    let checks = PageChecks {
        must_contain_any: vec![vec!["BOONG".into(), "Lam Khung Thạch".into()]],
        must_not_contain: vec!["Ko-on".into()],
    };

    let fenced = "```json\n{\"B001\": \"BOONG\", \"B002\": \"Là Lam Khung Thạch đấy\"}\n```";
    let ok = validate_translation_with_checks(
        fenced,
        &source,
        None,
        None,
        &gloss,
        Some(&checks),
        true,
        false,
    );
    assert!(ok.ok);
    assert_eq!(ok.glossary_hits, 1);
    assert_eq!(ok.cue_hits, 2);
    assert_eq!(ok.cue_total, 2);

    // Romaji SFX detection
    let romaji = r#"{"B001": "Ko-on", "B002": "Lam Khung Thạch"}"#;
    let romaji_res = validate_translation_with_checks(
        romaji,
        &source,
        None,
        None,
        &gloss,
        Some(&checks),
        true,
        true,
    );
    assert!(!romaji_res.ok);
    assert!(!romaji_res.romaji_sfx_free);

    // Vietnamese translationese / unaccented ASCII detection
    let calque = r#"{"B001": "BOONG", "B002": "Ban co on khong ha"}"#;
    let calque_res = validate_translation_with_checks(
        calque,
        &source,
        None,
        None,
        &[],
        None,
        true,
        true,
    );
    assert!(!calque_res.ok);
    assert!(!calque_res.translationese_free);

    // Structural failures: duplicate key, kana, CJK Han, echo, repetition
    let dup = r#"{"B001": "A", "B001": "B", "B002": "C"}"#;
    assert!(!validate_translation(dup, &source, None, None, &[], true).ok);

    let kana = r#"{"B001": "BOONG ぞ", "B002": "Lam Khung Thạch"}"#;
    assert!(!validate_translation(kana, &source, None, None, &[], true).kana_free);

    let cjk = r#"{"B001": "BOONG 行く", "B002": "Lam Khung Thạch"}"#;
    assert!(!validate_translation(cjk, &source, None, None, &[], true).cjk_free);

    let prev_src = vec![("B001".into(), "おはよう".into()), ("B002".into(), "寒いね".into())];
    let prev_tr = vec![("B001".into(), "Chào buổi sáng".into()), ("B002".into(), "Lạnh quá nhỉ".into())];
    let echoed = r#"{"B001": "Chào buổi sáng", "B002": "Lạnh quá nhỉ"}"#;
    assert!(
        !validate_translation(echoed, &source, Some(&prev_src), Some(&prev_tr), &[], true).echo_free
    );

    let loop_words = r#"{"B001": "đi thôi đi thôi đi thôi đi thôi", "B002": "Lam Khung Thạch"}"#;
    assert!(!validate_translation(loop_words, &source, None, None, &[], true).repetition_free);
}

#[test]
fn export_sft_produces_dual_formats_and_cold_start_turns() {
    let root = repo_root();
    let (train, _) = read_corpus(&[&root.join("data/train.jsonl")], &[]).unwrap();
    let examples = export_sft_examples(&train, SftStyle::Mixed, 0.25, 0.2, 4126).unwrap();

    // At least 30 pages * 2 styles = 60 turns + cold-start turns
    assert!(examples.len() > 60);
    assert!(examples.iter().any(|e| e.style == "koharu"));
    assert!(examples.iter().any(|e| e.style == "koharu-pretty"));
    assert!(examples.iter().any(|e| e.style == "lilyzono"));
    assert!(examples.iter().any(|e| e.style.ends_with("-cold")));

    for ex in &examples {
        assert_eq!(ex.messages.first().unwrap().role, "system");
        assert_eq!(ex.messages.last().unwrap().role, "assistant");
        if ex.style.starts_with("koharu-pretty") {
            assert!(ex.messages.last().unwrap().content.contains("\n  \""));
        }
    }

    let dir = TempDir::new();
    let out_path = dir.path().join("sft_train.jsonl");
    write_sft_jsonl(&examples, &out_path).unwrap();
    let lines: Vec<String> = std::fs::read_to_string(&out_path)
        .unwrap()
        .lines()
        .map(ToOwned::to_owned)
        .collect();
    assert_eq!(lines.len(), examples.len());
}

#[test]
fn evaluate_scenes_sequential_and_concurrent_match() {
    let mut p1 = Page::new(
        vec![("1".into(), "蒼穹石だ".into()), ("2".into(), "ドン".into())],
        vec![("1".into(), "Là Lam Khung Thạch".into()), ("2".into(), "RẦM".into())],
    );
    p1.sfx_keys = vec!["2".into()];
    p1.checks = PageChecks {
        must_contain_any: vec![vec!["Lam Khung Thạch".into()]],
        must_not_contain: vec!["Don".into()],
    };

    let scenes = vec![
        Scene {
            id: "mock-scene-1".into(),
            guide: "Xưng tớ - cậu".into(),
            glossary: vec![("蒼穹石".into(), "Lam Khung Thạch".into())],
            pages: vec![
                p1,
                Page::new(vec![("1".into(), "すごいな".into())], vec![("1".into(), "Tuyệt thật đấy".into())]),
            ],
        },
        Scene {
            id: "mock-scene-2".into(),
            guide: String::new(),
            glossary: Vec::new(),
            pages: vec![Page::new(vec![("1".into(), "おはよう".into())], vec![("1".into(), "Chào buổi sáng".into())])],
        },
    ];

    let mock_l = |msgs: &[manga_ja_vi::prompt::Message]| -> anyhow::Result<String> {
        let user_obj: serde_json::Value = serde_json::from_str(&msgs.last().unwrap().content).unwrap();
        if user_obj.get("B001").and_then(|v| v.as_str()) == Some("蒼穹石だ") {
            Ok(json_object(&[
                ("B001".into(), "Là Lam Khung Thạch".into()),
                ("B002".into(), "RẦM".into()),
            ]))
        } else if user_obj.get("B001").and_then(|v| v.as_str()) == Some("すごいな") {
            Ok(json_object(&[("B001".into(), "Tuyệt thật đấy".into())]))
        } else {
            Ok(json_object(&[("B001".into(), "Chào buổi sáng".into())]))
        }
    };

    let seq = evaluate_scenes(&scenes, PromptStyle::Lilyzono, mock_l).unwrap();
    let par = evaluate_scenes_concurrent(&scenes, PromptStyle::Lilyzono, 2, &mock_l).unwrap();
    assert_eq!(seq.valid_pages, 3);
    assert_eq!(par.valid_pages, 3);
    assert_eq!(seq.cue_hits, 2);
    assert_eq!(par.cue_hits, 2);
    assert_eq!(
        seq.results.iter().map(|r| &r.scene).collect::<Vec<_>>(),
        par.results.iter().map(|r| &r.scene).collect::<Vec<_>>()
    );

    let md = format_markdown_summary("mock-model", &[&par]);
    assert!(md.contains("Romaji-Free"));
    assert!(md.contains("| lilyzono | 3/3 | 3/3 |"));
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
fn corpus_distill_retry_feedback_and_gguf_commands_work() {
    assert!(is_clean_pair("おはよう", "Chào buổi sáng"));
    assert!(!is_clean_pair("おはよう", "Chào おはよう"));
    assert!(!is_clean_pair("おはよう", "你好"));
    assert!(!is_clean_pair("12345", "12345"));

    let pairs: Vec<(String, String)> = (0..5)
        .map(|i| (format!("テスト{i}"), format!("Thử nghiệm {i}")))
        .collect();
    let scenes = group_pairs_into_scenes(&pairs, "corpus", 2, 2, &HashSet::new()).unwrap();
    assert_eq!(scenes.len(), 2);

    let lex = load_sfx_lexicon(&repo_root().join("data/sfx_lexicon.json")).unwrap();
    let mut gloss = serde_json::Map::new();
    gloss.insert("聖紋".into(), serde_json::Value::String("Thánh Ấn".into()));
    let raw_scene = RawScene {
        id: "raw-1".into(),
        guide: "Xưng tớ - cậu".into(),
        glossary: gloss,
        pages: vec![
            RawPage {
                ja: vec!["聖紋が光った".into(), "ゴーン".into()],
                sfx: vec![1],
                panels: Vec::new(),
            },
        ],
    };
    let mut calls = 0usize;
    let distilled = distill_scene_with_options(
        &raw_scene,
        PromptStyle::Lilyzono,
        Duration::ZERO,
        Some(&lex),
        true,
        |msgs| {
            calls += 1;
            assert!(msgs[0].content.contains("[Vietnamese Localization Guidelines]"));
            assert!(msgs[0].content.contains("ゴーン -> BOONG"));
            if calls == 1 {
                // Attempt 1 leaks romaji SFX "Ko-on" -> rejected by strict_vi
                Ok(json_object(&[
                    ("B001".into(), "Thánh Ấn phát sáng rồi".into()),
                    ("B002".into(), "Ko-on".into()),
                ]))
            } else {
                // Attempt 2 must include Retry Correction feedback
                assert!(msgs[0].content.contains("[Retry Correction]"));
                Ok(json_object(&[
                    ("B001".into(), "Thánh Ấn phát sáng rồi".into()),
                    ("B002".into(), "BOONG".into()),
                ]))
            }
        },
    )
    .unwrap();
    assert_eq!(calls, 2);
    assert_eq!(distilled.pages[0].vi, vec!["Thánh Ấn phát sáng rồi", "BOONG"]);

    let cmds = build_gguf_commands(
        Path::new("runs/merged"),
        Path::new("runs/gguf"),
        "Hy-MT3-7B-Manga-Ja-Vi",
        Path::new("llama.cpp"),
        &["Q4_K_M".into(), "Q8_0".into()],
    );
    assert_eq!(cmds.len(), 3);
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
    assert!(root.join("docs/vietnamese-translation-guide.md").exists());
    assert!(root.join("integrations/koharu_catalog_entry.rs").exists());
    assert!(root.join("integrations/lilyzono_browser_model.ts").exists());
    assert!(root.join("integrations/MODEL_CARD_TEMPLATE.md").exists());
}
