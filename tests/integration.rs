use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use zip::ZipWriter;
use zip::write::SimpleFileOptions;

use manga_ja_vi::corpus::{group_pairs_into_scenes, is_clean_pair};
use manga_ja_vi::data::{
    Page, PageChecks, Scene, json_object, koharu_keys, lilyzono_keys, load_sfx_lexicon,
    read_corpus,
};
use manga_ja_vi::distill::{RawPage, RawScene, distill_scene_with_options};
use manga_ja_vi::dpo::{DpoExportOptions, export_synthetic_dpo_pairs, write_dpo_jsonl};
use manga_ja_vi::eval::{evaluate_scenes, evaluate_scenes_concurrent, format_markdown_summary};
use manga_ja_vi::gguf::build_gguf_commands;
use manga_ja_vi::http::HttpClient;
use manga_ja_vi::lzp::{extract_dpo_pairs, lzp_to_scene};
use manga_ja_vi::opus::{OpusMineOptions, mine_opus_moses_zip};
use manga_ja_vi::prompt::{
    HISTORY_CHARS_LILYZONO, HISTORY_PAGES_KOHARU, PromptStyle, SYSTEM_KOHARU, prompt_for,
    system_for,
};
use manga_ja_vi::pronouns::{
    PronounRegister, check_pronoun_drift, classify_vi_registers, detect_ja_pronoun_cues,
    format_ja_pronoun_cues, summarize_pronoun_lock,
};
use manga_ja_vi::sft::{SftExportOptions, SftStyle, export_sft_examples, export_sft_examples_with_options, write_sft_jsonl};
use manga_ja_vi::validate::{
    clean_vi_translation, has_page_cross_bubble_repetition, has_repetition_loop,
    has_repetition_loop_for_source, repair_vi_translation, validate_translation,
    validate_translation_full, validate_translation_with_checks,
};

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
fn sfx_lexicon_and_all_110_train_25_eval_corpora_are_valid() {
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
            &root.join("data/train_pronoun_complex.jsonl"),
            &root.join("data/train_jvr_v2_mastery.jsonl"),
        ],
        &[
            &root.join("data/eval.jsonl"),
            &root.join("data/eval_extended.jsonl"),
        ],
    )
    .unwrap();
    assert_eq!(train.len(), 110);
    assert_eq!(eval_set.len(), 25);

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
fn pronoun_engine_registers_cues_and_drift_detection_work() {
    // Word-boundary safety: "bánh", "tại", "xem", "cố" must not false-match pronouns.
    let neutral = classify_vi_registers(&["Bánh mì tại tiệm rất ngon, cố lên nhé."]);
    assert_eq!(neutral, vec![PronounRegister::Neutral]);

    assert!(classify_vi_registers(&["Tớ đưa cậu cuốn vở này."]).contains(&PronounRegister::ToCau));
    assert!(classify_vi_registers(&["Mày dám đụng vào tao à!"]).contains(&PronounRegister::TaoMay));
    assert!(classify_vi_registers(&["Anh ơi, em làm xong rồi ạ."]).contains(&PronounRegister::AnhEm));
    assert!(classify_vi_registers(&["Chị ơi, em lau chỗ này nhé."]).contains(&PronounRegister::ChiEm));
    assert!(classify_vi_registers(&["Mẹ ơi, con làm rơi chìa khóa rồi."]).contains(&PronounRegister::ConChaMe));
    assert!(classify_vi_registers(&["Ông ơi, cháu pha trà xong rồi ạ."]).contains(&PronounRegister::ChauOngBa));
    assert!(classify_vi_registers(&["Tâu bệ hạ, thần xin tuân lệnh."]).contains(&PronounRegister::ThanBeHa));
    assert!(classify_vi_registers(&["Tại hạ đa tạ các hạ đã chỉ điểm."]).contains(&PronounRegister::TaiHaCacHa));

    let cues = detect_ja_pronoun_cues(&["お姉ちゃん、そっちは痛かった？", "わしは知らんぞ"]);
    assert!(cues.contains(&"お姉ちゃん"));
    assert!(cues.contains(&"そっち"));
    assert!(cues.contains(&"わし"));

    // Reproduce eval-hospital baseline bug: page 1-2 established Chị-Em, page 3 drifted to literal "bên đó"
    let prev_pages = vec![
        vec![
            "Chị ơi, ở đây với em đến lúc tiêm xong nhé.".to_owned(),
            "Ừ. Chị sẽ nắm tay em đến lúc xong.".to_owned(),
        ],
    ];
    let lock = summarize_pronoun_lock(&[prev_pages[0].as_slice()]).unwrap();
    assert!(lock.contains("chị – em"));

    let drift = check_pronoun_drift(
        &[prev_pages[0].as_slice()],
        &["Đau à, chẳng lẽ là bên đó hả?".to_owned()],
        &["痛かったの、もしかしてそっち？".to_owned()],
    );
    assert!(drift.is_some(), "expected pronoun_drift on literal 'bên đó'");

    let good_res = validate_translation_full(
        r#"{"1":"Hay là người đau lại là chị?"}"#,
        &[("1".into(), "痛かったの、もしかしてそっち？".into())],
        None,
        None,
        Some(&prev_pages),
        &[],
        None,
        true,
        true,
    );
    assert!(good_res.ok);
    assert!(good_res.pronoun_consistent);

    let bad_res = validate_translation_full(
        r#"{"1":"Đau à, chẳng lẽ là bên đó hả?"}"#,
        &[("1".into(), "痛かったの、もしかしてそっち？".into())],
        None,
        None,
        Some(&prev_pages),
        &[],
        None,
        true,
        true,
    );
    assert!(!bad_res.ok);
    assert!(!bad_res.pronoun_consistent);
}

#[test]
fn http_client_reuses_keep_alive_socket_for_content_length_and_chunked() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let server_handle = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(stream.try_clone().unwrap());

        // Request 1: reply with Content-Length
        let mut req1_len = 0usize;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            if line == "\r\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':')
                && k.eq_ignore_ascii_case("content-length")
            {
                req1_len = v.trim().parse().unwrap();
            }
        }
        let mut body1 = vec![0u8; req1_len];
        reader.read_exact(&mut body1).unwrap();
        let resp1 = b"{\"choices\":[{\"message\":{\"content\":\"ok-1\"}}]}";
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
            resp1.len()
        )
        .unwrap();
        stream.write_all(resp1).unwrap();
        stream.flush().unwrap();

        // Request 2 on the SAME socket: reply with Transfer-Encoding: chunked
        let mut req2_len = 0usize;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            if line == "\r\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':')
                && k.eq_ignore_ascii_case("content-length")
            {
                req2_len = v.trim().parse().unwrap();
            }
        }
        let mut body2 = vec![0u8; req2_len];
        reader.read_exact(&mut body2).unwrap();
        let chunk = b"{\"choices\":[{\"message\":{\"content\":\"ok-2\"}}]}";
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n",
            chunk.len()
        )
        .unwrap();
        stream.write_all(chunk).unwrap();
        stream.write_all(b"\r\n0\r\n\r\n").unwrap();
        stream.flush().unwrap();
    });

    let url = format!("http://{addr}/v1/chat/completions");
    let mut client = HttpClient::new(5);
    let (s1, b1) = client.post_json(&url, None, b"{\"n\":1}").unwrap();
    let (s2, b2) = client.post_json(&url, None, b"{\"n\":2}").unwrap();
    assert_eq!(s1, 200);
    assert_eq!(s2, 200);
    assert!(b1.contains("ok-1"));
    assert!(b2.contains("ok-2"));
    server_handle.join().unwrap();
}

#[test]
fn opus_moses_zip_mining_cleans_and_balances_pronoun_registers() {
    let dir = TempDir::new();
    let zip_path = dir.path().join("mock-opus.zip");

    let ja_lines = [
        "- <i>お姉ちゃん、大丈夫？</i>",
        "うん、平気だよ。",
        "♪ テストの歌",
        "てめえ、何見てんだよ！",
        "うるせえ、黙れ！",
        "おはよう！",
        "すごいな！",
    ]
    .join("\n");
    let vi_lines = [
        "- <i>Chị ơi, chị ổn không ạ?</i>",
        "Ừ, chị không sao đâu em.",
        "♪ Bài hát thử nghiệm",
        "Mày nhìn cái quái gì thế hả!",
        "Im đi, tao không muốn nghe!",
        "Chào buổi sáng nhé!",
        "Tuyệt vời quá!",
    ]
    .join("\n");

    let file = File::create(&zip_path).unwrap();
    let mut writer = ZipWriter::new(file);
    writer.start_file("Mock.ja-vi.ja", SimpleFileOptions::default()).unwrap();
    writer.write_all(ja_lines.as_bytes()).unwrap();
    writer.start_file("Mock.ja-vi.vi", SimpleFileOptions::default()).unwrap();
    writer.write_all(vi_lines.as_bytes()).unwrap();
    writer.finish().unwrap();

    let report = mine_opus_moses_zip(
        &zip_path,
        &OpusMineOptions {
            prefix: "mock".into(),
            bubbles_per_page: 2,
            pages_per_scene: 1,
            max_scenes: 10,
            max_per_register: 5,
            infer_guide: true,
            existing_pages: HashSet::new(),
        },
    )
    .unwrap();

    assert_eq!(report.total_lines, 7);
    assert_eq!(report.clean_pairs, 6); // ♪ music line skipped, 6 dialogue lines kept
    assert!(report.scenes.iter().any(|s| s.id.contains("chi-em") && s.guide.contains("chị – em")));
    assert!(report.scenes.iter().any(|s| s.id.contains("tao-may") && s.guide.contains("tao – mày")));
}

#[test]
fn rust_and_python_prompt_parity() {
    let Ok(py_check) = Command::new("python").arg("--version").output() else {
        return;
    };
    if !py_check.status.success() {
        return;
    }
    let root = repo_root();
    let py_script = r#"
import json
from manga_data import Page, prompt_for
p1 = Page({"1": "お姉ちゃん、どこ？"}, {"1": "Chị ơi, chị đâu rồi?"})
p2 = Page({"1": "ドン", "2": "ここだよ"}, {"1": "RẦM", "2": "Chị ở đây nè"}, sfx_keys=("1",), panels=(("1",), ("2",)))
print(json.dumps({
    "koharu": prompt_for(p2.ja, [p1], style="koharu", guide="Giữ xưng hô chị - em", glossary={"星": "Sao"}),
    "lilyzono": prompt_for(p2.ja, [p1], style="lilyzono", guide="Giữ xưng hô chị - em", glossary={"星": "Sao"}, sfx_keys=p2.sfx_keys, panels=p2.panels),
}, ensure_ascii=False))
"#;
    let out = Command::new("python")
        .current_dir(&root)
        .args(["-c", py_script])
        .output()
        .unwrap();
    assert!(out.status.success(), "python failed: {}", String::from_utf8_lossy(&out.stderr));
    let py_val: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();

    let p1 = Page::new(
        vec![("1".into(), "お姉ちゃん、どこ？".into())],
        vec![("1".into(), "Chị ơi, chị đâu rồi?".into())],
    );
    let mut p2 = Page::new(
        vec![("1".into(), "ドン".into()), ("2".into(), "ここだよ".into())],
        vec![("1".into(), "RẦM".into()), ("2".into(), "Chị ở đây nè".into())],
    );
    p2.sfx_keys = vec!["1".into()];
    p2.panels = vec![vec!["1".into()], vec!["2".into()]];

    let rust_k = prompt_for(
        &p2.ja,
        &[p1.clone()],
        PromptStyle::Koharu,
        "Giữ xưng hô chị - em",
        &[("星".into(), "Sao".into())],
        &[],
        &[],
        None,
        HISTORY_CHARS_LILYZONO,
    );
    let rust_l = prompt_for(
        &p2.ja,
        &[p1],
        PromptStyle::Lilyzono,
        "Giữ xưng hô chị - em",
        &[("星".into(), "Sao".into())],
        &p2.sfx_keys,
        &p2.panels,
        None,
        HISTORY_CHARS_LILYZONO,
    );
    assert_eq!(serde_json::to_value(rust_k).unwrap(), py_val["koharu"]);
    assert_eq!(serde_json::to_value(rust_l).unwrap(), py_val["lilyzono"]);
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
    assert!(!romaji_res.ok && !romaji_res.romaji_sfx_free);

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
    assert!(!calque_res.ok && !calque_res.translationese_free);

    let dup = r#"{"B001": "A", "B001": "B", "B002": "C"}"#;
    assert!(!validate_translation(dup, &source, None, None, &[], true).ok);
}

#[test]
fn export_sft_produces_dual_formats_and_cold_start_turns() {
    let root = repo_root();
    let (train, _) = read_corpus(&[&root.join("data/train.jsonl")], &[]).unwrap();
    let examples = export_sft_examples(&train, SftStyle::Mixed, 0.25, 0.2, 4126).unwrap();

    assert!(examples.len() > 60);
    assert!(examples.iter().any(|e| e.style == "koharu"));
    assert!(examples.iter().any(|e| e.style == "koharu-pretty"));
    assert!(examples.iter().any(|e| e.style == "lilyzono"));
    assert!(examples.iter().any(|e| e.style.ends_with("-cold")));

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

    let md = format_markdown_summary("mock-model", &[&par]);
    assert!(md.contains("Pronoun-OK"));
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

    let dpo = extract_dpo_pairs(&draft, &proof, PromptStyle::Lilyzono, "", &[]).unwrap();
    assert_eq!(dpo.len(), 1);
    assert_eq!(dpo[0].chosen, r#"{"B001":"Đi thôi nào","B002":"RẦM"}"#);
}

#[test]
fn corpus_distill_retry_feedback_and_gguf_commands_work() {
    assert!(is_clean_pair("おはよう", "Chào buổi sáng"));
    assert!(!is_clean_pair("おはよう", "Chào おはよう"));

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
        pages: vec![RawPage {
            ja: vec!["聖紋が光った".into(), "ゴーン".into()],
            sfx: vec![1],
            panels: Vec::new(),
        }],
    };
    let mut calls = 0usize;
    let distilled = distill_scene_with_options(
        &raw_scene,
        PromptStyle::Lilyzono,
        Duration::ZERO,
        Some(&lex),
        true,
        true,
        |msgs| {
            calls += 1;
            if calls == 1 {
                Ok(json_object(&[
                    ("B001".into(), "Thánh Ấn phát sáng rồi".into()),
                    ("B002".into(), "Ko-on".into()),
                ]))
            } else {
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
    for (nb_name, min_cells) in [
        ("01_train_hymt3_kaggle.ipynb", 5usize),
        ("02_dpo_refine_kaggle.ipynb", 3usize),
        ("03_colab_pro_jvr_v3_all_in_one.ipynb", 8usize),
    ] {
        let content = std::fs::read_to_string(root.join("notebooks").join(nb_name)).unwrap();
        let val: serde_json::Value = serde_json::from_str(&content).unwrap();
        assert_eq!(val["nbformat"], 4, "{nb_name}");
        assert!(val["cells"].as_array().unwrap().len() >= min_cells, "{nb_name}");
    }
    assert!(root.join("docs/koharu-lilyzono-contract.md").exists());
    assert!(root.join("docs/vietnamese-translation-guide.md").exists());
    assert!(root.join("integrations/koharu_catalog_entry.rs").exists());
    assert!(root.join("integrations/lilyzono_browser_model.ts").exists());
    assert!(root.join("integrations/MODEL_CARD_TEMPLATE.md").exists());
}

#[test]
fn jvr_v2_anti_repetition_and_pronoun_engine_checks() {
    assert!(has_repetition_loop("Tôi tôi tôi không biết"));
    assert!(has_repetition_loop("Không, không, không thể nào"));
    assert!(has_repetition_loop("Anh ơi anh ơi anh ơi"));
    assert!(has_repetition_loop("Tôi không biết tôi không biết"));
    assert!(has_repetition_loop("Àààààà!"));
    assert!(has_repetition_loop("tôitôitôitôi"));
    assert!(has_repetition_loop("Cái gì cái gì cái gì cái gì cái gì cái gì"));

    assert!(!has_repetition_loop("Từ từ thôi!"));
    assert!(!has_repetition_loop("RÀO RÀO"));
    assert!(!has_repetition_loop("ẦM ẦM ẦM"));
    assert!(!has_repetition_loop("Đi đi!"));
    assert!(has_repetition_loop_for_source("Ha ha ha!", "ハハハ") == false);
    assert_eq!(clean_vi_translation("  \"Xin chào......\"  "), "Xin chào…");

    let cross_src = vec![
        ("B001".into(), "あ".into()),
        ("B002".into(), "い".into()),
        ("B003".into(), "う".into()),
    ];
    let cross_tr = vec![
        ("B001".into(), "Tôi không hiểu đâu".into()),
        ("B002".into(), "Tôi không hiểu đâu".into()),
        ("B003".into(), "Tôi không hiểu đâu".into()),
    ];
    assert!(has_page_cross_bubble_repetition(&cross_src, &cross_tr));

    let cues = format_ja_pronoun_cues(&[
        "お姉ちゃん、そっちは大丈夫？",
        "お前も先輩に挨拶しろ",
        "陛下のお通りだ",
    ])
    .unwrap();
    assert!(cues.contains("chị – em"));
    assert!(cues.contains("そっち/こっち"));
    assert!(cues.contains("お前"));
    assert!(cues.contains("陛下"));

    let history = vec![
        vec!["Tôi xin lỗi anh".into()],
        vec!["Tôi không biết anh".into()],
        vec!["Chị ơi đợi em!".into()],
        vec!["Em không sao đâu chị".into()],
    ];
    let history_refs: Vec<&[String]> = history.iter().map(Vec::as_slice).collect();
    let lock = summarize_pronoun_lock(&history_refs).unwrap();
    assert!(lock.contains("chị – em"), "Recent 2x weight should prefer chị – em, got {lock}");

    assert!(
        check_pronoun_drift(
            &[&history[2]],
            &["Bạn sao thế?".into()],
            &["どうした？".into()],
        )
        .is_some_and(|m| m.contains("robotic 'bạn'"))
    );
    assert!(
        check_pronoun_drift(
            &[&history[2]],
            &["Chị có người bạn thân mới ạ.".into(), "Em thích lắm chị ơi.".into()],
            &["新しい親友ができた".into(), "うれしい".into()],
        )
        .is_none()
    );
    assert!(
        check_pronoun_drift(
            &[&history[2]],
            &["Bên đó sao rồi?".into()],
            &["そっちはどう？".into()],
        )
        .is_some_and(|m| m.contains("bên đó"))
    );
}

#[test]
fn jvr_v2_5_selfname_repair_sft_lock_and_synthetic_dpo_work() {
    // 1. SelfName precision & false-positive guards
    assert!(
        classify_vi_registers(&["Mẹ ơi, hôm nay bé Hana được giải nhất vẽ tranh đấy!"])
            .contains(&PronounRegister::SelfName)
    );
    assert!(
        classify_vi_registers(&["Bé Miu cũng muốn lấy hộp bánh!"])
            .contains(&PronounRegister::SelfName)
    );
    assert!(
        !classify_vi_registers(&["Cậu bé chạy nhanh quá!", "Cô bé đó rất giỏi!"])
            .contains(&PronounRegister::SelfName)
    );

    // 2. Expanded JA cues & specialized drift detection
    let cues = detect_ja_pronoun_cues(&["お嬢様、お義兄さんが来ました", "あいつは逃げたぞ"]);
    assert!(cues.contains(&"お嬢様"));
    assert!(cues.contains(&"お義兄さん"));
    assert!(cues.contains(&"あいつ"));
    let formatted_cues = format_ja_pronoun_cues(&["お嬢様、お義兄さんが来ました", "あいつは逃げたぞ"]).unwrap();
    assert!(formatted_cues.contains("tiểu thư"));
    assert!(formatted_cues.contains("anh rể"));
    assert!(formatted_cues.contains("thằng đó"));

    assert!(
        check_pronoun_drift(
            &[&["Sư phụ ơi, con vung kiếm xong rồi ạ.".into()]],
            &["Bạn sao rồi?".into()],
            &["どうした？".into()],
        )
        .is_some_and(|m| m.contains("robotic 'bạn'"))
    );

    // 3. Hyphenated stutters & repair_vi_translation
    assert!(has_repetition_loop("đ-đ-đ-đợi đã!"));
    assert!(has_repetition_loop("k-k-k-không phải!"));
    assert!(!has_repetition_loop("Đ-Đâu phải thế!"));
    assert!(!has_repetition_loop("K-Khoan đã anh ơi!"));

    assert_eq!(repair_vi_translation("Tôi tôi tôi không biết", ""), "Tôi không biết");
    assert_eq!(repair_vi_translation("Không, không, không thể nào", ""), "Không thể nào");
    assert_eq!(repair_vi_translation("Àààààà!", ""), "Ààà!");
    assert_eq!(repair_vi_translation("tôitôitôitôi", ""), "tôi");
    assert_eq!(
        repair_vi_translation("Chị ở đây với em, chị ở đây với em", ""),
        "Chị ở đây với em"
    );
    assert_eq!(repair_vi_translation("Từ từ thôi!", ""), "Từ từ thôi!");
    assert_eq!(repair_vi_translation("Đ-Đâu phải!", ""), "Đ-Đâu phải!");
    assert_eq!(repair_vi_translation("Ha ha ha!", "ハハハ"), "Ha ha ha!");
    assert!(has_repetition_loop("Thầy ơi, kiểu kiếm hôm nay của hôm nay thế nào vậy!"));
    assert_eq!(
        repair_vi_translation("Thầy ơi, kiểu kiếm hôm nay của hôm nay thế nào vậy!", ""),
        "Thầy ơi, kiểu kiếm hôm nay thế nào vậy!"
    );

    let eng_leak_res = validate_translation_with_checks(
        r#"{"1": "Sera, the Lam Khung Thạch should be sleeping deep inside this ruin."}"#,
        &[("1".into(), "セラ、この遺跡の奥に蒼穹石が眠っているはずだ。".into())],
        None,
        None,
        &[("蒼穹石".into(), "Lam Khung Thạch".into())],
        None,
        false,
        true,
    );
    assert!(!eng_leak_res.ok && !eng_leak_res.translationese_free);

    // 4. SFT export injects [Active Pronoun Lock] & [Japanese Pronoun & Address Cues]
    let root = repo_root();
    let (train, _) = read_corpus(
        &[&root.join("data/train_jvr_v2_mastery.jsonl")],
        &[&root.join("data/eval_extended.jsonl")],
    )
    .unwrap();
    let sft_locked = export_sft_examples_with_options(
        &train,
        &SftExportOptions {
            style: SftStyle::Mixed,
            cold_start_ratio: 0.0,
            glossary_dropout: 0.0,
            pronoun_lock_ratio: 1.0,
            seed: 4126,
        },
    )
    .unwrap();
    assert!(
        sft_locked
            .iter()
            .any(|ex| ex.messages[0].content.contains("[Active Pronoun Lock]"))
    );
    assert!(
        sft_locked
            .iter()
            .any(|ex| ex.messages[0].content.contains("[Japanese Pronoun & Address Cues]"))
    );

    // 5. Synthetic DPO preference generator produces strictly validated pairs
    let pairs = export_synthetic_dpo_pairs(
        &train,
        &DpoExportOptions {
            style: SftStyle::Mixed,
            lock_pronouns: true,
            seed: 4126,
        },
    )
    .unwrap();
    assert!(pairs.len() >= 100, "expected rich synthetic DPO dataset, got {}", pairs.len());
    assert!(pairs.iter().any(|p| p.id.ends_with("-drift")));
    assert!(pairs.iter().any(|p| p.id.ends_with("-repeat")));
    assert!(pairs.iter().any(|p| p.id.ends_with("-sfx") || p.id.ends_with("-echo")));

    let dir = TempDir::new();
    let dpo_path = dir.path().join("dpo_synth.jsonl");
    write_dpo_jsonl(&pairs, &dpo_path).unwrap();
    assert_eq!(std::fs::read_to_string(&dpo_path).unwrap().lines().count(), pairs.len());

    // 6. Python synthesize_dpo_pairs + all_curated_corpus parity smoke test
    if let Ok(py_check) = Command::new("python").arg("--version").output()
        && py_check.status.success()
    {
        let py_script = r#"
from manga_data import all_curated_corpus, repair_vi_translation, synthesize_dpo_pairs
train, ev = all_curated_corpus()
assert len(train) == 110 and len(ev) == 25
assert repair_vi_translation("Xin chao......") == "Xin chao…"
assert repair_vi_translation("tôitôitôitôi") == "tôi"
pairs = synthesize_dpo_pairs(train[:5], style="mixed", lock_pronouns=True, seed=4126)
assert len(pairs) > 5 and all(p["chosen"] != p["rejected"] for p in pairs)
print("py-ok", len(train), len(ev), len(pairs))
"#;
        let out = Command::new("python")
            .current_dir(&root)
            .args(["-c", py_script])
            .output()
            .unwrap();
        assert!(out.status.success(), "python check failed: {}", String::from_utf8_lossy(&out.stderr));
    }
}

#[test]
fn jvr_v3_colab_pro_python_pipeline_works() {
    let Ok(py_check) = Command::new("python").arg("--version").output() else {
        return;
    };
    if !py_check.status.success() {
        return;
    }
    let root = repo_root();
    let dir = TempDir::new();
    let zip_path = dir.path().join("mock-opus.zip");
    let opus_out = dir.path().join("opus_out.jsonl");

    let ja_lines = [
        "お姉ちゃん、大丈夫？",
        "うん、平気だよ。",
        "♪ テストの歌",
        "てめえ、何見てんだよ！",
        "うるせえ、黙れ！",
        "すごいな！",
    ]
    .join("\n");
    let vi_lines = [
        "Chị ơi, chị ổn không ạ?",
        "Ừ, chị không sao đâu em.",
        "♪ Bài hát thử nghiệm",
        "Mày nhìn cái quái gì thế hả!",
        "Im đi, tao không muốn nghe!",
        "Tuyệt vời quá!",
    ]
    .join("\n");

    let file = File::create(&zip_path).unwrap();
    let mut writer = ZipWriter::new(file);
    writer.start_file("Mock.ja-vi.ja", SimpleFileOptions::default()).unwrap();
    writer.write_all(ja_lines.as_bytes()).unwrap();
    writer.start_file("Mock.ja-vi.vi", SimpleFileOptions::default()).unwrap();
    writer.write_all(vi_lines.as_bytes()).unwrap();
    writer.finish().unwrap();

    let py_compile = Command::new("python")
        .current_dir(&root)
        .args(["-m", "py_compile", "manga_data.py", "train.py"])
        .output()
        .unwrap();
    assert!(
        py_compile.status.success(),
        "py_compile failed: {}",
        String::from_utf8_lossy(&py_compile.stderr)
    );

    let py_script = r#"
import sys
from manga_data import (
    Page,
    mine_opus_moses_zip,
    prompt_for,
    read_scenes,
    synthesize_dpo_pairs,
    validate_translation,
    all_curated_corpus,
)

zip_path, opus_out = sys.argv[1], sys.argv[2]
p1 = Page({"1": "お姉ちゃん、大丈夫？"}, {"1": "Chị ơi, chị ổn không?"})
p2 = Page(
    {"1": "ゴーン", "2": "蒼穹石だ"},
    {"1": "BOONG", "2": "Là Lam Khung Thạch đấy"},
    sfx_keys=("1",),
    panels=(("1",), ("2",)),
    checks={"must_contain_any": [["BOONG", "Lam Khung Thạch"]], "must_not_contain": ["Ko-on"]},
)

msgs = prompt_for(
    p2.ja,
    [p1],
    style="jvr-v3",
    guide="Chị - em",
    glossary={"蒼穹石": "Lam Khung Thạch"},
    sfx_keys=p2.sfx_keys,
    panels=p2.panels,
    lock_pronouns=True,
)
sys_txt = msgs[0]["content"]
assert "Bạn là dịch giả manga Nhật → Việt" in sys_txt
assert "[JVR SFX Lexicon Hints]" in sys_txt
assert "BOONG" in sys_txt
assert "[Active Pronoun Lock]" in sys_txt
assert "[Chapter recurring terms]" in sys_txt
assert "[Ràng buộc xưng hô & thuật ngữ]" in sys_txt
assert '"B001"' in msgs[-1]["content"]

ok_res = validate_translation(
    '{"B001":"BOONG","B002":"Là Lam Khung Thạch"}',
    {"B001": "ゴーン", "B002": "蒼穹石だ"},
    glossary={"蒼穹石": "Lam Khung Thạch"},
    checks=p2.checks,
)
assert ok_res["ok"] and ok_res["english_free"] and ok_res["romaji_free"]
assert ok_res["cue_hits"] == 2 and ok_res["cue_total"] == 2

bad_rep = validate_translation(
    '{"B001":"BOONG","B002":"Thầy ơi kiểu kiếm hôm nay của hôm nay thế nào"}',
    {"B001": "ゴーン", "B002": "蒼穹石だ"},
)
assert not bad_rep["ok"] and not bad_rep["repetition_free"]

bad_en = validate_translation(
    '{"B001":"BOONG","B002":"The Lam Khung Thạch should be active inside here."}',
    {"B001": "ゴーン", "B002": "蒼穹石だ"},
)
assert not bad_en["ok"] and not bad_en["english_free"]

bad_rom = validate_translation(
    '{"B001":"Ko-on","B002":"Yaba, nguy rồi!"}',
    {"B001": "ゴーン", "B002": "蒼穹石だ"},
)
assert not bad_rom["ok"] and not bad_rom["romaji_free"]

train, _ = all_curated_corpus()
pairs = synthesize_dpo_pairs(train[:4], style="all", lock_pronouns=True, seed=4126)
styles_seen = {p["style"] for p in pairs}
assert styles_seen == {"koharu", "lilyzono", "jvr-v3"}, styles_seen

stats = mine_opus_moses_zip(
    zip_path,
    opus_out,
    bubbles_per_page=2,
    pages_per_scene=1,
    max_scenes=10,
    max_per_register=5,
    existing_pages={("うん、平気だよ。", "てめえ、何見てんだよ！")},
)
assert stats["scenes"] >= 1
mined = read_scenes(opus_out)
assert len(mined) == stats["scenes"]

import ast, base64, io, json, tarfile, tempfile
from pathlib import Path
nb = json.loads(Path("notebooks/03_colab_pro_jvr_v3_all_in_one.ipynb").read_text(encoding="utf-8"))
cell2_src = "".join(nb["cells"][2]["source"])
tree = ast.parse("\n".join(l for l in cell2_src.splitlines() if not l.lstrip().startswith(("%", "!"))))
b64_val = None
for node in tree.body:
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "EMBEDDED_BUNDLE_B64" for t in node.targets):
        b64_val = ast.literal_eval(node.value)
        break
assert b64_val, "EMBEDDED_BUNDLE_B64 missing from Cell 2"
with tempfile.TemporaryDirectory() as tmpd:
    tmp_path = Path(tmpd)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(b64_val)), mode="r:gz") as tf:
        kw = {"filter": "data"} if sys.version_info >= (3, 12) else {}
        tf.extractall(tmp_path, **kw)
    for rel in (
        "manga_data.py",
        "train.py",
        "data/sfx_lexicon.json",
        "data/train.jsonl",
        "data/train_extended.jsonl",
        "data/train_vietnamese_mastery.jsonl",
        "data/train_pronoun_complex.jsonl",
        "data/train_jvr_v2_mastery.jsonl",
        "data/eval.jsonl",
        "data/eval_extended.jsonl",
    ):
        assert (tmp_path / rel).is_file(), f"missing {rel} in standalone bundle"
    orig_root = sys.modules["manga_data"].ROOT
    try:
        sys.modules["manga_data"].ROOT = tmp_path
        b_train, b_eval = all_curated_corpus()
        assert len(b_train) == 110 and len(b_eval) == 25
    finally:
        sys.modules["manga_data"].ROOT = orig_root

print("jvr-v3-py-ok", len(pairs), stats["scenes"])
"#;

    let out = Command::new("python")
        .current_dir(&root)
        .arg("-c")
        .arg(py_script)
        .arg(&zip_path)
        .arg(&opus_out)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "jvr-v3 python pipeline test failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}
