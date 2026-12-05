// Snippet để mở PR thêm model vào `crates/koharu-llm/src/local/catalog.rs` của koharu-rs/koharu.
// Thay `<YOUR_HF_ORG>/<YOUR_MODEL_REPO>` và `<COMMIT_SHA>` bằng repo + commit thực tế sau khi đẩy GGUF lên Hugging Face.

    Entry {
        id: "hy-mt3-7b-manga-ja-vi",
        name: "Hy-MT3 7B Manga (JA -> VI)",
        repository: Repository::model(
            "<YOUR_HF_ORG>/Hy-MT3-7B-Manga-Ja-Vi-GGUF",
            "<COMMIT_SHA>",
        ),
        quantizations: &[
            Quantization::new("Q4_K_M", "Q4_K_M", "Hy-MT3-7B-Manga-Ja-Vi-Q4_K_M.gguf"),
            Quantization::new("Q8_0", "Q8_0", "Hy-MT3-7B-Manga-Ja-Vi-Q8_0.gguf"),
        ],
        projector: None,
        markup: None,
        kind: Some(TRANSLATION),
        sampling: Sampling {
            temperature: Some(0.25),
            top_p: Some(0.85),
            top_k: Some(40),
            repeat_penalty: Some(1.15),
            ..GREEDY
        },
        languages: Some(&["vi"]),
    },
