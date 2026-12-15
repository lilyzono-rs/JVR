# JVR — Model & Pipeline Chuyên Dịch Manga Nhật–Việt, Anh–Việt

**Ngôn ngữ:** Tiếng Việt · [English](README.en.md)

**JVR** là dự án model và công cụ chuyên dịch manga/comic từ **tiếng Nhật và tiếng Anh sang tiếng Việt**. JVR ưu tiên lời thoại tự nhiên, xưng hô đúng vai và tên riêng nhất quán. Repo gồm JVR‑7 chạy ngoại tuyến và pipeline huấn luyện Rust + PyTorch, với tích hợp dành cho [Koharu](https://github.com/koharu-rs/koharu) và [Lilyzono](https://lilyzono.pages.dev/).

## JVR‑7 — Bản chạy ngoại tuyến & web

JVR‑7 có hai phiên bản GGUF Gemma 4 trên [surinatheworld/JVR](https://huggingface.co/surinatheworld/JVR), hỗ trợ cả **Nhật → Việt** (đã đo 160 bóng thoại) và **Anh → Việt** (đã kiểm thử ngoại tuyến, chưa benchmark quy mô lớn). Chọn ngôn ngữ trong ứng dụng hoặc truyền `--lang ja` / `--lang en` cho CLI. Không cần API hoặc AI biên tập bên ngoài khi dịch.

| Phiên bản | Dung lượng | RAM khuyến nghị | Điểm 160 bóng *(Nhật→Việt)* | Lệnh tải 1 bước |
| --- | ---: | ---: | ---: | --- |
| **JVR 7 Lite** (`Gemma 4 E4B QAT`) | **~4,2 GB** (`3,93 GiB`) | ≥ 8 GB | 6,06 / 10 *(6,25 bộ mới)* | `python jvr7/download_model.py --lite` |
| **JVR 7** (`Gemma 4 26B A4B`) | **~15,8 GB** (`15,78 GiB`) | ≥ 24 GB | **8,25 / 10** *(8,75 bộ mới)* | `python jvr7/download_model.py` |

| Bộ thoại Nhật → Việt *(JVR‑7 26B)* | Điểm |
|---|---:|
| `old40` | 8,75 |
| `new40` | 8,00 |
| `fresh40` | 7,50 |
| **`unseen40` (bộ mới)** | **8,75** |
| **Tổng 160 bóng** | **8,25/10** |

Điểm do AI chấm ẩn tên, chưa phải chấm của dịch giả người thật và không áp dụng cho Anh → Việt. Cả hai tệp GGUF là trọng số gốc lượng tử hóa từ Google ([`gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it), [`gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it)) và Unsloth ([`26B GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF), [`E4B QAT GGUF`](https://huggingface.co/unsloth/gemma-4-E4B-it-qat-GGUF)).

**Chạy nhanh:** Cài `llama-server` hỗ trợ `gemma4`, chạy `python jvr7/download_model.py` (tải **JVR 7 ~15,8 GB**, hoặc thêm `--lite` để tải **JVR 7 Lite ~4,2 GB**, hoặc mở [Tai-Model-JVR-7.cmd](jvr7/Tai-Model-JVR-7.cmd) trên Windows) để tải GGUF từ [surinatheworld/JVR](https://huggingface.co/surinatheworld/JVR), kiểm tra SHA‑256 và tạo sẵn `jvr7/release/default.json`. Sau đó mở [Mo-JVR-7.cmd](jvr7/Mo-JVR-7.cmd) trên Windows, hoặc đưa văn bản qua stdin cho `python jvr7/runner.py --lang ja` / `--lang en`. Xem [hướng dẫn cài đặt](jvr7/README.md) và [báo cáo benchmark](reports/jvr-7-benchmark.md).

## Pipeline huấn luyện Nhật → Việt

Pipeline **Rust + PyTorch** để khai thác hội thoại Nhật–Việt, làm sạch dữ liệu, chuẩn hóa xưng hô, đánh giá và fine-tune **Hy‑MT3** (`Hy‑MT3 7B` cho desktop, `Hy‑MT3 1.8B` cho trình duyệt). Các bước huấn luyện bên dưới độc lập với bản JVR‑7 chạy Gemma.

- **Tầng CPU viết bằng Rust (`src/`)**:
  - `pronouns.rs`: Bộ phân loại 15 ngôi xưng hô tiếng Việt (`tớ–cậu`, `tao–mày`, `anh–em`, `chị–em`, `con–bố/mẹ`, `cháu–ông/bà`, `cháu–chú/bác/cô/dì`, `ta–ngươi`, `thần–bệ hạ`, `tại hạ–các hạ`...), ưu tiên 2× trọng số 2 trang gần nhất, phân tích manh mối xưng hô tiếng Nhật trên trang (`format_ja_pronoun_cues`), phát hiện trôi ngôi / từ `"bạn"` gượng gạo / `"bên đó"` cứng (`check_pronoun_drift`) và khóa xưng hô (`--lock-pronouns`).
  - `validate.rs`: Chống lặp từ, lặp cụm từ, lặp âm/ký tự không khoảng trắng, loãng từ vựng, copy-paste trùng câu giữa các bóng thoại cùng trang, lọc romaji SFX và chuẩn hóa dấu câu tiếng Việt (`clean_vi_translation`).
  - `opus.rs`: Lệnh `fetch-opus` tải và khai thác trực tiếp kho phụ đề song ngữ Nhật–Việt thật từ **OPUS OpenSubtitles v2024 / Tatoeba / TED2020** cân bằng theo từng cặp xưng hô.
  - `http.rs`: Client HTTP/1.1 keep-alive thuần Rust (tái sử dụng kết nối TCP cho `llama-server` local) và tự động retry/backoff với HTTPS.
  - `sft.rs`: Lệnh `export-sft` xuất một nguồn dữ liệu ChatML thống nhất cho `train.py --sft-train` (có bài kiểm tra đối khớp 1-1 với Python trong CI).
- **Tầng GPU giữ gọn bằng Python/PyTorch (`train.py`, `windows_checkpoint.py`, `notebooks/`)**: Huấn luyện QLoRA 4-bit NF4 trên CUDA (`RTX 4060 8 GB` với `PagedAdamW8bit` + `--auto-truncate-history`, hoặc GPU miễn phí trên Kaggle/Colab) với cosine warmup, dropout và tự động lưu `adapter-best` theo eval loss.

Model nền 7B được ghim tại [checkpoint Tencent Hy‑MT3 7B](https://huggingface.co/tencent/Hy-MT3-7B/tree/769b1a2c00af445807aa1b623a43f21549b9feae) (Apache 2.0), bản nhẹ 1.8B tại [Tencent Hy‑MT3 1.8B](https://huggingface.co/tencent/Hy-MT3-1.8B), và bản JVR v2 cho trình duyệt (`Qwen/Qwen3-4B-Instruct-2507` / [unsloth/Qwen3-4B-Instruct-2507-GGUF](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF), kèm tham số chống lặp `repeat_penalty`/`frequency_penalty`/`presence_penalty`).

---

## Dữ liệu & Từ điển Xưng Hô / SFX

Các tệp JSONL trong `data/` chứa các cảnh thoại tự viết cho dự án (hỗ trợ `guide`, `glossary`, `sfx`, `panels` và `checks` chấm điểm tự động):

| Tập | Tệp | Cảnh | Trang | Vùng chữ |
| --- | --- | ---: | ---: | ---: |
| Huấn luyện cơ sở | `data/train.jsonl` | 10 | 30 | 67 |
| Huấn luyện mở rộng | `data/train_extended.jsonl` | 20 | 60 | 126 |
| Huấn luyện chuyên sâu tiếng Việt | `data/train_vietnamese_mastery.jsonl` | 30 | 92 | 207 |
| Huấn luyện xưng hô phức tạp | `data/train_pronoun_complex.jsonl` | 25 | 75 | 153 |
| Huấn luyện JVR v2.5 chống lặp & đủ 15 ngôi | `data/train_jvr_v2_mastery.jsonl` | 25 | 75 | 151 |
| Đánh giá cơ sở | `data/eval.jsonl` | 4 | 12 | 27 |
| Đánh giá mở rộng (kèm `checks`) | `data/eval_extended.jsonl` | 21 | 57 | 123 |

- Bộ từ điển **100+ SFX Nhật → Việt** và danh sách đen chống phiên âm romaji: [data/sfx_lexicon.json](data/sfx_lexicon.json).
- Cẩm nang xử lý xưng hô Nhật → Việt (`私/あたし/僕/俺/わし/うち/おいら/自分` × `あなた/あんた/君/お前/貴様`, tự xưng tên, đổi xưng hô theo cảm xúc, ngôi thứ ba, `そっち/こっち`, SFX): [docs/vietnamese-translation-guide.md](docs/vietnamese-translation-guide.md).

Kiểm tra toàn bộ 110 cảnh train + 25 cảnh eval và thống kê độ phủ 15 ngôi xưng hô:

```powershell
cargo run --release -- stats --all
```

---

## Khai thác bản dịch Nhật → Việt thật từ OPUS (0 đồng)

Tải và lọc tự động hàng chục nghìn câu thoại thực tế từ **OPUS OpenSubtitles v2024**, cân bằng tỷ lệ các cặp xưng hô khó (`tao-may`, `chi-em`, `con-cha-me`, `chau-ong-ba`, `ta-nguoi`, `to-cau`, `anh-em`) và loại bỏ trùng lặp với tập eval:

```powershell
cargo run --release -- fetch-opus --dataset opensubtitles-2024 --max-scenes 2000 --max-per-register 250 --output data/raw/opus_sub24.jsonl
```

---

## Tương thích Koharu & Lilyzono (Single Source of Truth)

Xuất tập ChatML chuẩn từ Rust (bao gồm JSON nén + thụt lề 2 dấu cách cho Koharu, `B001`.. cho Lilyzono, lượt cold-start và glossary dropout):

```powershell
cargo run --release -- export-sft --all --style mixed --output data/sft_train.jsonl
```

Chi tiết hợp đồng kỹ thuật xem tại [docs/koharu-lilyzono-contract.md](docs/koharu-lilyzono-contract.md), và các đoạn mã tích hợp mẫu nằm trong [integrations/](integrations/).

---

## Kiểm tra model nền & Đánh giá kép (Rust CLI)

```powershell
llama-server -m path/to/Hy-MT3-7B-Q4_K_M.gguf --alias hy-mt3-7b --host 127.0.0.1 --port 8787 -ngl 99 -c 4096
```

Trong terminal khác, chạy đánh giá song song với keep-alive TCP và khóa xưng hô (`--lock-pronouns`):

```powershell
cargo run --release -- eval --model hy-mt3-7b --style both --concurrency 4 --lock-pronouns --eval-file data/eval.jsonl --eval-file data/eval_extended.jsonl --output runs/gguf-eval.json --markdown-out runs/gguf-eval.md
```

Kết quả của [lượt thử GGUF gốc](reports/gguf-baseline.json) trên tập cơ sở `data/eval.jsonl` có đủ mã vùng ở **12/12 trang** và đủ **27/27 vùng**, nhưng gặp lỗi đổi xưng hô (`そっち` thành `"bên đó"` dù 2 trang trước đã là *chị–em*) và phiên âm SFX `ゴーン` thành `"Ko-on"`. Các bộ kiểm tra `Pronoun-OK`, `Romaji-Free`, `No-MT-Calque` và `VI-Cues` trong `src/validate.rs` giúp bắt và đo đạc trực tiếp các lỗi này.

---

## Quy trình 0 đồng (OPUS/LZP/Distill → Train GPU → Xuất GGUF)

> **Lưu ý:** Repository này cung cấp mã nguồn Rust/Python, dữ liệu mẫu/mở rộng và notebook huấn luyện. Trọng số GGUF thành phẩm được tạo ra khi bạn chạy notebook huấn luyện trên GPU miễn phí (Kaggle/Colab) hoặc GPU cá nhân và đẩy lên Hugging Face Hub.

### 1. Gom & làm sạch dữ liệu miễn phí bằng Rust CLI

- **Khai thác phụ đề Nhật–Việt mở:** `cargo run --release -- fetch-opus --dataset opensubtitles-2024 --output data/raw/opus.jsonl`
- **Từ dự án Lilyzono đã biên tập (`.lzp` v2):** `cargo run --release -- import-lzp path/to/chapter.lzp --output data/raw/from_lzp.jsonl`
- **Tạo cặp DPO từ bản dịch thô vs bản sửa tay:** `cargo run --release -- dpo-diff --draft raw.lzp --proofread fixed.lzp --output data/dpo/pairs.jsonl`
- **Tạo tập DPO chống lặp từ & chống trôi xưng hô tự động:** `cargo run --release -- export-dpo --all --style mixed --output data/dpo/pairs.jsonl`
- **Distill từ endpoint miễn phí có từ điển SFX & khóa xưng hô:** `cargo run --release -- distill path/to/raw_ja.jsonl --output data/distilled/distilled.jsonl --model <free-model-id> --rpm 10 --concurrency 2 --daily-limit 200`

### 2. Google Colab / Kaggle — JVR Mini Song Ngữ `Qwen2.5-3B` (~1,9 GB `Q4_K_M`, Nhật–Việt & Anh–Việt) *(Mới)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lilyzono-rs/JVR/blob/main/notebooks/04_train_jvr_mini_qwen25_3b_bilingual.ipynb)

1. Mở [notebooks/04_train_jvr_mini_qwen25_3b_bilingual.ipynb](notebooks/04_train_jvr_mini_qwen25_3b_bilingual.ipynb) trên **Google Colab (T4 / L4 / A100)** hoặc **Kaggle (T4 / P100)** — tự động chọn `bf16` khi VRAM ≥ 22 GiB hoặc `nf4` QLoRA khi chạy GPU 16 GB miễn phí.
2. Tự khai thác hàng trăm cảnh thoại song ngữ từ **OPUS OpenSubtitles v2024 / TED2020** (`ja-vi` và `en-vi`), gộp 110 cảnh Nhật–Việt (`data/train*.jsonl`) + 35 cảnh Anh–Việt (`data/train_en_vi.jsonl`) + dữ liệu chưng cất tùy chọn từ JVR‑7 (`python scripts/distill_from_jvr7.py`).
3. Huấn luyện **SFT** -> **DPO** (chống lặp từ, giữ xưng hô 15 ngôi, triệt lọt tiếng Anh/Romaji SFX) -> chấm bảng điểm tách riêng **Nhật→Việt (25 cảnh)** & **Anh→Việt (10 cảnh)** -> xuất **GGUF `Q4_K_M` (~1,9 GB)** lên Google Drive / Hugging Face.

### 3. Google Colab Pro (A100 / L4) — 1-Click JVR v3 All-in-One (`Qwen3-4B`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lilyzono-rs/JVR/blob/main/notebooks/03_colab_pro_jvr_v3_all_in_one.ipynb)

1. Bấm **Open In Colab** (trên [notebooks/03_colab_pro_jvr_v3_all_in_one.ipynb](notebooks/03_colab_pro_jvr_v3_all_in_one.ipynb), hoặc tải trực tiếp tệp `.ipynb` lên Colab — notebook đã nhúng sẵn gói standalone nên chạy thẳng kể cả khi chạy độc lập không cần clone repo).
2. Chọn **Runtime → Change runtime type → `A100 GPU`** (~15–25 phút) hoặc **`L4 GPU`** (~25–40 phút). Notebook tự động train **native `bf16` LoRA** (không giảm chất lượng 4-bit).
3. Nếu muốn tự đẩy lên Hugging Face Hub: thêm `HF_TOKEN` trong **Colab Secrets** (🔑) và điền `HF_REPO` ở ô Cấu hình.
4. Nhấn **Runtime → Run all** (`Ctrl+F9`): tự khai thác thêm OPUS Nhật–Việt (tùy chọn) → **SFT** 3 phong cách (`koharu` + `lilyzono` + `jvr-v3` tiếng Việt) → **DPO** triệt lặp từ/trôi ngôi → đối chiếu **Base vs SFT vs SFT+DPO** → xuất **GGUF `Q4_K_M`** → sao lưu Google Drive & in sẵn cấu hình cho Lilyzono `browser-llm.ts`.

### 4. Huấn luyện trên Kaggle Miễn Phí (30 giờ GPU/tuần) & Xuất GGUF

- Mở [notebooks/01_train_hymt3_kaggle.ipynb](notebooks/01_train_hymt3_kaggle.ipynb) trên Kaggle (GPU T4) hoặc Google Colab để fine-tune QLoRA 4-bit (`Hy-MT3 1.8B` cho trình duyệt `wllama 4` hoặc `Hy-MT3 7B` cho Koharu/CLI), tự lưu `adapter-best`, gộp trọng số và xuất GGUF (`Q4_K_M`, `Q8_0`) lên Hugging Face.
- Mở [notebooks/02_dpo_refine_kaggle.ipynb](notebooks/02_dpo_refine_kaggle.ipynb) để chạy tinh chỉnh DPO từ các cặp sửa tay `.lzp`.

### 5. Fine-tune LoRA trên máy Windows (RTX 8 GB VRAM)

Dùng `--preset qwen2.5-3b --bilingual` để train JVR Mini song ngữ (~1,9 GB GGUF) hoặc `--preset qwen3-4b` với `--optimizer paged_adamw_8bit` và `--auto-truncate-history` để tối ưu VRAM trên RTX 4060 8 GB:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
cargo run --release -- export-sft --all --style mixed --pronoun-lock-ratio 0.65 --output runs/sft_train.jsonl
.\.venv\Scripts\python.exe train.py --preset qwen3-4b --sft-train runs/sft_train.jsonl --eval-file data/eval.jsonl --eval-file data/eval_extended.jsonl --output runs/pilot-jvr4b --epochs 2 --lock-pronouns --repetition-penalty 1.15 --optimizer paged_adamw_8bit --auto-truncate-history --lr-schedule cosine --eval-every 40
```

Có thể thay `--preset qwen3-4b` (JVR 4B) bằng `--preset qwen2.5-3b` (JVR Mini ~1,9 GB), `--preset hymt3-7b` hoặc `--preset hymt3-1.8b`.

---

## Kiểm thử

```powershell
cargo test
cargo run -- stats --all
python -m unittest discover -s tests -v
python -m unittest discover -s jvr7 -v
```

---

## Giấy phép (License)

Mã nguồn và tài liệu trong repo phát hành theo giấy phép **Apache License 2.0** (xem [LICENSE](LICENSE)). Thông tin giấy phép và nguồn gốc trọng số JVR‑7 / JVR‑7 Lite xem thêm tại [jvr7/release/LICENSE.txt](jvr7/release/LICENSE.txt) và [jvr7/release/PROVENANCE.json](jvr7/release/PROVENANCE.json).
