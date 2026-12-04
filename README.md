# Manga Nhật → Việt

Pipeline **Rust + PyTorch** (chi phí **0 đồng**) để xây dựng, lọc dữ liệu, đánh giá và fine-tune **Hy‑MT3** (`Hy‑MT3 7B` cho desktop và `Hy‑MT3 1.8B` cho trình duyệt) dịch lời thoại, lời dẫn và hiệu ứng âm thanh (SFX) trong manga sang tiếng Việt — tương thích trực tiếp với cả **[Koharu](https://github.com/koharu-rs/koharu)** và **[Lilyzono](https://github.com/surinatheworld/lilyzono)**.

- **Tầng CPU viết bằng Rust (`src/`)**: kiểm tra dữ liệu, sinh prompt kép Koharu/Lilyzono, đánh giá `eval`, nhập dự án `.lzp` v2 & xuất cặp DPO (`import-lzp` / `dpo-diff`), lọc hội thoại song ngữ (`import-corpus`), distill từ endpoint miễn phí (`distill`) và điều phối xuất GGUF (`export-gguf`).
- **Tầng GPU giữ gọn bằng Python/PyTorch (`train.py`, `windows_checkpoint.py`, `notebooks/`)**: huấn luyện QLoRA 4-bit NF4 trên CUDA (`RTX 4060 8 GB` hoặc GPU miễn phí trên Kaggle/Colab).

Model nền 7B được ghim tại [checkpoint Tencent Hy‑MT3 7B](https://huggingface.co/tencent/Hy-MT3-7B/tree/769b1a2c00af445807aa1b623a43f21549b9feae) (Apache 2.0), và bản nhẹ 1.8B tại [Tencent Hy‑MT3 1.8B](https://huggingface.co/tencent/Hy-MT3-1.8B).

---

## Dữ liệu

Các tệp JSONL trong `data/` chứa các cảnh thoại tự viết cho dự án. Mỗi dòng là một cảnh gồm nhiều trang; trên từng trang, mảng `ja` và `vi` ghép theo vị trí. Bộ dữ liệu mở rộng hỗ trợ thêm `guide` (xưng hô/bối cảnh), `glossary` (thuật ngữ bắt buộc), `sfx` (chỉ số vùng hiệu ứng ngoài khung) và `panels` (nhóm khung thoại theo panel).

| Tập | Tệp | Cảnh | Trang | Vùng chữ |
| --- | --- | ---: | ---: | ---: |
| Huấn luyện cơ sở | `data/train.jsonl` | 10 | 30 | 67 |
| Huấn luyện mở rộng | `data/train_extended.jsonl` | 20 | 60 | 126 |
| Đánh giá cơ sở | `data/eval.jsonl` | 4 | 12 | 27 |
| Đánh giá mở rộng | `data/eval_extended.jsonl` | 8 | 23 | 51 |

Kiểm tra nhanh toàn bộ dữ liệu bằng Rust CLI:

```powershell
cargo run --release -- stats --all
```

---

## Tương thích Koharu & Lilyzono

Model được huấn luyện đồng thời trên hai chuẩn giao thức thông qua `train.py --style mixed`:

- **Koharu (`--style koharu`)**: Khóa `"1"`, `"2"` (hoặc `"01"`..`"12"`), khớp với `crates/koharu-pipeline/src/stages/translate/`.
- **Lilyzono (`--style lilyzono`)**: Khóa `B001`, `B002`, ..., nhóm panel (`Panel grouping`), đánh dấu vùng SFX (`free_text`), `[Chapter recurring terms]`, `[Hard Constraint]` và ngữ cảnh tối đa 4 trang (4500 ký tự) khớp với `web/frontend/translation/index-page.ts` và `tools/translate_index.py`.

Chi tiết hợp đồng kỹ thuật xem tại [docs/koharu-lilyzono-contract.md](docs/koharu-lilyzono-contract.md), và các đoạn mã tích hợp mẫu nằm trong [integrations/](integrations/).

---

## Kiểm tra model nền & Đánh giá kép (Rust CLI)

```powershell
llama-server -m path/to/Hy-MT3-7B-Q4_K_M.gguf --alias hy-mt3-7b --host 127.0.0.1 --port 8787 -ngl 99 -c 4096
```

Trong terminal khác, chạy đánh giá trên cả 2 chuẩn Koharu và Lilyzono:

```powershell
cargo run --release -- eval --model hy-mt3-7b --style both --eval-file data/eval.jsonl --eval-file data/eval_extended.jsonl --output runs/gguf-eval.json --markdown-out runs/gguf-eval.md
```

Kết quả của [lượt thử GGUF gốc](reports/gguf-baseline.json) trên tập cơ sở `data/eval.jsonl` có đủ mã vùng ở **12/12 trang** và đủ **27/27 vùng**. Khi đọc bản dịch, câu `痛かったの、もしかしてそっち？` trở thành “Đau à, chẳng lẽ là bên đó hả?” dù hai trang trước đã xác lập cặp *chị–em*. Tiếng chuông `ゴーン` được phiên âm thành “Ko-on”. Hai trường hợp này cho thấy vì sao cần đọc lời thoại và SFX bên cạnh việc kiểm tra JSON. Các bộ đếm trùng nguyên văn chỉ hỗ trợ đối chiếu vì một câu có thể có nhiều bản dịch đúng.

---

## Quy trình 0 đồng (Thu thập bằng Rust → Train GPU → Xuất GGUF)

> **Lưu ý:** Repository này cung cấp mã nguồn Rust/Python, dữ liệu mẫu/mở rộng và notebook huấn luyện. Trọng số GGUF thành phẩm được tạo ra khi bạn chạy notebook huấn luyện trên GPU miễn phí (Kaggle/Colab) hoặc GPU cá nhân và đẩy lên Hugging Face Hub.

### 1. Gom & làm sạch dữ liệu miễn phí bằng Rust CLI

- **Từ dự án Lilyzono đã biên tập (`.lzp` v2):**
  ```powershell
  cargo run --release -- import-lzp path/to/chapter.lzp --output data/raw/from_lzp.jsonl
  ```
- **Tạo cặp DPO từ bản dịch thô vs bản sửa tay trong Lilyzono:**
  ```powershell
  cargo run --release -- dpo-diff --draft raw.lzp --proofread fixed.lzp --output data/dpo/pairs.jsonl
  ```
- **Lọc hội thoại song ngữ mở (TSV/JSONL):**
  ```powershell
  cargo run --release -- import-corpus path/to/opus_ja_vi.tsv --output data/raw/corpus.jsonl
  ```
- **Distill từ endpoint miễn phí (Google AI Studio / OpenRouter `:free` / `llama-server`):**
  ```powershell
  cargo run --release -- distill path/to/raw_ja.jsonl --output data/distilled/distilled.jsonl --model <free-model-id> --rpm 10 --daily-limit 200
  ```

### 2. Huấn luyện trên Kaggle Miễn Phí (30 giờ GPU/tuần) & Xuất GGUF

- Mở [notebooks/01_train_hymt3_kaggle.ipynb](notebooks/01_train_hymt3_kaggle.ipynb) trên Kaggle (GPU T4) hoặc Google Colab để fine-tune QLoRA 4-bit (`Hy-MT3 1.8B` cho trình duyệt `wllama 4` hoặc `Hy-MT3 7B` cho Koharu/CLI), sau đó gộp trọng số và xuất GGUF (`Q4_K_M`, `Q8_0`) lên Hugging Face bằng `cargo run --release -- export-gguf ...`.
- Mở [notebooks/02_dpo_refine_kaggle.ipynb](notebooks/02_dpo_refine_kaggle.ipynb) để chạy tinh chỉnh DPO từ các cặp sửa tay `.lzp`.

### 3. Fine-tune LoRA trên máy Windows (RTX 8 GB VRAM)

Môi trường thử dùng Python 3.12, PyTorch với CUDA và phiên bản thư viện trong `requirements.txt`. Checkpoint 7B chiếm khoảng 15 GB dung lượng đĩa. Lần chạy mặc định tải trọng số Tencent nếu cache chưa có.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py --style mixed --train-file data/train.jsonl --train-file data/train_extended.jsonl --eval-file data/eval.jsonl --eval-file data/eval_extended.jsonl --output runs/pilot --steps 60
```

Nếu đã tải checkpoint đúng revision vào một thư mục, thêm `--model-dir <thư_mục_checkpoint>`. Để chạy thử với bản nhẹ 1.8B, dùng `--base-model tencent/Hy-MT3-1.8B --base-revision main`.

Trên Windows, loader (`windows_checkpoint.py`) ánh xạ từng trọng số ở chế độ chỉ đọc để giảm bộ nhớ cam kết khi nạp checkpoint trên GPU 8 GB.

---

## Kiểm thử

```powershell
cargo test
cargo run -- stats --all
```
