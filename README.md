# Manga Nhật → Việt

Thử nghiệm và quy trình hoàn chỉnh (chi phí **0 đồng**) fine-tune **Hy‑MT3** (`Hy‑MT3 7B` cho desktop và `Hy‑MT3 1.8B` cho trình duyệt) để dịch lời thoại, lời dẫn và hiệu ứng âm thanh (SFX) trong manga sang tiếng Việt, tương thích trực tiếp với cả **[Koharu](https://github.com/koharu-rs/koharu)** và **[Lilyzono](https://github.com/surinatheworld/lilyzono)**.

Đầu vào là chữ Nhật đã có từ OCR hoặc bản chép tay, sắp theo thứ tự đọc của một trang. Đầu ra là JSON giữ nguyên mã từng vùng chữ. Các trang gần nhất cung cấp ngữ cảnh cho tên riêng, thuật ngữ và cách xưng hô tiếng Việt.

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

Các cảnh được tách trước theo tình huống và kiểm tra trùng lặp bằng `manga_data.check_corpus`. Khi đánh giá, model dùng chính bản dịch vừa tạo ở các trang trước để kiểm tra khả năng giữ nhất quán xưng hô và thuật ngữ xuyên suốt nhiều trang.

---

## Tương thích Koharu & Lilyzono

`manga_data.py` hỗ trợ song song hai chuẩn giao thức trong cùng một bộ trọng số thông qua `--style mixed`:

- **Koharu (`--style koharu`)**: Khóa `"1"`, `"2"` (hoặc `"01"`..`"12"`), giữ nguyên system prompt chuẩn trong `crates/koharu-pipeline/src/stages/translate/`.
- **Lilyzono (`--style lilyzono`)**: Khóa `B001`, `B002`, ..., nhóm panel (`Panel grouping`), đánh dấu vùng SFX (`free_text`), `[Chapter recurring terms]`, `[Hard Constraint]` và ngữ cảnh tối đa 4 trang (4500 ký tự) khớp với `web/frontend/translation/index-page.ts` và `tools/translate_index.py`.

Chi tiết hợp đồng kỹ thuật xem tại [docs/koharu-lilyzono-contract.md](docs/koharu-lilyzono-contract.md), và các đoạn mã tích hợp mẫu nằm trong [integrations/](integrations/).

---

## Kiểm tra model nền & Đánh giá kép

```powershell
python manga_data.py
llama-server -m path/to/Hy-MT3-7B-Q4_K_M.gguf --alias hy-mt3-7b --host 127.0.0.1 --port 8787 -ngl 99 -c 4096
```

Trong terminal khác, chạy đánh giá trên cả 2 chuẩn Koharu và Lilyzono:

```powershell
python evaluate.py --model hy-mt3-7b --style both --eval-file data/eval.jsonl --eval-file data/eval_extended.jsonl --output runs/gguf-eval.json --markdown-out runs/gguf-eval.md
```

Kết quả của [lượt thử GGUF gốc](reports/gguf-baseline.json) trên tập cơ sở `data/eval.jsonl` có đủ mã vùng ở **12/12 trang** và đủ **27/27 vùng**. Khi đọc bản dịch, câu `痛かったの、もしかしてそっち？` trở thành “Đau à, chẳng lẽ là bên đó hả?” dù hai trang trước đã xác lập cặp *chị–em*. Tiếng chuông `ゴーン` được phiên âm thành “Ko-on”. Hai trường hợp này cho thấy vì sao cần đọc lời thoại và SFX bên cạnh việc kiểm tra JSON. Các bộ đếm trùng nguyên văn chỉ hỗ trợ đối chiếu vì một câu có thể có nhiều bản dịch đúng.

---

## Quy trình 0 đồng (Mở rộng dữ liệu → Train trên Kaggle → Xuất GGUF)

> **Lưu ý:** Repository này cung cấp mã nguồn, dữ liệu mẫu/mở rộng, công cụ thu thập/lọc dữ liệu, đánh giá và notebook huấn luyện. Trọng số GGUF thành phẩm được tạo ra khi bạn chạy notebook huấn luyện trên GPU miễn phí (Kaggle/Colab) hoặc GPU cá nhân và đẩy lên Hugging Face Hub.

### 1. Gom & làm sạch dữ liệu miễn phí (`tools/`)

- **Từ dự án Lilyzono đã biên tập (`.lzp` v2):**
  ```powershell
  python -m tools.import_lzp import path/to/chapter.lzp --output data/raw/from_lzp.jsonl
  ```
- **Tạo cặp DPO từ bản dịch thô vs bản sửa tay trong Lilyzono:**
  ```powershell
  python -m tools.import_lzp dpo-diff --draft raw.lzp --proofread fixed.lzp --output data/dpo/pairs.jsonl
  ```
- **Lọc hội thoại song ngữ mở (TSV/JSONL):**
  ```powershell
  python -m tools.import_corpus path/to/opus_ja_vi.tsv --output data/raw/corpus.jsonl
  ```
- **Distill từ endpoint miễn phí (Google AI Studio / OpenRouter `:free` / `llama-server`):**
  ```powershell
  python -m tools.distill_free path/to/raw_ja.jsonl --output data/distilled/distilled.jsonl --model <free-model-id> --rpm 10 --daily-limit 200
  ```

### 2. Huấn luyện trên Kaggle Miễn Phí (30 giờ GPU/tuần) & Xuất GGUF

- Mở [notebooks/01_train_hymt3_kaggle.ipynb](notebooks/01_train_hymt3_kaggle.ipynb) trên Kaggle (GPU T4) hoặc Google Colab để fine-tune QLoRA 4-bit (`Hy-MT3 1.8B` cho trình duyệt `wllama 4` hoặc `Hy-MT3 7B` cho Koharu/CLI), gộp trọng số qua `tools/merge_and_export_gguf.py`, chuyển đổi sang `Q4_K_M` / `Q8_0` và đẩy lên Hugging Face.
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
python manga_data.py
python -m unittest discover -s tests -v
```
