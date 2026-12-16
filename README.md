# JVR — Model & Pipeline Dịch Manga Nhật–Việt, Anh–Việt

**Ngôn ngữ:** Tiếng Việt · [English](README.en.md)

**JVR** là dự án model và bộ công cụ mã nguồn mở chuyên dịch manga/comic **Nhật → Việt** và **Anh → Việt**, ưu tiên lời thoại tự nhiên, xưng hô đúng vai và tên riêng nhất quán. Người dùng có thể dịch trực tiếp trên trình duyệt tại [Lilyzono](https://lilyzono.pages.dev/), chạy ngoại tuyến qua `llama.cpp` ([jvr7/](jvr7/)), hoặc tự huấn luyện bản gọn nhẹ bằng pipeline **Rust + PyTorch**.

---

## 1. JVR‑7 & JVR‑7 Lite (Dùng ngay)

Hai phiên bản GGUF Gemma 4 được lưu trữ chung tại Hugging Face [`surinatheworld/JVR`](https://huggingface.co/surinatheworld/JVR), hỗ trợ cả **Nhật → Việt** (đã đo trên 160 bóng thoại) và **Anh → Việt** (đã kiểm thử ngoại tuyến, chưa benchmark quy mô lớn). Không cần API ngoài hay AI biên tập thứ hai khi dịch.

| Phiên bản | Dung lượng | RAM khuyến nghị | Điểm 160 bóng *(Nhật→Việt)* | Lệnh tải 1 bước |
| --- | ---: | ---: | ---: | --- |
| **JVR 7 Lite** (`Gemma 4 E4B QAT`) | **~4,2 GB** (`3,93 GiB`) | ≥ 8 GB | 6,06 / 10 *(6,25 bộ mới)* | `python jvr7/download_model.py --lite` |
| **JVR 7** (`Gemma 4 26B A4B`) | **~15,8 GB** (`15,78 GiB`) | ≥ 24 GB | **8,25 / 10** *(8,75 bộ mới)* | `python jvr7/download_model.py` |

| Bộ thoại Nhật → Việt *(JVR‑7 26B)* | Điểm AI chấm mù |
|---|---:|
| `old40` | 8,75 |
| `new40` | 8,00 |
| `fresh40` | 7,50 |
| **`unseen40` (bộ mới)** | **8,75** |
| **Tổng 160 bóng** | **8,25/10** |

> **Nguồn gốc minh bạch:** Cả hai tệp GGUF là trọng số gốc lượng tử hóa từ Google ([`gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it), [`gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it)) và Unsloth ([`26B GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF), [`E4B QAT GGUF`](https://huggingface.co/unsloth/gemma-4-E4B-it-qat-GGUF)). Điểm số là đánh giá ẩn danh bằng AI trên 160 bóng Nhật→Việt, chưa phải chấm của dịch giả người thật và không áp dụng cho Anh→Việt.

### Chạy ngoại tuyến (Windows / CLI)

1. Cài `llama-server` (`llama.cpp` hỗ trợ `gemma4`) và Python 3.12.
2. Tải GGUF và tự kiểm tra SHA‑256 chỉ với 1 lệnh (hoặc mở [Tai-Model-JVR-7.cmd](jvr7/Tai-Model-JVR-7.cmd) trên Windows):

   ```powershell
   python jvr7/download_model.py          # JVR 7 (~15,8 GB)
   python jvr7/download_model.py --lite   # hoặc JVR 7 Lite (~4,2 GB)
   ```

3. Mở [Mo-JVR-7.cmd](jvr7/Mo-JVR-7.cmd) để dùng giao diện desktop, hoặc gọi CLI:

   ```powershell
   $env:PYTHONUTF8 = '1'
   Get-Content source-ja.txt -Raw -Encoding UTF8 | python jvr7/runner.py --lang ja
   Get-Content source-en.txt -Raw -Encoding UTF8 | python jvr7/runner.py --lang en
   ```

Chi tiết xem [jvr7/README.md](jvr7/README.md), [báo cáo benchmark](reports/jvr-7-benchmark.md) và [jvr7/release/PROVENANCE.json](jvr7/release/PROVENANCE.json).

---

## 2. JVR Mini (`Qwen2.5-3B-Instruct`, ~1,9 GB) — Tự huấn luyện song ngữ

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lilyzono-rs/JVR/blob/main/notebooks/04_train_jvr_mini_qwen25_3b_bilingual.ipynb)

Để huấn luyện model gọn nhẹ hơn nữa (**~1,9 GB `Q4_K_M`**) cho cả **Nhật → Việt** và **Anh → Việt**:

1. Mở [notebooks/04_train_jvr_mini_qwen25_3b_bilingual.ipynb](notebooks/04_train_jvr_mini_qwen25_3b_bilingual.ipynb) trên **Google Colab (T4 / L4 / A100)** hoặc **Kaggle (T4 / P100)** — tự chọn `bf16` khi VRAM ≥ 22 GiB hoặc `nf4` QLoRA trên GPU 16 GB.
2. Trên Colab, đợi `Drive verified` ở ô 1. Mặc định dùng 145 cảnh gốc và [16 cảnh bổ sung](data/train_teacher_v1.jsonl) (8 Nhật, 8 Anh; 32 trang, 66 bóng thoại và hiệu ứng). JVR 7 26B dịch nháp ngoại tuyến, AI đối chiếu và sửa lại, chưa được dịch giả thẩm định. Tắt `USE_TEACHER_V1` để so sánh với dữ liệu gốc; OPUS tùy chọn dùng từng cặp độc lập. Notebook so sánh base với adapter SFT có loss thấp nhất trên 35 cảnh validation dùng để chọn checkpoint, không phải tập kiểm thử độc lập. Trang sai JSON bị tính trượt tất cả tiêu chí xưng hô và thuật ngữ. DPO chỉ dùng để so sánh, mặc định tắt. Duyệt bản dịch ô 6 trước khi nhập mã SFT để xuất GGUF ở ô 7; không tự đăng lên Hub.

   Drive lưu ở `MyDrive/JVR-Mini-Backups/<MODEL_NAME>/`. Chạy lại cùng cấu hình để dùng lại giai đoạn đã hoàn tất và khớp SHA-256. Các bản `intermediate/` chỉ chứa adapter và tiến độ, không có trạng thái optimizer. Nếu tắt Drive hoặc dùng Kaggle, tự tải kết quả trước khi mất phiên.
3. *(Tùy chọn)* Chưng cất thêm dữ liệu từ **JVR‑7 (26B)** chạy cục bộ bằng [scripts/distill_from_jvr7.py](scripts/distill_from_jvr7.py):

   ```powershell
   python scripts/distill_from_jvr7.py --input data/raw/scenes.jsonl --output data/distilled/from_jvr7.jsonl --lang ja --local-model jvr7/models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf --temperature 0
   ```

4. [Chạy Mini offline và so sánh cách sinh](docs/mini-offline.md) trên cùng model Q4_K_M và adapter LoRA. Đây là quy trình thử nghiệm, không phải bản model phát hành.

5. Trên máy Windows có GPU VRAM 8 GB (đã cài PyTorch CUDA + `requirements.txt`):

   ```powershell
   python train.py --preset qwen2.5-3b --bilingual --style all --eval-style jvr-v3 --lock-pronouns --optimizer paged_adamw_8bit --auto-truncate-history --epochs 2 --output runs/jvr-mini
   ```

---

## 3. Dữ liệu & Kiến trúc Rust + PyTorch

- **Dữ liệu chuẩn hóa (`data/`)**:
  - **Nhật → Việt**: 110 cảnh huấn luyện (`data/train*.jsonl`) + 25 cảnh đánh giá (`data/eval.jsonl`, `data/eval_extended.jsonl`).
  - **Anh → Việt**: 35 cảnh huấn luyện (`data/train_en_vi.jsonl`) + 10 cảnh đánh giá (`data/eval_en_vi.jsonl`).
  - Từ điển **100+ SFX** ([data/sfx_lexicon.json](data/sfx_lexicon.json)) và cẩm nang xưng hô ([docs/vietnamese-translation-guide.md](docs/vietnamese-translation-guide.md)).
- **Tầng Rust (`src/`)**: phân loại 15 ngôi xưng hô tiếng Việt (`pronouns.rs`), lọc lặp từ / lọt romaji / dấu câu (`validate.rs`), khai thác OPUS (`opus.rs`), xuất SFT/DPO (`sft.rs`, `dpo.rs`) tương thích [Koharu](https://github.com/koharu-rs/koharu) & [Lilyzono](https://lilyzono.pages.dev/) ([docs/koharu-lilyzono-contract.md](docs/koharu-lilyzono-contract.md)).
- **Tầng Python (`manga_data.py`, `train.py`)**: chuẩn bị prompt đa phong cách, khai thác OPUS song ngữ (`ja`/`en`), tổng hợp cặp DPO song ngữ và chạy SFT + đánh giá held-out.

---

## 4. Kiểm thử & Giấy phép

```powershell
cargo test
cargo run -- stats --all
python -m unittest discover -s tests -v
python -m unittest discover -s jvr7 -v
```

Mã nguồn, script và tài liệu trong repo phát hành theo giấy phép **Apache License 2.0** (xem [LICENSE](LICENSE)). Thông tin nguồn gốc trọng số JVR‑7 / JVR‑7 Lite xem tại [jvr7/release/LICENSE.txt](jvr7/release/LICENSE.txt) và [jvr7/release/PROVENANCE.json](jvr7/release/PROVENANCE.json).
