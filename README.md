# JVR — Model & Pipeline Dịch Manga Nhật–Việt, Anh–Việt

**Ngôn ngữ:** Tiếng Việt · [English](README.en.md)

**JVR** là dự án model và bộ công cụ mã nguồn mở chuyên dịch manga/comic **Nhật → Việt** và **Anh → Việt**, ưu tiên lời thoại tự nhiên, xưng hô đúng vai và tên riêng nhất quán. Người dùng có thể dịch trực tiếp trên trình duyệt tại [Lilyzono](https://lilyzono.pages.dev/), chạy ngoại tuyến qua `llama.cpp` ([jvr7/](jvr7/)), hoặc tự huấn luyện bản gọn nhẹ bằng pipeline **Rust + PyTorch**.

---

## 1. JVR 7 · Quality / Fast

Hai chế độ dùng chung một GGUF Gemma 4 26B đã xác minh. Ứng dụng và CLI chỉ giữ chế độ đạt từ 7/10 trên bộ 160 bóng Nhật → Việt.

| Phiên bản | Dung lượng | RAM khuyến nghị | Điểm 160 bóng *(Nhật→Việt)* | Tải / tùy chọn CLI |
| --- | ---: | ---: | ---: | --- |
| JVR 7 Quality (mặc định) | 15,78 GiB | ≥ 24 GB | 8,25 / 10 | `python jvr7/download_model.py` |
| JVR 7 Fast | cùng tệp | ≥ 24 GB | 7,41 / 10 | `--variant g4_fast` |

| Bộ thoại Nhật → Việt *(JVR‑7 26B)* | Điểm AI chấm mù |
|---|---:|
| `old40` | 8,75 |
| `new40` | 8,00 |
| `fresh40` | 7,50 |
| **`unseen40` (bộ mới)** | **8,75** |
| **Tổng 160 bóng** | **8,25/10** |

> Trọng số [Gemma 4 26B](https://huggingface.co/google/gemma-4-26B-A4B-it) lượng tử hóa bởi [Unsloth](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF). AI chấm ẩn tên, không phải dịch giả. Anh → Việt chỉ mới chạy thử.

### Chạy ngoại tuyến (Windows / CLI)

1. Cài `llama-server` (`llama.cpp` hỗ trợ `gemma4`) và Python 3.12.
2. Tải GGUF và tự kiểm tra SHA‑256 chỉ với 1 lệnh (hoặc mở [Tai-Model-JVR-7.cmd](jvr7/Tai-Model-JVR-7.cmd) trên Windows):

   ```powershell
   python jvr7/download_model.py          # JVR 7 (~15,8 GB)
   ```

3. Mở [Mo-JVR-7.cmd](jvr7/Mo-JVR-7.cmd) để dùng giao diện desktop, hoặc gọi CLI:

   ```powershell
   $env:PYTHONUTF8 = '1'
   Get-Content source-ja.txt -Raw -Encoding UTF8 | python jvr7/runner.py --lang ja
   Get-Content source-en.txt -Raw -Encoding UTF8 | python jvr7/runner.py --lang en
   ```

Chi tiết xem [jvr7/README.md](jvr7/README.md), [báo cáo benchmark](reports/jvr-7-benchmark.md) và [jvr7/release/PROVENANCE.json](jvr7/release/PROVENANCE.json).

---

## 2. Tiêu chuẩn phát hành

Ứng dụng, CLI và trình tải chỉ dùng model 26B đã kiểm định. Quality là mặc định; Fast dùng cùng trọng số. Các thử nghiệm huấn luyện cũ không còn thuộc bản phát hành.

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

Mã nguồn, script và tài liệu trong repo phát hành theo giấy phép **Apache License 2.0** (xem [LICENSE](LICENSE)). Thông tin nguồn gốc trọng số JVR‑7 xem tại [jvr7/release/LICENSE.txt](jvr7/release/LICENSE.txt) và [jvr7/release/PROVENANCE.json](jvr7/release/PROVENANCE.json).
