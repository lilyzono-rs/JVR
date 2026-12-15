# Hợp đồng Prompt & Tích hợp: Koharu + Lilyzono

Tài liệu này mô tả chuẩn kỹ thuật chính xác để một model GGUF Nhật → Việt duy nhất chạy mượt trên cả **Koharu** (`koharu-rs/koharu`) và **Lilyzono** ([lilyzono.pages.dev](https://lilyzono.pages.dev/)).

## 1. So sánh hai runtime

| Thành phần | Koharu (`koharu-rs/koharu`) | Lilyzono (Web `wllama 4` + CLI `translate_index.py`) |
| --- | --- | --- |
| Runtime | `llama.cpp` / `candle` qua `koharu-llm` | Web: `wllama 4.0.0` (WebGPU + WASM); CLI: `llama-server` |
| Định dạng trọng số | GGUF (ghim commit SHA trên Hugging Face) | Web: 1 tệp GGUF `Q4_K_M`; CLI: GGUF qua `llama-server` |
| Kích thước hợp lý | **7B `Q4_K_M`** (~4.5 GB) hoặc **1.8B `Q4_K_M`** (~1.35 GB) | Web: **1.8B `Q4_K_M`** (~1.35 GB) cho máy 8 GB RAM; CLI: **7B `Q4_K_M`** |
| Khóa JSON theo trang | `"1"`, `"2"` (đệm `0` cùng độ rộng: `"01"`..`"12"`) | `"B001"`, `"B002"`, ... |
| Cấu trúc JSON | Object khóa = số thứ tự đọc | Object khóa = `B001`..`Bnnn` |
| Ngữ cảnh nhiều trang | Các trang trước dưới dạng luân phiên `user` / `assistant` | Tối đa 4 trang trước, giới hạn 4500 ký tự |
| Tham số sinh mặc định | Hy-MT3: `temperature=0.7, top_p=0.6, top_k=20, repeat_penalty=1.05` (hoặc `0.0` khi JSON strict) | `temperature=0` (hoặc `0.7 / 0.6 / 20 / 1.05` với Hy-MT3), `response_format: json_schema` |

## 2. Format Prompt kép (`--style mixed`)

`manga_data.py` hỗ trợ cả hai chuẩn thông qua `prompt_for(..., style="koharu" | "lilyzono")`:

- **`koharu`**:
  - System prompt gốc từ `koharu-rs/koharu` (`crates/koharu-pipeline/src/stages/translate/mod.rs`), cộng thêm `Glossary:` và hướng dẫn người dùng nếu có.
  - Khóa `"1"`, `"2"` (đệm `0` khi số vùng >= 10).
- **`lilyzono`**:
  - System prompt chuẩn từ `web/frontend/translation/index-page.ts` và `tools/translate_index.py`, gồm quy tắc giữ nhất quán đại từ nhân xưng tiếng Việt trong từng panel và giữa các trang, nhóm panel (`Panel grouping (reading order)`), vùng SFX (`Off-bubble sound effects or scene text keys`), `[Chapter recurring terms]`, và `[Hard Constraint]`.
  - Khóa `"B001"`, `"B002"`, ...

Khi huấn luyện với `train.py --style mixed`, mỗi trang trong dữ liệu sẽ sinh ra cả lượt mẫu Koharu và lượt mẫu Lilyzono để một bộ trọng số LoRA học đồng thời cả hai giao thức.

## 3. Tiêu chí kiểm tra chất lượng (`validate_translation`)

Mọi bản dịch (khi distill dữ liệu hay đánh giá bằng `evaluate.py`) đều được kiểm tra qua các điều kiện của cả Koharu (`turn.rs`) và Lilyzono (`index-page.ts`):

1. **JSON hợp lệ & không trùng khóa** (tự động gỡ code fence nếu cần khi chấm).
2. **Khớp 100% tập khóa đầu vào**, không giá trị rỗng.
3. **Không sót chữ Kana** (`[\u3041-\u3096\u30a1-\u30fa\u31f0-\u31ff\uff66-\uff9f]`).
4. **Không rò chữ Hán CJK** (`[\u4e00-\u9fff]`).
5. **Không lặp trang trước** (`echoed >= 2` và `2 * echoed >= len(keys)`).
6. **Không lặp ký tự/cụm từ vô tận** (lỗi thường gặp khi chạy `Q4_K_M`).
7. **Tuân thủ Glossary** (khi cảnh có trường `glossary`).
