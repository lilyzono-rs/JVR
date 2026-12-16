# JVR‑7 · Dịch manga Nhật–Việt và Anh–Việt ngoại tuyến

JVR‑7 dùng một GGUF Gemma 4 cho hai chiều dịch **Nhật → Việt** và **Anh → Việt**, có nhãn xưng hô và bảng tên. Dịch bằng llama.cpp trên máy, không dùng API đám mây hay AI biên tập bên ngoài. [Benchmark](../reports/jvr-7-benchmark.md) chỉ đo Nhật → Việt; Anh → Việt đã chạy thử ngoại tuyến, chưa có điểm tương đương.

## Cài đặt

1. Cài Python 3.12 (kèm Tk cho cửa sổ Windows) và `llama-server` hỗ trợ `gemma4` (đã thử build 12919). Đưa `llama-server` vào `PATH`, hoặc đặt `JVR_LLAMA_SERVER` là đường dẫn tới chương trình đó.
2. Tải bản GGUF từ [surinatheworld/JVR](https://huggingface.co/surinatheworld/JVR) (trọng số gốc Google/Unsloth, không nằm trong repo, xem [PROVENANCE.json](release/PROVENANCE.json)) chỉ với 1 lệnh từ gốc repo:

   ```powershell
   # JVR 7 (~15,8 GB · RAM ≥ 24 GB · chất lượng cao nhất)
   python jvr7/download_model.py

   # Hoặc JVR 7 Lite (~4,2 GB · RAM ≥ 8 GB · nhẹ cho máy phổ thông)
   python jvr7/download_model.py --lite
   ```

   Hoặc mở [Tai-Model-JVR-7.cmd](Tai-Model-JVR-7.cmd) trên Windows để tải bản JVR 7. Script hỗ trợ tải tiếp nếu rớt mạng (HTTP Range), kiểm tra tự động mã băm [SHA256SUMS.txt](release/SHA256SUMS.txt) / [PROVENANCE.json](release/PROVENANCE.json) và tạo sẵn `release/default.json`. Các tùy chọn hữu ích: `--lite` (tải bản Lite ~4,2 GB), `--dir PATH` (chọn thư mục lưu), `--check` (xem link & mã băm), `--verify-only` (kiểm tra lại tệp đã tải).
3. Nếu đã có GGUF ở thư mục khác, đặt `JVR_MODEL` trỏ tới GGUF đó, hoặc sao chép [default.example.json](release/default.example.json) thành `release/default.json` và sửa trường `model` (đường dẫn tương đối tính từ thư mục `jvr7`). Đã thử trên Windows, RTX 4060 8 GiB + RAM 24 GB với `--cpu-moe`.

## Mini MT tùy chọn (bản nháp)

Ứng dụng nhận thêm [Hy-MT3-1.8B-Q8_0.gguf](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/tree/02969629feae5b30a9c084179517a5de188f8862) trong `jvr7/models` hoặc bộ nhớ đệm Hugging Face tiêu chuẩn ở đúng revision. Đây là model Tencent nguyên bản (1,91 GB, SHA-256 `03e246991a57d31fe01ac203331e032eabd327ffd0098e570411b811f6119af8`), **không** phải LoRA của Qwen. Tệp trọng số không được đóng gói trong repo. Tuân theo giấy phép của model gốc.

Chế độ Mini MT xử lý vai người nói và bảng tên, giữ số dòng, thử lại khi lỗi cấu trúc. So sánh 4 cấu hình trên cùng bộ 160 bóng Nhật–Việt: `en` 4,66; `zh` 4,72; `dialogue` 4,88; `context` 4,72. Tên cấu hình chỉ cách viết chỉ dẫn. Mỗi bóng lấy trung vị của 3 phiếu AI ẩn tên (0–2), điểm trung bình nhân 5. Chọn `dialogue` cho Nhật–Việt và `en` cho Anh–Việt (chỉ thử chức năng). Vì được chọn trên chính bộ này, kết quả không phải kiểm thử độc lập. Cấu hình Nhật–Việt tốt nhất: 43 bóng lỗi nặng, 78 cần sửa, 39 dùng được nguyên câu. Dùng JVR 7 khi ưu tiên chất lượng.

## Dùng ứng dụng

Mở [Mo-JVR-7.cmd](Mo-JVR-7.cmd) trên Windows. Chọn **Nhật → Việt** hoặc **Anh → Việt**. Nhập mỗi bóng thoại một dòng và ngăn cảnh bằng dòng trống. Ví dụ: `[em/anh]` nghĩa là người nói xưng em, gọi người nghe là anh. Bảng tên nhận dạng `Alex=Alex; 凪=Nagi`. Bấm **Dịch ngoại tuyến** và đối chiếu trước khi lưu.

### CLI (PowerShell, chạy từ gốc repo)

```powershell
$env:PYTHONUTF8 = '1'
Get-Content source-ja.txt -Raw -Encoding UTF8 | python jvr7/runner.py --lang ja
Get-Content source-en.txt -Raw -Encoding UTF8 | python jvr7/runner.py --lang en
```

Có thể truyền đường dẫn GGUF rõ ràng bằng `--model`. Sau khi có trọng số, ứng dụng chỉ trò chuyện với tiến trình `llama-server` con trên loopback. Nếu một lượt suy luận không trả đúng định dạng, nó gọi lại chế độ nhanh của cùng GGUF, không gọi model khác. Dịch theo ngữ cảnh chậm hơn bản nhanh; trên 160 bóng Nhật–Việt, lượt suy luận mất khoảng 14 phút 27 giây trên máy thử.
