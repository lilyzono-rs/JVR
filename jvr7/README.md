# JVR‑7 · Dịch manga Nhật–Việt và Anh–Việt ngoại tuyến

JVR‑7 dùng một GGUF Gemma 4 cho hai chiều dịch **Nhật → Việt** và **Anh → Việt**, có nhãn xưng hô và bảng tên. Dịch bằng llama.cpp trên máy, không dùng API đám mây hay AI biên tập bên ngoài. [Benchmark](../reports/jvr-7-benchmark.md) chỉ đo Nhật → Việt; Anh → Việt đã chạy thử ngoại tuyến, chưa có điểm tương đương.

## Cài đặt

1. Cài Python 3.12 (kèm Tk cho cửa sổ Windows) và `llama-server` hỗ trợ `gemma4` (đã thử build 12919). Đưa `llama-server` vào `PATH`, hoặc đặt `JVR_LLAMA_SERVER` là đường dẫn tới chương trình đó.
2. Tải `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` từ [bản Unsloth đã kiểm thử](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/tree/c099eb48e663fd284577b04978a94ffccb261841). Tệp ~15,78 GiB, không nằm trong repo. Xem [nguồn và SHA‑256](release/PROVENANCE.json). Đã thử trên Windows, RTX 4060 8 GiB + RAM 24 GB với `--cpu-moe`.
3. Đặt GGUF trong `jvr7/models/`, hoặc đặt `JVR_MODEL` trỏ tới GGUF, hoặc sao chép [default.example.json](release/default.example.json) thành `release/default.json` và sửa trường `model`. Đường dẫn tương đối trong cấu hình tính từ thư mục `jvr7`.

## Dùng ứng dụng

Mở [Mo-JVR-7.cmd](Mo-JVR-7.cmd) trên Windows. Chọn **Nhật → Việt** hoặc **Anh → Việt**. Nhập mỗi bóng thoại một dòng và ngăn cảnh bằng dòng trống. Ví dụ: `[em/anh]` nghĩa là người nói xưng em, gọi người nghe là anh. Bảng tên nhận dạng `Alex=Alex; 凪=Nagi`. Bấm **Dịch ngoại tuyến** và đối chiếu trước khi lưu.

### CLI (PowerShell, chạy từ gốc repo)

```powershell
$env:PYTHONUTF8 = '1'
Get-Content source-ja.txt -Raw -Encoding UTF8 | python jvr7/runner.py --lang ja
Get-Content source-en.txt -Raw -Encoding UTF8 | python jvr7/runner.py --lang en
```

Có thể truyền đường dẫn GGUF rõ ràng bằng `--model`. Sau khi có trọng số, ứng dụng chỉ trò chuyện với tiến trình `llama-server` con trên loopback. Nếu một lượt suy luận không trả đúng định dạng, nó gọi lại chế độ nhanh của cùng GGUF, không gọi model khác. Dịch theo ngữ cảnh chậm hơn bản nhanh; trên 160 bóng Nhật–Việt, lượt suy luận mất khoảng 14 phút 27 giây trên máy thử.
