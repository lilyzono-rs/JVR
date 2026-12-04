# Manga Nhật → Việt

Thử nghiệm fine-tune **Hy‑MT3 7B** để dịch lời thoại, lời dẫn và hiệu ứng âm thanh trong manga sang tiếng Việt. Đầu vào là chữ Nhật đã có từ OCR hoặc bản chép tay, sắp theo thứ tự đọc của một trang. Đầu ra là JSON giữ nguyên mã từng vùng chữ. Hai trang gần nhất cung cấp ngữ cảnh cho tên, thuật ngữ và cách xưng hô.

Model nền được ghim tại [checkpoint Tencent Hy‑MT3 7B](https://huggingface.co/tencent/Hy-MT3-7B/tree/769b1a2c00af445807aa1b623a43f21549b9feae) theo giấy phép Apache 2.0.

## Dữ liệu thử

Hai tệp JSONL trong `data/` chứa các cảnh thoại tự viết cho dự án. Mỗi dòng là một cảnh gồm nhiều trang. Trên từng trang, các mảng `ja` và `vi` ghép theo vị trí và có cùng số vùng chữ.

| Tập | Cảnh | Trang | Vùng chữ |
| --- | ---: | ---: | ---: |
| Huấn luyện | 10 | 30 | 67 |
| Đánh giá | 4 | 12 | 27 |

Các cảnh được tách trước theo tình huống. Khi huấn luyện, model thấy bản Việt tham chiếu của các trang trước. Khi đánh giá, model dùng chính bản dịch vừa tạo để kiểm tra xem cách xưng hô và thuật ngữ có được giữ qua nhiều trang hay không.

## Kiểm tra model nền

```powershell
python manga_data.py
llama-server -m path/to/Hy-MT3-7B-Q4_K_M.gguf --alias hy-mt3-7b --host 127.0.0.1 --port 8787 -ngl 99 -c 4096
```

Trong terminal khác, chạy:

```powershell
python evaluate.py --model hy-mt3-7b --output runs/gguf-baseline.json
```

Kết quả của [lượt thử GGUF gốc](reports/gguf-baseline.json) có đủ mã vùng ở **12/12 trang** và đủ **27/27 vùng**. Khi đọc bản dịch, câu `痛かったの、もしかしてそっち？` trở thành “Đau à, chẳng lẽ là bên đó hả?” dù hai trang trước đã xác lập cặp *chị–em*. Tiếng chuông `ゴーン` được phiên âm thành “Ko-on”. Hai trường hợp này cho thấy vì sao cần đọc lời thoại và SFX bên cạnh việc kiểm tra JSON. Các bộ đếm trùng nguyên văn chỉ hỗ trợ đối chiếu vì một câu có thể có nhiều bản dịch đúng.

## Fine-tune LoRA

Môi trường thử dùng Python 3.12, PyTorch với CUDA và phiên bản thư viện trong `requirements.txt`. Checkpoint để huấn luyện chiếm khoảng 15 GB dung lượng đĩa. Lần chạy mặc định tải trọng số Tencent nếu cache chưa có.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py --output runs/pilot --steps 30
```

Nếu đã tải checkpoint đúng revision vào một thư mục, thêm `--model-dir <thư_mục_checkpoint>`. Lệnh lưu kết quả của model nền, loss từng bước, adapter LoRA và kết quả sau huấn luyện trong thư mục đầu ra mới. Hai lần đánh giá trong `train.py` dùng cùng trọng số nền lượng tử NF4 và cùng cấu hình sinh văn bản.

Trên Windows, loader ánh xạ từng trọng số ở chế độ chỉ đọc để giảm bộ nhớ cam kết khi nạp checkpoint. Nếu hệ thống vẫn báo lỗi cấp phát CUDA trong lúc nạp, hãy kiểm tra bộ nhớ cam kết đang dùng trước khi chạy lại.

Bộ thoại nhỏ này dùng để kiểm tra quy trình huấn luyện và tích hợp. Đánh giá chất lượng dịch cần tập độc lập lớn hơn và biên tập viên đọc đối chiếu tiếng Nhật.
