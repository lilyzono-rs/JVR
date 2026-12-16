# JVR Mini — thử nghiệm offline Nhật → Việt

Dùng **hai tệp**: Qwen2.5-3B-Instruct Q4_K_M và LoRA JVR Mini riêng (không phải model đã gộp). Không có trọng số hay đề đánh giá nào được đẩy lên repo. Kết quả với GGUF không thay thế kết quả BF16 trong Colab. Hãy kiểm tra giấy phép của model nền trước khi phân phối.

## Chuẩn bị

Từ thư mục gốc JVR, dùng Python 3.12 và `llama-server` có hỗ trợ Qwen2 và LoRA. Thư mục `adapter-best` cần có `adapter_config.json` và `adapter_model.safetensors` từ **cùng checkpoint**. Công cụ chuyển đổi chỉ dành cho LoRA chuẩn trên 36 lớp Qwen2.5-3B-Instruct, cả 7 phép chiếu mỗi lớp.

```powershell
python -m pip install gguf safetensors numpy
python scripts/mini_adapter.py runs/adapter-best runs/mini-lora.gguf
```

Model nền tham chiếu: [Qwen/Qwen2.5-3B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe), `qwen2.5-3b-instruct-q4_k_m.gguf`, SHA-256 `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d`.

## Cấu hình GPU

Trên RTX 4060 Laptop với Vulkan và llama.cpp build 13171, bật Flash Attention gây đầu ra lạc đề trong thử nghiệm đối chứng ngắn, kể cả khi bộ nhớ đệm KV là FP16. Với Mini, dùng `--flash-attn off -ctk f16 -ctv f16`. Không suy rộng kết luận này sang các backend khác. JVR 7 không dùng adapter nên giữ cấu hình cũ.

## So sánh trên văn bản riêng

Lưu đầu vào UTF-8 vào `runs/scenes.json`. Mỗi cảnh là một đối tượng. Mỗi dòng trong `text` là một bóng thoại. `[em/anh]` nghĩa là người nói xưng em, gọi người nghe là anh. Không đưa bản dịch tham khảo vào dữ liệu đầu vào.

```json
[{"group":"pilot","glossary":"雪乃=Yukino","text":"[em/anh] 雪乃のメモ、読んだ？\n[anh/em] まだだよ。"}]
```

```powershell
python scripts/mini_offline.py --base runs/qwen2.5-3b-instruct-q4_k_m.gguf --adapter runs/mini-lora.gguf --input runs/scenes.json --out runs/paired.json
```

- `--mode both` (mặc định) chạy hai chế độ độc lập, cùng trọng số và đầu vào. `alpha` dùng phạt lặp 1,15 và JSON không ràng buộc. `precision` dùng phạt lặp 1,0, nhắc giữ nghĩa, giới hạn ký tự và thứ tự khóa JSON bằng ngữ pháp, thử lại tối đa một lần nếu phát hiện lỗi. Đây là so sánh cả cấu hình, không tách riêng tác dụng từng thay đổi.
- Hai chế độ chỉ dùng nhãn vai, bảng tên và văn bản của cảnh. Tối đa 4 bóng mỗi nhóm. Lịch sử được xóa giữa các cảnh. Dòng bị lỗi cấu trúc giữ chỗ trống để không làm lệch thứ tự khi chấm.
- `--mode precision` chỉ chạy cấu hình mới. Đọc `precision[].lines` và `trace` để kiểm tra kết quả. Không suy ra độ chính xác ngữ nghĩa từ JSON hợp lệ. Chỉ dùng dữ liệu kiểm thử để đánh giá, không đưa bản dịch tham chiếu vào prompt.
- Chấm mù: 0 = sai nghĩa, sai chủ thể hoặc mất câu; 1 = đúng ý chính nhưng cần sửa; 2 = đúng và tự nhiên. Lấy trung vị của ba phiếu cho từng bóng, tính trung bình trên **toàn bộ** bóng rồi nhân 5. Không tự loại các dòng bỏ trống.
