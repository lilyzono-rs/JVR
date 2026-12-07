# JVR Role V3 · thử nghiệm cục bộ

Mục tiêu của lượt thử nghiệm là khớp chuỗi đại từ ở 30/37 đoạn trên 14 trang kiểm tra. Kết quả cao nhất của lượt chạy là 14/37, với JSON hợp lệ ở cả 14 trang. Checkpoint Role V3 được giữ cục bộ để tiếp tục đánh giá.

## Kết quả

| Phương án | Khớp đại từ | JSON hợp lệ |
| --- | ---: | ---: |
| JVR v3 gốc, từng trang, mốc Role V2 | 7/37 | 14/14 |
| Role V2, có gợi ý tiếng Nhật và bản dịch các trang trước, mốc lịch sử | 15/37 | 13/14 |
| Role V3, thoại từng trang và hồ sơ nhân vật | 9/37 | 13/14 |
| Role V3, thêm thoại gốc ở các trang kề | 6/37 | 14/14 |
| Qwen3.5-9B Q4_K_M, thoại từng trang và ví dụ từ tập train | 11/37 | 14/14 |
| Qwen3.5-9B Q4_K_M, suy vai từ ảnh và thoại gốc ở các trang kề | 14/37 | 14/14 |

Phép chấm so sánh thứ tự xuất hiện của tám từ `anh`, `em`, `chị`, `tớ`, `cậu`, `mình`, `tôi` và `bạn` trong từng đoạn có đại từ tham chiếu. Phép chấm bỏ qua hoa thường. Một trang hợp lệ có đủ mã bóng thoại và giá trị dịch là chuỗi có nội dung.

Role V3 tiếp tục từ adapter Role V2 bằng QLoRA NF4 trên RTX 4060 Laptop 8 GB. Mỗi epoch dùng 119 mẫu xây dựng từ 22 trang gắn nhãn vai và 32 mẫu manga bổ sung. Điểm validation khi dịch từng trang là 7/15 ở epoch 1 và 1/15 ở epoch 2. Epoch 1 được chọn để chấm test.

Quy trình Qwen3.5-9B dùng ảnh đánh mã bóng, thoại Nhật ở tối đa hai trang trước và một trang sau, cùng ví dụ truy xuất từ tập train. Lượt suy vai xác định người nói, người nghe, chủ thể hành động và nghĩa câu trước khi dịch. Cấu hình được chọn đạt 10/15 trên validation. Cả hai quy trình dùng các trang test để chấm đầu ra, với bản dịch tham chiếu và nhãn vai xác minh giữ trong bộ chấm.

## Chạy lại

Mã trong [thư mục thử nghiệm](../experiments/jvr_role_local) nhận các đường dẫn cục bộ qua tham số. Chuẩn bị Python với [requirements.txt](../requirements.txt), PyTorch CUDA cho Role V3 và Pillow 10.1 trở lên cho ảnh. Lượt thử dùng llama.cpp build 13026 trên Vulkan. Chỉ định thiết bị qua `--device` theo kết quả `llama-server --list-devices`.

Thư mục dữ liệu riêng gồm `corpus-v2-bundle.json` và `ja-pages.json`. Chế độ dùng ảnh cần thêm ảnh gốc `ocr-*/<page-id>.webp` và bảng ánh xạ mã bóng trong `prepare_colab.py`. Thêm `prepare_role_v2.py` khi chấm `extra_test`. Các tệp đầu ra theo từng đoạn được lưu trong thư mục cục bộ `runs/` mặc định.

Chuẩn bị Qwen3-4B-Instruct-2507 tại revision `cdbee75f17c01a7cc42f958dc650907174af0554` và adapter Role V2 từ lượt Colab trước. Huấn luyện và chấm validation từng checkpoint trước khi chọn.

```powershell
python experiments/jvr_role_local/train_local.py --data-dir $data --base $qwen4 --adapter $roleV2 --epochs 2 --eval valid --modes cold story guided-story --name role-v3-ep2
python experiments/jvr_role_local/train_local.py --data-dir $data --base $qwen4 --adapter runs/jvr-role-local/role-v3-local/epoch-1 --eval valid --modes cold story guided-story --name role-v3-ep1
python experiments/jvr_role_local/train_local.py --data-dir $data --base $qwen4 --adapter runs/jvr-role-local/role-v3-local/epoch-1 --eval test --modes cold story --name role-v3-test
```

Chấm quy trình ảnh với `Qwen3.5-9B-Q4_K_M.gguf` và `mmproj-F16.gguf` từ cùng revision đã ghim. Trên Windows, đặt `$font` thành đường dẫn tới `arialbd.ttf` để dùng cách đánh dấu ảnh của lượt chạy. [Revision Qwen3.5-9B GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/3885219b6810b007914f3a7950a8d1b469d598a5)

```powershell
python experiments/jvr_role_local/evaluate_local.py --data-dir $data --server $llamaServer --model $qwen9 --mmproj $mmproj --font $font --ctx 5120 --methods reason-story --split valid --name qwen-bounded
python experiments/jvr_role_local/evaluate_local.py --data-dir $data --server $llamaServer --model $qwen9 --mmproj $mmproj --font $font --ctx 5120 --methods reason-story --split test --name qwen-bounded-locked
```
