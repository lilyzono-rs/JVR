# JVR‑7 · Benchmark Nhật → Việt ngoại tuyến

So sánh hai chế độ của cùng một GGUF Gemma 4 26B A4B UD‑Q4_K_M. Cả hai dịch ngoại tuyến bằng llama.cpp, không gọi API hoặc model biên tập khác. Bản suy luận bị giới hạn 768 token cho mỗi cụm tối đa 12 bóng. Máy đo: Windows, RTX 4060 8 GiB, RAM 24 GB, i7‑13650HX, llama.cpp build 12919 (`--cpu-moe`).

| Nhóm (40 bóng mỗi nhóm) | Nhanh | Suy luận |
|---|---:|---:|
| `old40` | 8,75 | 8,75 |
| `new40` | 7,50 | 8,00 |
| `fresh40` | 6,50 | 7,50 |
| `unseen40` — soạn sau khi khóa cấu hình | 6,875 | **8,75** |
| **Tổng 160 bóng** | **7,40625** | **8,25** |

Mỗi nhóm có ba lượt AI chấm ẩn tên trên thang 0–2. Điểm tổng bằng 5 lần trung bình các điểm trung vị từng bóng. Bản suy luận có 5 lỗi nặng, 46 bóng cần sửa và 109 bóng đạt mức 2; riêng `unseen40` có 0 lỗi nặng, 10 bóng cần sửa và 30 bóng đạt mức 2. Cả hai trả đủ 160 bóng. Thời gian sinh theo cảnh, gồm nạp đầu phiên: 216,11 giây (nhanh) và 867,18 giây (suy luận).

Trên 57 bóng phát triển, LoRA Hy‑MT3‑7B không được chọn vì tăng lỗi nặng. Ở vòng Gemma, tự rà chọn lọc không cải thiện điểm so với bản nhanh cùng lượt (7,28), còn suy luận giới hạn đạt 7,9825 so với 7,1930 trong lượt chấm cặp. Trọng số phát hành là Gemma đã lượng tử hóa, không dùng adapter thử nghiệm.

Điểm này chỉ áp dụng cho **Nhật → Việt**, chưa có đối chứng bằng dịch giả người thật. Không đo OCR hoặc chất lượng toàn chương. Riêng nhóm khó `fresh40` vẫn dưới 8/10. Chế độ Anh → Việt đã qua thử nghiệm chạy offline nhưng không được gán điểm của bộ Nhật → Việt.

[Điểm tổng hợp](jvr-7-scores.json) · [Cấu hình và nguồn GGUF](../jvr7/release/PROVENANCE.json) · [Hướng dẫn chạy](../jvr7/README.md)
