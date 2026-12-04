# Chuẩn dịch Manga Nhật → Việt

Tài liệu này tổng hợp các quy tắc bản địa hóa giúp model dịch manga Nhật sang tiếng Việt tự nhiên, nhất quán và sạch lỗi.

---

## 1. Ma trận đại từ xưng hô tiếng Việt

Tiếng Nhật thường lược chủ ngữ hoặc dùng chung `私 / 俺 / 僕 / 君 / お前 / あんた`. Khi chuyển sang tiếng Việt, bắt buộc chọn cặp đại từ khớp **vai vế, độ tuổi, mức độ thân thiết và bối cảnh**:

| Ngữ cảnh / Quan hệ | Cặp đại từ chuẩn | Lưu ý |
| --- | --- | --- |
| Bạn học thân, bạn đồng trang lứa | `tớ – cậu`, `mình – cậu`, `mình – bạn` | Không nhảy sang `tôi – bạn` giữa chừng |
| Bạn thân con trai / đối thủ giang hồ | `tao – mày` | Hợp với `てめえ / お前 / 俺` trong cảnh xô xát |
| Đàn em – Đàn anh / Đàn chị (`先輩`) | `em – anh`, `em – chị` | Tránh dịch máy thành `"Tiền bối"` trừ khi guide yêu cầu |
| Chị em / Anh em ruột | `em – chị`, `em – anh` | Giữ xuyên suốt cả khi câu Nhật lược chủ ngữ (`そっち` → `chị`/`em`) |
| Con – Bố / Mẹ / Ông / Bà | `con – mẹ/bố`, `cháu – ông/bà` | Luôn thêm `ạ` khi sắc thái lễ phép |
| Cấp dưới – Sếp / Người lớn hơn | `em – anh/chị`, `tôi – anh/sếp` | Giữ nhất quán trong cùng phòng ban |
| Fantasy / Cung đình | `thần – bệ hạ`, `ta – ngươi` | Kết hợp từ vựng cổ điển gọn nhẹ, không lạm dụng Hán-Việt nặng |
| Võ hiệp / Giang hồ cổ trang | `tại hạ – các hạ`, `lão phu – tiểu tử` | Giữ đúng khí chất nhân vật |
| **Người lạ / Chưa rõ vai vế** | **Lược đại từ** (`Xin hỏi...`, `Cảm ơn nhé`) | **Tuyệt đối không bịa** giới tính hay quan hệ khi ngữ cảnh chưa rõ |

---

## 2. Xử lý kính ngữ & tiểu từ cuối câu

- **`〜さん / 〜くん / 〜ちゃん`**: Bỏ hậu tố romaji khi xưng hô trực tiếp bằng tên nếu không cần thiết (`ミオ先輩` → `Anh Mio ơi`, `リコ` → `Riko`); không viết `Mio-san` hay `Riko-chan` trong thoại tiếng Việt thông thường.
- **Tiểu từ cuối câu**:
  - `〜よ` → `nhé`, `đấy`, `đó`, `mà`
  - `〜ね` → `nhỉ`, `nhé`, `ha`
  - `〜ぞ / 〜ぜ` → `đấy`, `nào`, `đây`
  - `〜じゃん` → `chứ gì`, `kìa`, `đấy thôi`
  - `〜もん` → `tại... mà`, `ấy chứ`

---

## 3. Dịch thành ngữ & khẩu ngữ tự nhiên

Không dịch từng chữ (word-for-word). Chuyển thẳng sang tương đương tự nhiên trong tiếng Việt:

- `猫の手も借りたい` → *bận tối mắt tối mũi / bận đến mức không kịp thở*
- `首を長くして待つ` → *ngóng dài cả cổ*
- `目が点になる` → *mắt chữ A mồm chữ O / đứng hình*
- `顔から火が出る` → *ngượng chín cả mặt*
- `足を引っ張る` → *kéo chân / ngáng đường*
- `口が堅い` → *kín tiếng / giữ mồm giữ miệng*
- `耳が痛い` → *nghe nhột quá / nói trúng tim đen*
- `肩の荷が下りる` → *trút được gánh nặng*

---

## 4. Bản địa hóa hiệu ứng âm thanh (SFX)

- **Tuyệt đối không phiên âm romaji** (`ゴーン` ≠ `Ko-on`/`Goon`, `ドキッ` ≠ `Doki`, `ガタン` ≠ `Gatan`, `シーン` ≠ `Shiin`).
- Tra cứu bộ từ điển chuẩn tại [data/sfx_lexicon.json](../data/sfx_lexicon.json).
- Nếu là tiếng động ngắn ngoài khung (`free_text`), viết **IN HOA** gọn gàng để khớp bố cục typeset (`RẦM`, `BOONG`, `KENG!`, `IM PHĂNG PHẮC`). Nếu là tiếng bật cười/thở nhỏ gắn với nhân vật (`ふっ`, `はぁ`), giữ đúng chữ thường có dấu câu (`Phì.`, `Haizz…`).

---

## 5. Chống "Văn phong dịch máy" (Anti-Translationese)

Loại bỏ ngay các lỗi thường gặp của mô hình dịch đa ngôn ngữ:
- Lặp từ `"bạn"` vô tội vạ (`"Bạn có ổn không?"`, `"Đừng lo lắng, bạn của tôi"`).
- Dịch thừa `"cái quái gì thế này"`, `"chính xác là như vậy"`, `"tôi hiểu rồi"` lặp đi lặp lại không hợp vai vế.
- Sót ký tự Kana/Kanji hoặc rò chữ không dấu tiếng Việt.
- Dài dòng quá khổ bóng thoại — câu thoại manga tiếng Việt cần **ngắn, gọn, đúng nhịp nói**.
