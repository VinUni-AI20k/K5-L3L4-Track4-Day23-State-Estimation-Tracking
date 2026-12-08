# Day 23 · Báo cáo · nhánh ROBOT

- Họ tên: <!-- điền -->
- MSSV: <!-- điền -->
- Nhánh chính: ROBOT
- Dùng AI thế nào (nếu có): <!-- điền -->

## 1. TODO

Kết quả `python -m pytest -q tests` (dán dòng cuối): <!-- điền -->

Một TODO bạn thấy khó nhất, và lỗi đầu tiên bạn mắc ở đó (1–3 câu): <!-- điền -->

## 2. Bộ lọc · thí nghiệm A

**Dự đoán ban đầu** (chép nguyên văn `predictions.A.text` trong `results.json`): <!-- điền -->

| | cấu hình | HOTA tuning | HOTA eval | NIS_mean eval |
|---|---|---:|---:|---:|
| mặc định | <!-- điền --> | | | |
| chọn | <!-- điền --> | | | |

- NIS trung bình (các lần update đã ghép) của cấu hình chọn so với 4 (số chiều phép đo): bộ lọc tự tin quá, chưa đủ, hay vừa? <!-- điền -->
- So hai ô của lưới A có cùng tỉ lệ q / r (hoặc σa / σR): HOTA và NIS có thay đổi không? Giải thích. <!-- điền -->
- Dự đoán đúng hay sai, ở điểm nào, và vì sao? <!-- điền -->

## 3. Liên kết · thí nghiệm B

**Dự đoán ban đầu** (chép nguyên văn `predictions.B.text`): <!-- điền -->

| bậc | HOTA eval normal | IDF1 | IDSW | HOTA eval dense |
|---|---:|---:|---:|---:|
| <!-- điền mọi bậc từ results.json → B.eval_means --> | | | | |

- Bậc tăng HOTA nhiều nhất và cơ chế: <!-- điền -->
- Hungarian so với greedy: chênh bao nhiêu, và vì sao chỉ chừng đó (gợi ý: sau gate, mỗi hàng còn bao nhiêu ứng viên?): <!-- điền -->
- `dense` có đổi kết luận không: <!-- điền -->

## 4. Vòng đời · thí nghiệm C

**Dự đoán ban đầu** (chép nguyên văn `predictions.C.text`): <!-- điền -->

- Cấu hình chọn, FP và IDSW so với mặc định (eval): <!-- điền -->
- Đánh đổi bạn thấy (n_init nhỏ thì ..., max_age dài thì ...): <!-- điền -->

## 5. Lỗi còn lại · diagnose và trình xem

Bảng `diagnose` (tổng 4 seed tuning, các cột swap_0gap / gap_2_29 / reentry_30plus / while_turning / lookalike): <!-- điền -->

- Loại đổi ID nhiều nhất và giải thích: <!-- điền -->
- Một ví dụ cụ thể (seed, giây, ID cũ → ID mới) xem trong trình xem, kèm ảnh nếu có: <!-- điền -->
- Tracker cần thêm thông tin gì để sửa lỗi này (không cần cài đặt): <!-- điền -->

## 6. Thí nghiệm D (mở)

- Giả thuyết (chép `predictions.D.text`): <!-- điền -->
- Các lần thử trên tuning (nhãn, thay đổi, HOTA tuning) và vì sao chọn nhãn đã `--final`: <!-- điền -->
- Thay đổi (nội dung tệp JSON): <!-- điền -->

| | HOTA tuning normal | HOTA tuning dense | HOTA eval normal | HOTA eval dense | IDSW eval normal |
|---|---:|---:|---:|---:|---:|
| C-chosen | | | | | |
| của bạn (nhãn đã `--final`) | | | | | |

- Kết luận và cơ chế (kể cả khi không cải thiện): <!-- điền -->

## 7. Metric

Một chỗ trong số của bạn mà MOTA và IDF1 (hoặc HOTA) kể hai câu chuyện khác nhau, và vì sao: <!-- điền -->

## 8. Bonus (không bắt buộc) · Re-ID dài hạn (reid_lookup)

<!-- xoá mục này nếu không làm -->
