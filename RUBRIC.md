# Rubric · Day 23

Cùng một thang cho hai nhánh. Tổng 100, bonus tối đa +10, điểm cuối không quá 100.

| Mục | Điểm | Đạt khi | Bằng chứng |
|---|---:|---|---|
| **1. TODO qua test** | 30 | Robot: 8 TODO × 3.75. AV: 7 TODO, TODO 1–6 mỗi cái 4, TODO 7 6. Một TODO được điểm khi mọi test `-k todoN` qua. | `python -m pytest -q tests`, verifier mục 1 |
| **2. Thí nghiệm A, B, C** | 15 | Mỗi thí nghiệm 5: có dự đoán trước (40+ ký tự, nêu cơ chế), có kết quả máy sinh, và báo cáo đối chiếu dự đoán với số. | `results.json`, `runs.csv`, báo cáo |
| **3. Thí nghiệm D (mở)** | 15 | 5: giả thuyết rõ, ghi trước. 5: đúng một thay đổi chính, thử trên tuning, rồi `D --final` một lần, báo eval cả `normal` và `dense`. 5: kết luận trung thực, có cơ chế, dùng `diagnose` hoặc trình xem làm bằng chứng. Không cải thiện vẫn được đủ điểm nếu lý giải đúng. | `results/D.csv`, báo cáo |
| **4. Báo cáo** | 30 | Xem bảng dưới. | `report/individual/<MSSV>_<HoTen>.md` |
| **5. Tái lập** | 10 | `python verify.py --mssv MSSV --rerun` không còn `FAIL`. `WARN` ngưỡng không trừ điểm ở mục này. | đầu ra verifier |

### Báo cáo (30)

| Phần | Điểm | Câu hỏi Coach đọc |
|---|---:|---|
| Bộ lọc | 8 | Q và R được chọn thế nào? NIS trung bình của các lần update đã ghép khác số chiều phép đo bao nhiêu, và gate cùng việc ghép cặp có thể ảnh hưởng tới NIS ra sao? So hai cấu hình có cùng tỉ lệ q / r trên lưới A: HOTA và NIS có đổi không, và vì sao? |
| Liên kết | 8 | Ở thang B, bước nào tăng HOTA nhiều nhất, trên seed eval, và cơ chế là gì? Hungarian khác greedy bao nhiêu, và vì sao chỉ chừng đó? Kết quả `dense` có đổi kết luận không? |
| Lỗi còn lại | 8 | Từ `diagnose`: phần lớn lần đổi ID rơi vào nhóm khoảng mất dấu nào, và cờ ngữ cảnh nào hay đi kèm? Một ví dụ cụ thể (seed, giây, ID cũ → ID mới, lấy từ `diagnose_tuning_events.csv`) xem bằng trình xem. Lỗi đó cần thêm thông tin gì mà tracker của bạn chưa có? |
| Metric | 6 | Một chỗ MOTA và IDF1 (hoặc HOTA) kể hai câu chuyện khác nhau trong số của bạn, và vì sao. |

## Bonus (tối đa +10)

| Nhánh | Bonus | Điểm |
|---|---|---:|
| AV | `oru_reupdate` qua test, bật `oru=True` trong D, đo trên tuning và eval, và giải thích vì sao giúp hoặc không giúp trong kịch bản này (gợi ý: độ dài quãng bị che thực tế là bao nhiêu bước?) | +10 |
| Robot | `reid_lookup` qua test, bật `reid_memory` trong D, đo IDSW, IDF1, HOTA, và soi trường hợp hai người mặc giống nhau | +10 |

## Điểm cộng khi hoàn thành cả hai nhánh

Coach chấm nhánh chính theo rubric trên (tối đa 100 kể cả bonus). Nhánh phụ cho tối đa **10 điểm cộng**. **Điểm cuối = min(100, điểm nhánh chính + điểm cộng).** Chỉ xét khi nhánh chính không còn `FAIL`; nhánh phụ nằm trong cùng fork, cùng MSSV, cùng tệp báo cáo.

| Mục | Điểm | Đạt khi |
|---|---:|---|
| Nhánh phụ chạy đúng | 5 | `verify.py --mssv MSSV --rerun` trong `src/<nhánh phụ>/` không còn `FAIL` |
| Báo cáo nhánh phụ | 3 | Mục `# Nhánh phụ` cuối báo cáo, số khớp tệp kết quả |
| So sánh hai nhánh | 2 | Một đoạn: vì sao thang B của hai nhánh tăng ở **những bước khác nhau** (gợi ý: cái gì làm hỏng liên kết ở mỗi cảnh?). Trích ít nhất một số từ mỗi nhánh. |

[Trần 60 điểm](RULES.md) áp dụng cho toàn bài khi vi phạm ở bất kỳ nhánh nào.
