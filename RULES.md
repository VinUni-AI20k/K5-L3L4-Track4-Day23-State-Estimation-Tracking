# Quy tắc · Day 23

- **Làm cá nhân.** Chọn [AV](src/av/README.md) hoặc [Robot](src/robot/README.md) làm nhánh chính. Làm thêm nhánh còn lại được [cộng điểm](RUBRIC.md#điểm-cộng-khi-hoàn-thành-cả-hai-nhánh). Dùng cùng MSSV cho mọi lệnh ở cả hai nhánh.
- **Chỉ viết giữa các mốc** `# >>> TODO n` / `# <<< TODO n` (và `BONUS`) trong `solution.py`. Giữ nguyên chữ ký hàm. Được thêm tệp JSON mới trong `configs/`. Mọi tệp khác dưới `src/` là "given": runner, tracker, mô phỏng, metric, test, verifier. `LOCKED.sha256` ghi mã băm của chúng; verifier báo `FAIL` khi một tệp bị sửa.
- **Dự đoán trước.** Mỗi dự đoán A, B, C, D có ít nhất 40 ký tự, ghi **trước** lần chạy đầu tiên tương ứng, nêu cơ chế ("vì sao"), metric và điều kiện. Runner giữ nguyên văn dự đoán đầu tiên; lần `predict` sau chỉ được lưu thêm vào `predictions._history`. Trong báo cáo, đối chiếu kết quả với dự đoán **đầu tiên**, kể cả khi đoán sai: đoán sai mà giải thích được vì sao sai là bài tốt.
- **Chọn trên tuning, báo trên eval.** A, B, C: runner chọn theo HOTA trung bình trên 4 seed tuning. D: thử trên tuning bao nhiêu lần tuỳ ý (`D --config … --label …`), chọn một nhãn, rồi `D --final --label …` chạy eval **đúng một lần**. `view` và `diagnose` chỉ dùng seed tuning.
- **Giữ dấu vết.** `results/runs.csv`, `results/*.csv` và `results.json` do CLI sinh ra. Không sửa tay, không xoá lượt chạy lỗi. Chạy lại một thí nghiệm là được phép, runner đánh số lần chạy.
- **Trích số liệu từ tệp do chương trình tạo**, ghi metric, split (tuning / eval), mật độ (normal / dense) và cách tổng hợp (trung bình 4 seed). Nếu tự tính (ví dụ ngưỡng χ²), ghi công thức.
- Không commit token, mật khẩu, khoá API, dữ liệu thật.

**Trần 60 điểm** khi: số trong báo cáo không khớp bản chạy lại; chọn cấu hình trên eval; dự đoán ghi sau lần chạy đầu tiên hoặc bị sửa tay; sửa tệp given (test, runner, tracker, mô phỏng, metric, verifier).

## Dùng AI và trao đổi

Làm theo phạm vi Key Coach công bố cho Day 23. Được dùng AI để hỏi khái niệm và gỡ lỗi; ghi cách dùng trong báo cáo. Bạn phải tự giải thích được từng dòng trong `solution.py` và từng con số trong báo cáo: Coach có thể hỏi trực tiếp.

## Hạn nộp

Xem [SUBMISSION](SUBMISSION.md).
