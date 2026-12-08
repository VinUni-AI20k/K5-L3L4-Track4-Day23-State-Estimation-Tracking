# Nộp bài Day 23 · K5 L3–L4 · Track 4

Bài cá nhân. Mỗi học viên nộp một URL kho bài làm (fork). [Cách fork và clone](README.md#bắt-đầu).

## Tên repo

- Nhánh chính AV: `K5-<Level>-Track4-DAY23-HoVaTen-MSSV-AV`
- Nhánh chính Robot: `K5-<Level>-Track4-DAY23-HoVaTen-MSSV-ROBOT`

`<Level>` là `L3` hoặc `L4` theo lớp. Họ tên viết liền, không dấu. Ví dụ `K5-L3-Track4-DAY23-NguyenVanAn-20241234-ROBOT`.

## Tệp nộp

Trong thư mục nhánh (`src/av/` hoặc `src/robot/`):

- `*_lab/solution.py` với lời giải của bạn,
- `results.json`, `results/A.csv`, `results/B.csv`, `results/C.csv`, `results/D_tuning.csv`, `results/D.csv` (sau `D --final`), `results/runs.csv`,
- `results/diagnose_tuning.csv` và `results/diagnose_tuning_events.csv` (từ `run_lab.py diagnose`),
- tệp JSON cấu hình D bạn đã dùng (đặt trong `configs/`).

Ở gốc repo: báo cáo `report/individual/<MSSV>_<HoTen>.md`, dùng đúng MSSV đã truyền vào `--mssv`. [Mẫu báo cáo](report/individual/README.md).

Trình xem HTML trong `results/view_*.html` nặng vài MB: **không commit** (đã có trong `.gitignore`). Ảnh chụp màn hình dùng trong báo cáo thì đặt trong `report/individual/img/`, mỗi ảnh dưới 500 KB.

## Bước kiểm trước khi nộp

```bash
cd src/robot            # hoặc src/av
python verify.py --mssv MSSV --rerun
```

Sửa mọi dòng `FAIL`. Với `WARN` về ngưỡng, giữ kết quả máy sinh và giải thích trong báo cáo.

Nếu làm cả hai nhánh: chạy verifier ở cả hai thư mục và thêm mục `# Nhánh phụ` ở cuối cùng tệp báo cáo.

## Gửi link

1. Dùng `git add` chọn lời giải, kết quả và báo cáo; commit; rồi `git push origin HEAD`.
2. Mở URL gốc của fork trong cửa sổ ẩn danh, kiểm tra thấy commit cuối, báo cáo và các tệp kết quả.
3. Nộp URL vào mục Day 23 Track 4 trên LMS theo thông báo của Key Coach.

**Hạn mặc định 23:59 ngày 09/12/2026 (UTC+7)**, trừ khi Key Coach thông báo mốc khác.
