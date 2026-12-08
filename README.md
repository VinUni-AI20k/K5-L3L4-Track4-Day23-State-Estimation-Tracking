<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-2e548a?style=flat-square">
  <img alt="Buổi" src="https://img.shields.io/badge/bu%E1%BB%95i-3%20gi%E1%BB%9D-1a3355?style=flat-square">
  <img alt="Phần cứng" src="https://img.shields.io/badge/CPU-offline%2C%20kh%C3%B4ng%20t%E1%BA%A3i%20d%E1%BB%AF%20li%E1%BB%87u-2f8f5b?style=flat-square">
  <img alt="Track" src="https://img.shields.io/badge/AI20K-Track%204%20%C2%B7%20Day%2023-667085?style=flat-square">
</p>

<h3 align="center">Ước lượng trạng thái và bám đối tượng:<br><em>detector thấy từng khung, còn ai nhớ "đây vẫn là người đó"?</em></h3>

---

**Day 23 (09/12/2026) · State Estimation & Object Tracking · Bài nộp cá nhân.** Chọn **AV** hoặc **Robot** làm nhánh chính. Làm thêm nhánh còn lại được [cộng điểm](RUBRIC.md#điểm-cộng-khi-hoàn-thành-cả-hai-nhánh).

Bạn hoàn thiện các hàm cốt lõi của một multi-object tracker theo quy trình **tracking-by-detection**:

1. **Kalman filter**: predict, update dạng Joseph, NIS.
2. **Cost và gate**: IoU cho box ảnh, Mahalanobis cho tâm vật 2D trong hệ world.
3. **Gán**: Hungarian và greedy, và đo xem khác nhau bao nhiêu.
4. **Vòng đời track**: tentative → confirmed → deleted.
5. **Ý tưởng của tracker hiện đại**, mỗi ý tưởng sửa một kiểu lỗi: ByteTrack (detection điểm thấp), ngoại hình và bù chuyển động camera (theo BoT-SORT).
6. **Kiểm tra bộ lọc**: NIS cho biết độ bất định bộ lọc khai báo có khớp sai lệch thực tế không.

![Một khung đi qua tracker: predict, bù camera, cost và gate, gán hai tầng, update, vòng đời](assets/tracker-loop.svg)

Sau đó bạn **đo**: HOTA, IDF1, MOTA, cài đặt giống hệt TrackEval. Mỗi thí nghiệm đều theo một nhịp: dự đoán trước, chạy sau, giải thích bằng số.

![Lộ trình 3 giờ: cài đặt, TODO 1–2, TODO 3–6, A, TODO 7–8, B, C, diagnose và view, D, báo cáo](assets/journey.svg)

> **Hướng dẫn tương tác (copilot):** mở [`docs/guide/index.html`](docs/guide/index.html) trong trình duyệt (tải repo về,
> bấm đúp file, chạy offline). Mỗi trang một bước của lab, theo đúng thứ tự trên. Nhập MSSV một lần để mọi lệnh tự điền,
> đổi nhánh AV / Robot, đánh dấu việc đã xong. Có thí nghiệm nhỏ để kéo thả: Kalman 1-D, gate Mahalanobis / IoU,
> Hungarian và greedy, ByteTrack hai tầng, vòng đời track, NIS, metric; cùng công cụ dựng lệnh `predict`, tệp D và
> giải nghĩa đầu ra `verify.py`. Mọi số trong hướng dẫn là ví dụ minh hoạ, không phải đáp án.
>
> [![Trang đầu của hướng dẫn](assets/guide-cover.jpg)](docs/guide/index.html)

| Nhánh AV · giờ cao điểm trên AI20K-AV-SIM | Nhánh Robot · robot đi giữa đám đông |
|---|---|
| Đường 3 làn, xe máy lượn, xe buýt dừng đón khách che cả làn. Phép đo: tâm vật từ LiDAR (m), có điểm tin cậy, có "bóng ma" do mưa và biển báo. Tracker chạy trong hệ world, trạng thái `[px, py, vx, vy]`. | Camera 1280×720 gắn trên robot đi trong sảnh có cột. Phép đo: box ảnh từ detector, có điểm, có vector ngoại hình 16 chiều. Robot quay → cả ảnh trượt ngang. Hai người mặc giống nhau. |
| Trình xem 3D của AI20K-AV-SIM chạy offline: `python run_lab.py view --mssv MSSV` | Trình xem HTML: ảnh camera và bản đồ từ trên xuống, chạy offline |

Mọi hình và số là kết quả **mô phỏng**, không suy ra cho xe hay robot thật.

## Chọn nhánh

| | Nhánh AV | Nhánh Robot |
|---|---|---|
| Thư mục | [`src/av/`](src/av/README.md) | [`src/robot/`](src/robot/README.md) |
| Đối tượng | Ô tô, xe buýt, xe máy, nhìn từ LiDAR (điểm 2D trong hệ world) | Người đi bộ, nhìn từ camera (box ảnh) |
| Cost | Mahalanobis bình phương, cổng χ² 99 % (9.21) | 1 − IoU, cổng IoU ≥ 0.2; thêm ngoại hình |
| TODO | 7 (KF, Mahalanobis, gán, vòng đời, ByteTrack, kiểm NIS) | 8 (KF, IoU, gán, vòng đời, ByteTrack, ngoại hình + EMA, bù chuyển động camera) |
| Bonus | Observation-centric re-update (OC-SORT) | Re-ID dài hạn bằng thư viện đặc trưng |
| Thí nghiệm | A. Nhiễu Q × R. B. Thang liên kết. C. Vòng đời. D. Mở | A. Nhiễu Q × R. B. Thang liên kết. C. Vòng đời. D. Mở |
| Nguồn mã mô phỏng | AI20K-AV-SIM (tác giả: anh Mậu Dũng), MIT, xem [`src/av/NOTICE`](src/av/NOTICE) | Mô phỏng numpy viết riêng cho lab |
| Tên repo nộp | `K5-<Level>-Track4-DAY23-HoVaTen-MSSV-AV` | `K5-<Level>-Track4-DAY23-HoVaTen-MSSV-ROBOT` |

Thích xe, LiDAR và "chiếc xe máy sau xe buýt còn đó không" thì chọn **AV**. Thích camera, người đi bộ và "người vừa quay lại có phải người lúc nãy" thì chọn **Robot**. Không nhánh nào dễ hơn hẳn.

## Bắt đầu

1. Mở repo Học viên bằng tài khoản GitHub dùng để nộp. Chọn **Fork** và đặt tên fork theo [quy tắc tên repo](SUBMISSION.md#tên-repo). Fork của một repo public cũng là public.
2. Clone fork của bạn và cài thư viện (chỉ `numpy`, `scipy`, `pytest`):

```bash
git clone "URL_HTTPS_FORK_CUA_BAN"
cd "TEN_REPO_FORK"
python -m venv .venv
source .venv/bin/activate              # Windows PowerShell: .venv\Scripts\Activate.ps1   ·   CMD: .venv\Scripts\activate.bat
python -m pip install -r requirements.txt
cd src/robot                           # hoặc: cd src/av
python run_lab.py check --mssv 20241234   # thay bằng MSSV của bạn
```

Lần đầu, `check` in "TODO 1 …: chưa làm" cho mọi TODO: đó là bình thường. Nên cài đặt **trước buổi học**.

3. Đọc README của nhánh: [AV](src/av/README.md) · [Robot](src/robot/README.md). Mọi lệnh Python chạy trong `src/av/` hoặc `src/robot/`.

Trước checkpoint đầu, chạy `git var GIT_AUTHOR_IDENT`. Nếu Git báo `Author identity unknown`, đặt `git config --local user.name "Ho Va Ten"` và `git config --local user.email "EMAIL_GITHUB"` (email tài khoản hoặc địa chỉ noreply của GitHub).

## Lịch buổi lab (3 giờ)

| Giờ | Việc |
|---|---|
| 0:00 | Cài đặt, `check` |
| 0:10 | Kalman, TODO 1–2 |
| 0:40 | Cost, gán, vòng đời, ByteTrack: TODO 3–6 |
| 1:20 | Predict A → A (nhiễu Q × R) |
| 1:35 | TODO 7–8 |
| 1:50 | Predict B → B (thang liên kết) |
| 2:00 | Predict C → C (vòng đời) |
| 2:05 | `diagnose`, `view` |
| 2:15 | Predict D → D tuning → `D --final` |
| 2:30 | Báo cáo, `verify.py --rerun`, nộp |

Mỗi thí nghiệm chạy dưới 1 phút trên laptop (máy yếu: 2–3 phút). `verify.py --rerun` chạy lại mọi thứ trong vài phút: viết báo cáo trong lúc chờ. Dành **30 phút cuối** cho báo cáo và nộp. Chi tiết và điểm tự kiểm: [CHECKPOINTS](CHECKPOINTS.md).

## Luật chơi

Bản đầy đủ: [RULES](RULES.md).

![Bốn thí nghiệm A, B, C, D và nhịp dự đoán → tuning → eval → báo cáo](assets/experiments.svg)

> [!IMPORTANT]
> - **Seed cá nhân theo MSSV.** Mỗi lệnh nhận `--mssv`; 4 seed tuning và 4 seed eval sinh từ MSSV, nên mỗi người một bộ số.
> - **Dự đoán trước khi chạy.** `predict A/B/C/D` phải có trước lần chạy tương ứng (ít nhất 40 ký tự, nêu cơ chế). Dự đoán **đầu tiên** được giữ làm chuẩn. `results/runs.csv` lưu thứ tự.
> - **Chọn trên tuning, báo trên eval.** A–C: runner tự chọn trên tuning. D: thử bao nhiêu lần tuỳ ý trên tuning, rồi `D --final` chạy eval **một lần**.
> - **Mọi so sánh ghi rõ metric và điều kiện.** "Hungarian tốt hơn" thiếu cả hai, không được điểm.
> - **Số trong báo cáo lấy từ tệp do chương trình tạo.** Không sửa tay kết quả, test, verifier, runner hay tệp "given".

## Tài liệu

| | |
|---|---|
| [CHECKPOINTS](CHECKPOINTS.md) | mốc 3 giờ và câu tự kiểm |
| [RUBRIC](RUBRIC.md) | thang điểm 100 + bonus |
| [SUBMISSION](SUBMISSION.md) | tên repo, tệp nộp, hạn |
| [RULES](RULES.md) | luật, trần 60 điểm |
| [report/individual](report/individual/README.md) | mẫu báo cáo |
| [docs/READING.md](docs/READING.md) | đọc thêm: JPDA / MHT / RFS, tracker 3D, tracker học end-to-end, HOTA chi tiết |
| [docs/guide/index.html](docs/guide/index.html) | hướng dẫn tương tác (copilot), mở offline bằng trình duyệt |

| Trong hướng dẫn: mỗi hộp là một TODO | Trong hướng dẫn: gate Mahalanobis (AV) | Trong hướng dẫn: greedy và Hungarian |
|---|---|---|
| [![](assets/guide-loop.jpg)](docs/guide/index.html#loop) | [![](assets/guide-gate.jpg)](docs/guide/index.html#gate) | [![](assets/guide-assign.jpg)](docs/guide/index.html#assign) |

> Đây là tài liệu hỗ trợ học tập của Track 4. Ngưỡng trong verifier là khuyến nghị cho buổi lab. Metric HOTA / IDF1 / CLEAR trong `src/day23_common/metrics.py` viết lại theo TrackEval và khớp TrackEval trên bộ thử của Coach (dùng SciPy cho phép gán; khi hai cách gán cùng tối ưu, kết quả có thể khác backend khác). Trước khi chấm, tracker bị bỏ qua nếu nó trùng một vật nằm ngoài vùng chấm (giống vùng "ignore" của MOTChallenge).
