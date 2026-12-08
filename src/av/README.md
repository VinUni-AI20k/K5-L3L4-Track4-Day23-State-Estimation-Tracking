# Nhánh AV · giờ cao điểm trên AI20K-AV-SIM

Xe tự hành bò chậm ở làn giữa của đường 3 làn giờ cao điểm (6.5–7.5 m/s), trong 40 s; dòng xe chạy nhanh hơn ở phía trước. Quanh xe: 6 ô tô, một xe buýt dừng đón khách 7 s ở làn phải (che mọi thứ phía sau nó), một xe tải chạy chậm ở làn trái, 10 xe máy lượn giữa các làn (`dense`: 16), trong đó **hai xe máy chạy song song cách nhau hơn 1 m rồi đổi chỗ**. LiDAR phía trước (55 m) trả về tâm vật trong hệ xe, có điểm tin cậy; runner đã đổi sang hệ world. Có "bóng ma" do bụi nước, một biển báo bên đường bị nhận là vật thể, và nhiễu tăng theo khoảng cách (`σ = 0.10 + 0.004·r` m).

Bạn viết tracker cho trạng thái `x = [px, py, vx, vy]` (m, m/s) của từng vật.

| Khó | Biểu hiện | Ý tưởng |
|---|---|---|
| Xe sau xe buýt | không có phép đo vài giây, hoặc chỉ vài điểm LiDAR điểm thấp | ByteTrack tầng hai (TODO 6); `max_age` (C) |
| Nhiễu thật lớn hơn nhiễu danh định, và không Gauss (xe máy lượn, vật bị che) | NIS trung bình ≫ 2, cổng χ² loại nhầm phép đo đúng → mất ID | kiểm NIS (TODO 7), chỉnh Q và R (A) |
| Hai xe máy song song đổi chỗ | khoảng cách giữa chúng ≈ độ bất định | cổng Mahalanobis theo hình dạng của P (TODO 3) |
| Bóng ma, biển báo | track giả | `n_init`, ngưỡng mở track (C, D) |

> Hướng dẫn tương tác, chọn **AV** ở thanh bên: [gate Mahalanobis](../../docs/guide/index.html#gate) ·
> [ByteTrack hai tầng](../../docs/guide/index.html#byte) · [kiểm NIS](../../docs/guide/index.html#todo7) ·
> [NIS trong thí nghiệm A](../../docs/guide/index.html#expA) (ví dụ minh hoạ, không phải đáp án).
>
> [![NIS calibrator trong hướng dẫn](../../assets/guide-nis.jpg)](../../docs/guide/index.html#expA)

## Tệp

| Tệp | Bạn làm gì |
|---|---|
| `av_lab/solution.py` | **viết 7 TODO** (+ bonus ORU) |
| `av_lab/tracker.py` | vòng lặp tracker; given |
| `av_lab/rush_hour.py` | kịch bản giờ cao điểm (đăng ký vào AI20K-AV-SIM); given |
| `av_lab/experiments.py` | lưới A–C, `diagnose`, trình xem; given |
| `avsim/` | AI20K-AV-SIM, nguyên bản (xem `NOTICE`); given |
| `run_lab.py`, `verify.py`, `tests/` | given |

## Vòng lặp một bước (10 Hz, trong `tracker.py`)

```text
mọi track: kf_predict (TODO 1), σa = sigma_a
track confirmed × phép đo: cost = mahalanobis_cost (TODO 3), R = r_scale × R danh định
    two_stage_associate (TODO 6) ─ gọi associate (TODO 4)
track tentative × phép đo điểm cao còn lại: associate
được ghép: kf_update (TODO 2) → ghi NIS
mọi track: lifecycle_step (TODO 5)
phép đo điểm cao chưa ghép (≥ new_thresh): mở track tentative
cuối lượt: nis_check (TODO 7) tóm tắt NIS → cột NIS_verdict
```

## Lệnh

```bash
python run_lab.py check --mssv MSSV
python -m pytest -q tests -k todo3
python run_lab.py predict A --mssv MSSV --text "Tôi đoán HOTA cao nhất ở ... vì ..."
python run_lab.py A --mssv MSSV                    # rồi B, C
python run_lab.py diagnose --mssv MSSV
python run_lab.py view --mssv MSSV                 # trình xem 3D AI20K-AV-SIM, offline
cp configs/D-example.json configs/my.json          # rồi sửa MỘT khoá (Windows: copy)
python run_lab.py predict D --mssv MSSV --text "Giả thuyết: ... vì ..."
python run_lab.py D --mssv MSSV --config configs/my.json --label thu-1     # chỉ tuning, lặp tuỳ ý
python run_lab.py D --final --mssv MSSV --label thu-1                     # eval, MỘT lần
python verify.py --mssv MSSV --rerun
```

## Thí nghiệm

| | Đổi gì | Lưới | Câu hỏi |
|---|---|---|---|
| **A** | `sigma_a` (m/s²) × `r_scale` (nhân **độ lệch chuẩn** của R: σR×2 = phương sai ×4) | 12 cấu hình | NIS và HOTA có cùng chỉ một hướng không? |
| **B** | thang liên kết (dùng nhiễu chọn ở A): Euclid → Mahalanobis → Hungarian → ByteTrack | 5 bậc × `normal` + `dense` | Bậc nào đáng giá? Mahalanobis có còn hơn Euclid khi R đã chỉnh đúng? |
| **C** | `n_init` × `max_age` | 9 cấu hình | Xe buýt dừng 7 s: giữ track bao lâu là đủ, bao lâu là quá? |
| **D** | bạn chọn một khoá | thử trên tuning, rồi `--final` một lần trên eval, so với cấu hình chọn ở C, `normal` và `dense` | giả thuyết của bạn |

Vật được chấm khi ở phía trước 2–50 m và lệch ngang dưới 10 m. Vật LiDAR thấy được nhưng nằm ngoài vùng đó được **bỏ qua**: track trùng chúng không bị tính là FP. Similarity = max(0, 1 − d / 4 m). MOTA và IDF1 coi một track "trúng" khi tâm cách ≤ 2 m (similarity ≥ 0.5, giống nuScenes); HOTA quét ngưỡng α từ 0.05 tới 0.95, tức khoảng cách từ 3.8 m xuống 0.2 m.

Xe trong kịch bản tuân theo một luật bám xe đơn giản (giữ khoảng cách, không lấn sang khi có xe bên cạnh), nên không có hai vật chồng lên nhau; thỉnh thoảng hai xe máy sát nhau trong vài khung ở mật độ `dense`.

`diagnose` chia các lần đổi ID theo khoảng mất dấu (`swap_0gap`, `gap_2_10`, `gap_11plus`) và theo loại vật (`bike`, `car_bus`); hai cờ ngữ cảnh đếm riêng, có thể trùng: `pair_bikes` (cặp xe máy song song), `after_occlusion` (vật vừa bị che ≥ 50 %). Từng sự kiện nằm trong `results/diagnose_tuning_events.csv`.
