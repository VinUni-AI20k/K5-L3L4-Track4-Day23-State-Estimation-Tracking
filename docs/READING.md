# Đọc thêm · Day 23 (không code, không chấm)

Mỗi mục: đọc gì, vì sao liên quan tới lab, và một câu hỏi để tự kiểm.

## 1. Bộ lọc

- **R. E. Kalman (1960)**, *A New Approach to Linear Filtering and Prediction Problems*, J. Basic Engineering 82(1):35–45. Bài gốc. Đọc phần giới thiệu: Kalman đặt bài toán là "ước lượng trạng thái từ phép đo nhiễu", không phải "làm mượt tín hiệu".
- **Y. Bar-Shalom, X.-R. Li, T. Kirubarajan**, *Estimation with Applications to Tracking and Navigation* (2001), chương 5 (KF) và 5.4 (kiểm định NIS / NEES). Nguồn của luật "NIS trung bình ≈ số chiều phép đo".
- **Unscented KF** (Julier & Uhlmann 1997) và **particle filter** (Gordon, Salmond & Smith 1993, IEE Proc. F 140(2):107–113): khi mô hình phi tuyến. Day 24 dùng EKF.
- **IMM** (Blom & Bar-Shalom 1988, IEEE TAC 33(8):780–783): chạy song song vài mô hình chuyển động (đi thẳng, rẽ, dừng) và trộn theo xác suất. *Tự kiểm: xe máy lượn trong lab AV, một mô hình CV với σa lớn khác gì IMM?*

## 2. Liên kết

- **Kuhn (1955)**, Munkres (1957): thuật toán Hungarian. SciPy dùng biến thể Jonker–Volgenant (Crouse 2016).
- **JPDA** (Fortmann, Bar-Shalom & Scheffe 1983): không chọn một cặp, mà trộn mọi phép đo trong cổng theo xác suất. **MHT** (Reid 1979): giữ nhiều giả thuyết gán, quyết định trễ. **PMBM / RFS**: coi tập vật thể là một biến ngẫu nhiên. *Tự kiểm: cặp xe máy song song của lab AV, JPDA sẽ cập nhật hai track thế nào?*

## 3. Tracker 2D theo kiểu lỗi mà chúng sửa

| Bài | Sửa lỗi gì | Trong lab |
|---|---|---|
| SORT (Bewley et al. 2016, arXiv 1602.00763) | baseline: KF + IoU + Hungarian, rất nhanh | TODO 1–5 |
| DeepSORT (Wojke et al. 2017) | che lâu → đổi ID: thêm ngoại hình, cascade theo tuổi track | TODO 7 (Robot) |
| ByteTrack (Zhang et al. 2022, ECCV) | bỏ detection điểm thấp → mất người bị che | TODO 6 |
| BoT-SORT (Aharon et al. 2022) | camera chuyển động; trộn IoU và ngoại hình | TODO 7, 8 (Robot) |
| OC-SORT (Cao et al. 2023, CVPR) | KF trôi khi bị che lâu → sửa lại bằng phép đo ảo | bonus AV |
| DanceTrack (Sun et al. 2022, CVPR) | bộ dữ liệu: ngoại hình giống nhau, chuyển động phức tạp | hai người mặc giống nhau (Robot) |

## 4. Tracker 3D cho xe tự hành

- **AB3DMOT** (Weng et al. 2020): KF 3D + Hungarian, rất nhanh, là baseline. **CenterPoint** (Yin et al. 2021): tracking bằng ghép **greedy** theo khoảng cách tâm cùng vận tốc dự đoán từ mạng; greedy đủ tốt khi detector tốt.
- **Poly-MOT**, **Fast-Poly**: cost và mô hình chuyển động riêng cho từng loại vật.
- **nuScenes tracking**: trúng khi tâm cách dưới 2 m (giống lab AV); AMOTA lấy trung bình MOTA theo nhiều ngưỡng recall.

## 5. Tracker học end-to-end

MOTR, MOTRv2, MOTIP, Sparse4D (v3), PF-Track: track là "query" mang qua từng khung, mạng tự học gán. Ưu: học được ngoại hình và chuyển động cùng lúc. Nhược: cần nhiều dữ liệu có nhãn ID, khó giải thích khi sai. *Tự kiểm: muốn chẩn đoán vì sao một tracker học end-to-end đổi ID, bạn cần những công cụ nào mà lab này có sẵn cho tracker cổ điển?*

## 6. Metric

- **CLEAR MOT** (Bernardin & Stiefelhagen 2008): MOTA, MOTP.
- **IDF1** (Ristani et al. 2016): ghép ID toàn cục.
- **HOTA** (Luiten et al. 2021, IJCV): DetA, AssA, LocA; trung bình trên 19 ngưỡng α. KITTI chuyển sang HOTA từ 2021.
- **TrackEval** (github.com/JonathonLuiten/TrackEval): cài đặt tham chiếu. `src/day23_common/metrics.py` của lab được Coach kiểm khớp với TrackEval.
