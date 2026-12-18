# Phân công công việc và lịch sử repo

Nhóm 14, Đề tài 1: Phát hiện biển báo giao thông Việt Nam.

## 1. Vì sao có repo công khai này

- Đề bài yêu cầu kho GitHub **công khai hoặc mời giảng viên vào**. Nhóm chọn công khai để giảng viên mở link là xem được.
- Đề bài yêu cầu **không đưa dữ liệu lớn hoặc trọng số mô hình lớn vào kho**. Repo làm việc ban đầu (riêng tư) có khoảng 286 MB trọng số và một thư mục thư viện Python bị đưa lên nhầm. Xóa ở commit mới nhất là chưa đủ vì chúng vẫn nằm trong lịch sử, nên nhóm tạo repo này từ bản đã lọc.
- Đã lọc khỏi toàn bộ lịch sử: trọng số `.pt`, thư mục thư viện `.tools/`, PDF bài báo, hai video dài, file tạm của Office và tài liệu ôn tập cá nhân.
- **Lịch sử commit từ 10/11/2026 được giữ lại**, với tác giả, ngày và mô tả như repo ban đầu. Mã commit khác repo ban đầu vì nội dung đã được lọc.
- Trọng số để ở [Hugging Face](https://huggingface.co/Min98-100/vn-traffic-sign-weights), dữ liệu gốc ở [Kaggle](https://www.kaggle.com/datasets/phhasian0710/za-traffic-2020).

Danh sách đầy đủ: [LICH_SU_COMMIT.md](LICH_SU_COMMIT.md).

## 2. Công việc của từng người

Phân công theo mục "Đóng góp của thành viên" trong [báo cáo](../final/Nhom14_DeTai01.pdf). Cột **Tài khoản commit** là tài khoản Git ghi trong lịch sử. Tài khoản này có chỗ khác người phụ trách, vì nó chỉ cho biết commit được tạo từ tài khoản nào.

**Hai giai đoạn làm việc** (bổ sung ngày 18/12/2026):

- **Phần cơ bản, trước khi phân công ngày 03/12/2026:** Phạm Văn Minh phụ trách huấn luyện YOLOv8s, Faster R-CNN và đánh giá; Hoàng Tuấn Anh cùng tham gia, hỗ trợ huấn luyện và xuất kết quả. Code chủ yếu được đẩy từ máy của Minh nên phần lớn commit đứng tên `Min98-10`.
- **Phần mở rộng, từ ngày 03/12/2026:** nhóm chia việc riêng cho từng người theo [bản phân công](../bao_cao_hang_ngay/2026-12-03/Phan_cong_cong_viec.docx).

Bản phân công và nhật ký ngày 03/12 ghi phần cơ bản là việc của Minh, chưa nêu phần tham gia của Tuấn Anh. Số commit theo tài khoản không phản ánh tỉ lệ đóng góp.

### Phạm Văn Minh (24022411), 40%

| Công việc | File chính | Commit liên quan | Tài khoản commit |
| --- | --- | --- | --- |
| Huấn luyện YOLOv8s 640, 1280 | `train_y1_v2.py`, `train_y2_v2_1280.py`, `colab_training/`, `yolov8_results/` | `9f17783`, `3950134`, `530989e` | Min98-10 |
| Huấn luyện Faster R-CNN, đánh giá COCO, bảng kết quả, đo tốc độ | `train_fasterrcnn.py`, `compare_yolo_val.py`, `bang_ket_qua.py`, `do_toc_do_yolo_frcnn_val.py`, `ket_qua_v2/` | `3950134`, `881057c` | Min98-10, Sotatek-HoangAnh15 |
| Ablation độ phân giải 640/1280 | `experiments/ablation_study_final/` | `530989e`, `caa5e71` | Min98-10 |
| Phân tích lỗi, AP theo lớp, ngưỡng cố định | `experiments/error_analysis_v2/`, `experiments/per_class_analysis_v2/`, `experiments/yolo640_fixed_threshold_v2/` | `5ab275f`, `93d7e5c`, `d857cc2`, `7071457` | Min98-10 |
| So sánh chia lát ảnh | `so_sanh_tiling.py`, `ket_qua_v2/tiling_yolo1280/` | `8b4966b` | Min98-10 |

### Hoàng Tuấn Anh (24022249), 40%

| Công việc | File chính | Commit liên quan | Tài khoản commit |
| --- | --- | --- | --- |
| Pipeline huấn luyện ban đầu | `run_all.py` | `03812b6` | anh.hoang |
| Thống kê phân bố lớp, nhật ký công việc | `docs/bao_cao_hang_ngay/` | `0c976a6`, `ce26d70` | Sotatek-HoangAnh15 |
| Lấy mẫu cân bằng lớp cho Faster R-CNN | `train_fasterrcnn.py` (`--balance-train`) | `03edd73` | Sotatek-HoangAnh15 |
| Thí nghiệm và so sánh mất cân bằng lớp | `so_sanh_mat_can_bang.py`, `ket_qua_v2/mat_can_bang/` | `8b4966b`, `bae4055` | Min98-10 |
| Hỗ trợ Phạm Văn Minh huấn luyện và xuất kết quả | `train_fasterrcnn.py`, `danh_gia_coco.py`, `xuat_tensorboard.py` | `881057c` | Sotatek-HoangAnh15 |
| Proposal, milestone, tài liệu tham khảo, báo cáo, slide | `docs/proposal_milestone/`, `docs/tai_lieu_tham_khao/`, `docs/final/` | `b8cb749`, `be9ae22`, `881057c`, `bae4055`, `6efc341` | Min98-10, Sotatek-HoangAnh15 |

### Vũ Thế Anh (24022261), 20%

| Công việc | File chính | Commit liên quan | Tài khoản commit |
| --- | --- | --- | --- |
| Tải dữ liệu, chuyển nhãn COCO sang YOLO | `setup_data.py`, `convert_to_yolo.py` | `b18f804`, `0475bff` | Min98-10 |
| Chia tập theo tuyến, kiểm tra nhãn, rà soát 16 nhóm ảnh trùng | `prepare_split.py`, `tao_split_v2_reviewed.py`, `kiem_tra_v2.py`, `bao_cao_eda/` | `3950134`, `530989e` | Min98-10 |
| Rà thủ công 28 ảnh nhãn | `docs/bao_cao_hang_ngay/2026-12-07/` (nhật ký của Hoàng Tuấn Anh) | `ce26d70` | Sotatek-HoangAnh15 |
| Khôi phục dữ liệu train/validation | `khoi_phuc_train.py`, `khoi_phuc_validation.py` | `a39fa68` | theanh |
| Demo video; khảo sát tiling ban đầu (báo cáo không nêu riêng) | `demo_the_anh.py`, `ket_qua_v2/the_anh_epoch6/` | `a39fa68`, `634dd22` | theanh |
| Demo web | `demo/` | `530989e`, `9253e71`, `31f7868` | Min98-10 |
| Ứng dụng video trên máy tính (báo cáo không nêu riêng) | `ung_dung_video.py` | `8d53d40` | theanh |

## 3. Công cụ AI

Việc sử dụng công cụ AI được khai báo trong mục "Khai báo sử dụng công cụ AI" của báo cáo.
