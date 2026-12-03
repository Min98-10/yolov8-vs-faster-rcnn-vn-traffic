# Hoàng Anh — Ngày 1: Đối chiếu đề bài và kiểm kê dự án

## Đề bài chính thức

Đã đọc `docs/de_bai/Document.pdf` (5 trang). Đề tài là phát hiện và phân loại biển báo giao thông Việt Nam trong ảnh dashcam RGB độ phân giải cao; đầu ra là bounding box, loại biển báo và độ tin cậy. Đề bài nêu biển nhỏ, che khuất, ánh sáng thay đổi và mất cân bằng lớp là các khó khăn chính.

Yêu cầu tối thiểu là huấn luyện YOLOv8 và Faster R-CNN, đánh giá mAP@0.5 và mAP@0.5:0.95, đồng thời phân tích riêng hiệu năng trên biển nhỏ. Các mở rộng được nêu là xử lý mất cân bằng lớp, tiling ảnh độ phân giải cao và chạy trên video real-time.

## Mốc và yêu cầu nộp

- Proposal: cuối tuần 1, tối đa 2 trang. Bản hiện có tại `docs/proposal_milestone/Proposal.pdf` tự ghi là bản tái dựng kế hoạch nghiên cứu.
- Milestone report: cuối tuần 3, tối đa 4 trang. Bản hiện có tại `docs/proposal_milestone/Milestone.pdf`, ghi tiến độ thực tế đến 03/12/2026.
- Bản cuối: tuần 6; báo cáo tối đa 8 trang nội dung, ngoài ra không tính References, Limitations và Appendix.
- Báo cáo dùng template ACL, tiếng Việt, chế độ không ẩn danh, ghi đủ họ tên và mã sinh viên của cả 3 thành viên; cần khai báo việc dùng AI.
- Mã nguồn cần README, dependencies và script/notebook tái tạo bảng kết quả chính; kèm slide 10–12 phút và demo nếu có.
- Đề bài chỉ ghi mốc theo tuần, không ghi ngày lịch cụ thể. Hạn theo ngày cần xác minh với giảng viên/nhóm.

## Nhiệm vụ của Hoàng Anh theo phân công

Phân công 14 ngày tại `Phan_cong_cong_viec.docx` giao Hoàng Anh phụ trách dữ liệu, EDA, tổng hợp kiểm tra nhãn và phân tích lỗi, phần mở rộng mất cân bằng lớp, và soạn phần dữ liệu/phân tích. Sản phẩm dự kiến gồm bảng rà soát nhãn, 20–30 ví dụ lỗi, biểu đồ EDA, mã/cấu hình/log và bảng AP theo lớp trước/sau xử lý mất cân bằng, cùng phần viết báo cáo.

Proposal ghi Hoàng Tuấn Anh (24022249) phụ trách khảo sát mất cân bằng lớp; milestone lặp lại phần phân công này. Điều này khớp trực tiếp với đề bài: xử lý mất cân bằng lớp là một mở rộng được đề xuất; phân tích biển nhỏ thuộc yêu cầu tối thiểu. Tiling và video được giao cho Vũ Thế Anh. Báo cáo milestone nói các mở rộng chưa có kết quả thực nghiệm được xác minh.

## Cấu trúc dự án đã rà soát

| Thư mục / tệp | Nội dung |
|---|---|
| `docs/de_bai/Document.pdf` | Đề bài chính thức 5 trang. |
| `docs/proposal_milestone/` | Proposal 2 trang và milestone 3 trang. |
| `docs/tai_lieu_tham_khao/` | Danh sách bài đã đọc, PDF YOLO/Faster R-CNN/SAHI, BibTeX và script tải tài liệu. |
| `docs/bao_cao_hang_ngay/` | Báo cáo ngày 02/12, phân công 14 ngày và README giải thích phân công. |
| `bao_cao_eda/` | Báo cáo EDA, biểu đồ, kiểm tra split v2, ảnh trùng và 16 nhóm ảnh đối chiếu. |
| `data/raw/traffic_train/` | Dữ liệu gốc cục bộ; thư mục dự án hiện có 4.500 ảnh và annotation theo thống kê. |
| `datasets/vn_signs/` | Bản dữ liệu YOLO cục bộ gồm ảnh/nhãn; có train và validation. |
| `ket_qua_v2/` | Split v2, cấu hình, log/chỉ số validation YOLO và Faster R-CNN, báo cáo so sánh. |
| `yolov8_results/runs/` | Checkpoint, args, CSV/biểu đồ từ các lần train cục bộ; các lần chạy cần được kiểm tra trước khi chọn baseline cho thí nghiệm mới. |
| `yolov8_results/reports/` | Báo cáo một số lần chạy YOLO, chỉ số từng lớp và ảnh validation. |
| `check/` | 5 ảnh kiểm tra nhãn. |
| Script gốc | `setup_data.py`, `convert_to_yolo.py`, `train_yolov8.py`, `run_all.py`, `check_labels.py`, `inspect_data.py`. |
| Script thí nghiệm v2 | `prepare_split.py`, `tao_split_v2_reviewed.py`, `train_y1_v2.py`, `train_y2_v2_1280.py`, `train_fasterrcnn.py`. |
| Script đánh giá/phân tích | `compare_yolo_val.py`, `evaluate_frcnn_val.py`, `danh_gia_coco.py`, `do_toc_do_yolo_frcnn_val.py`, `phan_tich_theo_lop.py`, `phan_tich_yolo_val.py`, `minh_hoa_bien_nho.py`, `kiem_tra_coverage.py`, `kiem_tra_v2.py`, `compare_test_v2.py`. |

Các thư mục `data/`, `datasets/`, `*.pt` và phần lớn hiện vật train là cục bộ/được `.gitignore` loại khỏi repo. Trong snapshot này, `data/` có 5.089 tệp, `datasets/` 9.003 tệp, `yolov8_results/` 119 tệp. Không coi các tệp cục bộ này là đầu vào tái lập cho người khác nếu chưa có hướng dẫn tải và checksum.

## Danh mục tài liệu và kết quả có sẵn

- Thống kê dữ liệu gốc: `bao_cao_thong_ke.md` ghi 4.500 ảnh, 11.000 annotation ban đầu và 38 `street_id`; 8.656/2.125/219 box nhỏ/vừa/lớn trước xử lý.
- EDA split v1: `bao_cao_eda/bao_cao.md` ghi train/val/test 3.595/445/460; sau loại box trùng chính xác còn 10.830 box, trong đó 8.491/2.121/218 nhỏ/vừa/lớn.
- Kiểm tra ảnh trùng/nhãn v2: `bao_cao_eda/kiem_tra_lai_v2.md`, `kiem_tra_coverage_v2.json`, `ra_soat_anh_trung.md`.
- Kết quả validation tham chiếu: `ket_qua_v2/bao_cao_so_sanh_validation.md` ghi YOLOv8s 1280 đạt mAP@0.5 69,72%, mAP@0.5:0.95 45,94%, AP nhỏ 42,67%; cùng tài liệu ghi rõ validation được dùng chọn mô hình và test đã từng được xem.
- Phân công ghi Minh đã thực hiện YOLOv8, Faster R-CNN, kiểm tra nhãn và phân tích lỗi. Cần ghi đóng góp theo lịch sử thực tế, không nhận phần đã làm của người khác.

## Kết luận ngày 1 và việc cần theo dõi

- Đã đọc đề bài, xác nhận phạm vi chung, mốc theo tuần, yêu cầu ACL và sự tương ứng giữa phần việc của Hoàng Anh với phần mở rộng mất cân bằng lớp/phân tích biển nhỏ.
- Chưa có ngày lịch cụ thể cho các mốc; cần hỏi giảng viên hoặc nhóm.
- Proposal và milestone đã có trong repo. Chưa thấy báo cáo ACL cuối, slide hay video demo trong danh mục tệp được Git theo dõi.
- Milestone ghi nhóm bắt đầu triển khai 01/12/2026 và báo cáo tiến độ đến 03/12/2026, đồng thời đối chiếu tiến độ với mục tiêu tuần 3; tài liệu nói rõ tuần kế hoạch không biểu thị thời lượng thực tế. Cần bảo đảm phần trình bày tiến độ cuối cùng giải thích rõ cách ánh xạ này.
- Chưa có ngày lịch nộp chính thức trong đề bài hoặc hai PDF; chỉ có mốc cuối tuần 1/3/6. Cần xác minh ngày lịch với giảng viên/nhóm.
- Trước thí nghiệm mất cân bằng, phải chọn đúng checkpoint baseline khớp split v2, rồi so sánh AP từng lớp trên cùng validation. Kết quả tham chiếu hiện tại chưa đủ chứng minh checkpoint nào trong `yolov8_results/runs/` là baseline tương thích.
