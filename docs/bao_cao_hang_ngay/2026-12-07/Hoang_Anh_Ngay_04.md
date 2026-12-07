# Hoàng Anh — Ngày 4: Bảng nhãn, số liệu lớp và phần dữ liệu

**Ngày thực hiện:** 07/12/2026

## 1. Bản nháp phần Dữ liệu cho báo cáo

Nhóm sử dụng bộ ZA Traffic 2020, gồm ảnh giao thông đường phố Việt Nam và annotation COCO cho bảy nhóm biển báo. Metadata ban đầu ghi nhận 4.500 ảnh, 11.000 hộp và 38 `street_id`. Vì nhiều ảnh là các khung hình trùng nội dung, nhóm tạo phiên bản v2 sau rà soát các nhóm ảnh trùng byte. Phiên bản v2 gồm 4.469 ảnh và 10.749 hộp.

Để hạn chế rò rỉ giữa các khung hình cùng tuyến đường, v2 được chia theo `street_id` với seed 42: train có 3.573 ảnh từ 30 tuyến, validation có 441 ảnh từ 4 tuyến và test có 455 ảnh từ 4 tuyến. Các danh sách split hiện có không dùng chung tuyến giữa các tập. Mọi so sánh mô hình đã báo cáo sử dụng cùng validation v2 gồm 441 ảnh.

Bảy lớp được giữ theo ánh xạ COCO: cấm ngược chiều, cấm dừng và đỗ, cấm rẽ, giới hạn tốc độ, cấm còn lại, nguy hiểm và hiệu lệnh. Bảng dưới cho thấy mất cân bằng rõ trong train: lớp nguy hiểm có 2.279 hộp, gần gấp năm lần lớp cấm rẽ có 456 hộp. Đề tài cũng có nhiều biển nhỏ; thống kê dữ liệu gốc trong milestone ghi 8.656 hộp nhỏ trên 11.000 hộp ban đầu. Số liệu kích thước này là của annotation gốc, không phải thống kê lại sau khi tạo v2.

Ảnh được giữ ở độ phân giải gốc. Nhãn YOLO dùng tọa độ chuẩn hóa; đánh giá COCO dùng hộp `xywh` và category ID. Các ảnh trùng byte được xử lý theo `split_v2_change_log.json` và quyết định ở `split_v2_decisions.json`. Đây là thao tác khử trùng lặp, không phải bảo đảm tất cả nhãn đã được xác nhận thủ công.

## 2. Số hộp theo lớp và split v2

| ID | Lớp | Train | Validation | Test | Tổng v2 |
|---:|---|---:|---:|---:|---:|
| 1 | Cấm ngược chiều | 1.058 | 106 | 204 | 1.368 |
| 2 | Cấm dừng và đỗ | 1.817 | 127 | 240 | 2.184 |
| 3 | Cấm rẽ | 456 | 47 | 46 | 549 |
| 4 | Giới hạn tốc độ | 778 | 71 | 82 | 931 |
| 5 | Cấm còn lại | 1.375 | 101 | 270 | 1.746 |
| 6 | Nguy hiểm | 2.279 | 452 | 250 | 2.981 |
| 7 | Hiệu lệnh | 758 | 113 | 119 | 990 |
| **Tổng** |  | **8.521** | **1.017** | **1.211** | **10.749** |

Lưu ý: tổng theo lớp v2 khác số gốc trong `bao_cao_thong_ke.md`, vì thống kê gốc được lập trước quá trình xử lý trùng và tạo split v2. Không gộp hai bảng thành một phân bố duy nhất.

## 3. Bảng rà soát nhãn / lỗi quan sát

Rà soát thủ công ngày 3 đã xem 28 ảnh validation, mỗi lớp 4 ảnh, chọn box có diện tích 150–1.023 px². Tóm tắt:

| Hạng mục | Kết quả rà soát | Kết luận |
|---|---|---|
| Vị trí box | 28/28 box nằm trên vật thể có dạng biển báo; không thấy box lệch rõ khỏi biển. | Không sửa tọa độ chỉ dựa trên mẫu này. |
| Lớp giới hạn tốc độ | Các mẫu 8120, 12207, 12424 cho thấy biển “60” trong box. | Nhãn lớp 4 phù hợp ở các ví dụ này. |
| Lớp cấm còn lại | Mẫu 11106 và 8317 có biển hạn chế chiều cao “3,3 m”. | Nhãn nhóm lớp 5 có vẻ phù hợp. |
| Độ rõ nhãn | Nhiều biển chỉ 13–33 px mỗi chiều, biểu tượng không đọc chắc chắn. | Giữ nhãn gốc; ghi chưa xác định thay vì tự sửa. |
| Dự đoán mô hình | Không có checkpoint/prediction v2 trong checkout hiện tại. | Chưa lập được cột dự đoán và bảng lỗi mô hình. |

Danh sách đủ 28 ảnh, category, tọa độ box và nhận xét ở `Hoang_Anh_Ngay_03.md`. Đây là rà soát nhãn bằng mắt, không phải kết luận 28 dự đoán đúng/sai.

## 4. Trường hợp cần lưu ý và giới hạn nhãn

- Nhóm ảnh trùng 7 và 8 có tổng cộng 5 annotation bất đồng lớp theo `kiem_tra_coverage_v2.json`; nhãn tốc độ 60 được ghi lớp 4 thay cho lớp 5 sau rà soát. Quyết định có ghi nhận nhưng không chứng minh các nhãn khác trong nhóm hoàn toàn đúng.
- Nhóm 11 có nhiều box lớp 6 chồng lên cùng một biển cảnh báo nhỏ; v2 giữ một box.
- Cả 16 quyết định trong `split_v2_decisions.json` còn trạng thái `proposed`; nhiều quy tắc có ghi cần xem lại. Tài liệu coverage nói không phát hiện box tương ứng bị bỏ khi đối chiếu theo IoU, nhưng cũng nói điều đó không chứng minh nhãn nghĩa đúng hoặc đầy đủ.
- Dò SHA-256 chỉ tìm ảnh byte-identical, không tìm ảnh gần trùng/cùng cảnh. Mẫu 28 ảnh không có tính đại diện thống kê để ước lượng tỷ lệ lỗi của toàn bộ dữ liệu.
- Test đã từng được xem trong quá trình rà nhãn và đánh giá trước đây theo báo cáo milestone; không mô tả test là tập hoàn toàn chưa tiếp cận.
- Metrics v2 hiện có là AP tổng thể/nhóm kích thước; JSON không có AP từng lớp. Các bảng `per_class.csv` đang lưu dưới `yolov8_results/reports/` gắn với các lần chạy v1, nên không dùng thay cho AP từng lớp v2.

## 5. Phần chưa thể khép

Ngày 4 đã hoàn thiện số liệu lớp, phần nháp dữ liệu và giới hạn nhãn. Bảng lỗi mô hình chưa hoàn tất vì thiếu checkpoint và dự đoán v2. Cấu hình đã lưu trỏ tới `experiments/Y2_v2_yolov8s_1280/weights/best.pt`, nhưng tệp này không có trong checkout. Muốn hoàn thiện bảng theo kế hoạch cần checkpoint đó hoặc file `yolo1280_predictions.json` tương ứng với cùng validation v2.

## Nguồn

- `docs/de_bai/Document.pdf`, `docs/proposal_milestone/Milestone.pdf`
- `ket_qua_v2/split_v2_summary.json`, `ket_qua_v2/splits/`
- `ket_qua_v2/split_v2_decisions.json`, `ket_qua_v2/split_v2_change_log.json`
- `bao_cao_eda/kiem_tra_coverage_v2.json`, `bao_cao_eda/kiem_tra_lai_v2.md`
- `bao_cao_thong_ke.md`, `bao_cao_eda/bao_cao.md`
