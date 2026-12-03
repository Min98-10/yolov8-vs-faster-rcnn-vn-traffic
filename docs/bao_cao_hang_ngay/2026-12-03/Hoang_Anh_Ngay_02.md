# Hoàng Anh — Ngày 2: Tổng hợp split, EDA và rà soát nhãn

## Phạm vi rà soát

Đối chiếu `ket_qua_v2/split_v2_summary.json`, danh sách ảnh trong `ket_qua_v2/splits/`, `bao_cao_eda/kiem_tra_v2_tai_lap.json`, báo cáo EDA, nhật ký quyết định ảnh trùng và các ghi chú rà soát annotation. Các kết quả v1 và v2 được giữ tách riêng.

## Split v2 đang dùng cho so sánh mô hình

| Tập | Ảnh | Box | Street ID |
|---|---:|---:|---:|
| Train | 3.573 | 8.521 | 30 |
| Validation | 441 | 1.017 | 4 |
| Test | 455 | 1.211 | 4 |
| **Tổng** | **4.469** | **10.749** | **38** |

Ba danh sách split có lần lượt 3.573, 441 và 455 dòng, khớp số ảnh trong summary v2. `kiem_tra_v2_tai_lap.json` cũng ghi không có lỗi kiểm tra nhất quán/kích thước. Phạm vi kiểm tra này không xác nhận nhãn đúng ngữ nghĩa hoặc việc không bỏ sót biển.

## EDA và mất cân bằng lớp trên train v2

| ID | Lớp | Box train | Tỷ lệ box train |
|---:|---|---:|---:|
| 1 | Cấm ngược chiều | 1.058 | 12,42% |
| 2 | Cấm dừng và đỗ | 1.817 | 21,32% |
| 3 | Cấm rẽ | 456 | 5,35% |
| 4 | Giới hạn tốc độ | 778 | 9,13% |
| 5 | Cấm còn lại | 1.375 | 16,14% |
| 6 | Nguy hiểm | 2.279 | 26,75% |
| 7 | Hiệu lệnh | 758 | 8,90% |

Lớp train nhiều nhất (ID 6) có khoảng 5 lần số box của lớp ít nhất (ID 3). Đây là số box, không phải số ảnh có lớp; phải dùng nhất quán đơn vị khi thiết kế lấy mẫu.

**Không trộn với EDA v1:** `bao_cao_eda/bao_cao.md` tổng hợp split v1 (4.500 ảnh; 3.595/445/460 ảnh train/val/test; 10.830 box sau loại trùng chính xác). Với v2, nguồn chính là summary v2 và milestone (4.469 ảnh; 10.749 box; 3.573/441/455 ảnh). Không dùng số box v1 làm baseline của thí nghiệm v2.

Thống kê dữ liệu gốc trong `bao_cao_thong_ke.md` và milestone ghi 11.000 annotation ban đầu. Phân bố box ban đầu là 8.656 nhỏ, 2.125 vừa, 219 lớn; đây là phân bố theo kích thước, khác với mất cân bằng giữa bảy lớp.

## Nhật ký ảnh trùng và trường hợp nghi vấn

- Có 16 nhóm ảnh trùng byte được rà soát: 13 nhóm train, 2 nhóm validation và 1 nhóm test. Nhật ký v2 ghi đã loại 22 ảnh train, 4 ảnh validation và 5 ảnh test; tổng số ảnh giảm từ 4.500 xuống 4.469.
- `split_v2_decisions.json` có 16 quyết định nhưng cả 16 vẫn mang `status: proposed`; quy tắc ở nhiều nhóm ghi “needs review”. Không mô tả các lựa chọn này như xác nhận nhãn đầy đủ/chính xác bằng chuyên gia.
- **Nhóm 7:** ảnh 7288, 8248, 10718 có số box và lớp không thống nhất. Quyết định giữ 8248 nêu chọn biến thể có các biển phía phải. Đối chiếu v2 còn bất đồng lớp với biển tốc độ ở ảnh 7288 và 10718; cần giữ ghi chú về quyết định lớp 4 so với lớp 5.
- **Nhóm 8:** ảnh 7426 và 10799 có bất đồng 3 annotation lớp 4/lớp 5. Ghi chú rà soát nói ba biển ghi “60”, lựa chọn lớp 4 hợp lý hơn; đây là kết luận rà soát đã ghi, không đồng nghĩa toàn bộ nhãn dữ liệu đã được duyệt.
- **Nhóm 11:** có các box lớp 6 chồng lên cùng biển cảnh báo nhỏ; lựa chọn v2 giữ một box. Cần xem box/ảnh khi làm bảng ví dụ lỗi.
- **Nhóm 16 thuộc test:** không dùng ảnh test để chọn mô hình, chọn cách xử lý mất cân bằng hay tinh chỉnh ngưỡng. Nếu có hiệu chỉnh ground truth thì phải theo quy tắc cố định, ghi trước và báo cáo minh bạch.
- EDA v1 ghi 16 nhóm trùng byte, không phát hiện trùng giữa các split. SHA-256 không phát hiện ảnh gần trùng/cùng cảnh; kiểm tra 50 ảnh là mẫu, không chứng minh mọi annotation đều đúng.

## Kết luận và đầu vào cho ngày 3

1. Dùng split v2 làm nguồn chuẩn cho các phân tích/thí nghiệm tiếp theo; ghi rõ số liệu v1 chỉ là lịch sử.
2. Lớp ID 3 (cấm rẽ) là lớp ít box nhất trên train v2; ID 6 (nguy hiểm) nhiều nhất. Ngày 5 cần chọn phương pháp cân bằng chỉ áp dụng train và đo AP từng lớp trên cùng validation.
3. Ưu tiên xem các ví dụ biển nhỏ và lỗi ở nhóm 7, 8, 11 cùng các kết quả dự đoán đã lưu; không suy diễn nhãn chuẩn khi chưa xem ảnh/đối chiếu ground truth.
4. Dùng ngày 3 để chọn 20–30 ví dụ, ghi ảnh, split, ground truth, dự đoán, loại lỗi và nhận xét; tránh lấy test để phát triển mô hình.

## Nguồn trong repo

- `ket_qua_v2/split_v2_summary.json`, `ket_qua_v2/splits/{train,val,test}.txt`
- `ket_qua_v2/split_v2_decisions.json`, `ket_qua_v2/split_v2_change_log.json`
- `bao_cao_eda/bao_cao.md`, `bao_cao_eda/ra_soat_anh_trung.md`, `bao_cao_eda/kiem_tra_lai_v2.md`
- `bao_cao_eda/kiem_tra_coverage_v2.json`, `bao_cao_eda/kiem_tra_v2_tai_lap.json`
- `bao_cao_thong_ke.md`, `ket_qua_v2/bao_cao_so_sanh_validation.md`
