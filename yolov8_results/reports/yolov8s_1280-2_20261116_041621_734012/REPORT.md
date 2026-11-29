# Kết quả huấn luyện YOLOv8s

- Thời điểm lập báo cáo: 2026-11-16T04:16:48.027678+07:00
- Thư mục huấn luyện: `C:\traffic\runs\detect\yolov8s_1280-2`
- Trọng số đánh giá: `C:\traffic\runs\detect\yolov8s_1280-2\weights\best.pt`
- Tập đánh giá: validation (không phải test độc lập).

| Chỉ số | Kết quả |
| --- | --- |
| precision | 0.8800 (88.00%) |
| recall | 0.6410 (64.10%) |
| mAP50 | 0.7063 (70.63%) |
| mAP50-95 | 0.4838 (48.38%) |

## Theo từng lớp

| Lớp | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| cam_nguoc_chieu | 0.8824 | 0.6681 | 0.7157 | 0.4634 |
| cam_dung_do | 0.9461 | 0.7783 | 0.8375 | 0.5960 |
| cam_re | 0.8839 | 0.6289 | 0.7138 | 0.5274 |
| gioi_han_toc_do | 0.8208 | 0.6071 | 0.6777 | 0.4617 |
| cam_con_lai | 0.7837 | 0.5305 | 0.6264 | 0.4387 |
| nguy_hiem | 0.9389 | 0.6483 | 0.6870 | 0.4749 |
| hieu_lenh | 0.9044 | 0.6255 | 0.6861 | 0.4243 |

Các chỉ số nằm trong khoảng 0–1; giá trị cao hơn thể hiện kết quả tốt hơn theo từng chỉ số.
Precision phản ánh mức đúng của dự đoán; recall phản ánh khả năng tìm đủ đối tượng.
mAP50-95 đánh giá ở nhiều ngưỡng IoU và khắt khe hơn mAP50.
Validation được dùng khi chọn mô hình nên chưa thể hiện chất lượng trên tập test độc lập.

Biểu đồ và ma trận nhầm lẫn nằm trong `validation/`. Số liệu các epoch nằm trong `results.csv` nếu có.
Trọng số không được sao chép vào báo cáo: hãy giữ cả thư mục huấn luyện gốc để sử dụng mô hình về sau.
