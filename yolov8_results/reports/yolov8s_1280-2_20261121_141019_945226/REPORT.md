# Kết quả đánh giá mô hình

- Thời điểm lập báo cáo: 2026-11-21T14:10:46.567269+07:00
- Thư mục huấn luyện: `C:\traffic\runs\detect\runs\detect\yolov8s_1280-2`
- Trọng số đánh giá: `C:\traffic\runs\detect\runs\detect\yolov8s_1280-2\weights\best.pt`
- Tập đánh giá: val.

| Chỉ số | Kết quả |
| --- | --- |
| precision | 0.8555 (85.55%) |
| recall | 0.6604 (66.04%) |
| mAP50 | 0.7123 (71.23%) |
| mAP50-95 | 0.4844 (48.44%) |

## Theo từng lớp

| Lớp | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| cam_nguoc_chieu | 0.8702 | 0.6460 | 0.7019 | 0.4493 |
| cam_dung_do | 0.9204 | 0.8145 | 0.8512 | 0.6025 |
| cam_re | 0.7340 | 0.6667 | 0.7284 | 0.5347 |
| gioi_han_toc_do | 0.8510 | 0.6367 | 0.6818 | 0.4628 |
| cam_con_lai | 0.7530 | 0.5806 | 0.6412 | 0.4480 |
| nguy_hiem | 0.9282 | 0.6461 | 0.6789 | 0.4506 |
| hieu_lenh | 0.9317 | 0.6322 | 0.7024 | 0.4429 |

Các chỉ số nằm trong khoảng 0–1; giá trị cao hơn thể hiện kết quả tốt hơn theo từng chỉ số.
Precision phản ánh mức đúng của dự đoán; recall phản ánh khả năng tìm đủ đối tượng.
mAP50-95 đánh giá ở nhiều ngưỡng IoU và khắt khe hơn mAP50.
Validation được dùng khi chọn mô hình nên chưa thể hiện chất lượng trên tập test độc lập.

Biểu đồ và ma trận nhầm lẫn nằm trong `validation/`. Số liệu các epoch nằm trong `results.csv` nếu có.
Trọng số không được sao chép vào báo cáo: hãy giữ cả thư mục huấn luyện gốc để sử dụng mô hình về sau.
