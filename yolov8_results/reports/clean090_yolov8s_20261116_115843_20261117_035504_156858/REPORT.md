# Kết quả đánh giá mô hình

- Thời điểm lập báo cáo: 2026-11-17T03:55:30.321305+07:00
- Thư mục huấn luyện: `C:\traffic\runs\detect\clean090_yolov8s_20261116_115843`
- Trọng số đánh giá: `C:\traffic\runs\detect\clean090_yolov8s_20261116_115843\weights\best.pt`
- Tập đánh giá: val.

| Chỉ số | Kết quả |
| --- | --- |
| precision | 0.8731 (87.31%) |
| recall | 0.6301 (63.01%) |
| mAP50 | 0.7023 (70.23%) |
| mAP50-95 | 0.4734 (47.34%) |

## Theo từng lớp

| Lớp | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| Cấm ngược chiều | 0.9253 | 0.6195 | 0.7060 | 0.4409 |
| Cấm dừng và đỗ | 0.9559 | 0.7581 | 0.8234 | 0.5811 |
| Cấm rẽ | 0.7891 | 0.6415 | 0.7305 | 0.5295 |
| Giới hạn tốc độ | 0.7913 | 0.6325 | 0.6756 | 0.4688 |
| Cấm còn lại | 0.8351 | 0.5276 | 0.6414 | 0.4427 |
| Nguy hiểm | 0.9075 | 0.6266 | 0.6695 | 0.4397 |
| Hiệu lệnh | 0.9073 | 0.6048 | 0.6699 | 0.4108 |

Các chỉ số nằm trong khoảng 0–1; giá trị cao hơn thể hiện kết quả tốt hơn theo từng chỉ số.
Precision phản ánh mức đúng của dự đoán; recall phản ánh khả năng tìm đủ đối tượng.
mAP50-95 đánh giá ở nhiều ngưỡng IoU và khắt khe hơn mAP50.
Validation được dùng khi chọn mô hình nên chưa thể hiện chất lượng trên tập test độc lập.

Biểu đồ và ma trận nhầm lẫn nằm trong `validation/`. Số liệu các epoch nằm trong `results.csv` nếu có.
Trọng số không được sao chép vào báo cáo: hãy giữ cả thư mục huấn luyện gốc để sử dụng mô hình về sau.
