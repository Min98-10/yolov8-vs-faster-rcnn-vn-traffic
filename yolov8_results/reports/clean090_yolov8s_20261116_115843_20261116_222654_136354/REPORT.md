# Kết quả đánh giá mô hình

- Thời điểm lập báo cáo: 2026-11-16T22:27:41.518208+07:00
- Thư mục huấn luyện: `C:\traffic\runs\detect\clean090_yolov8s_20261116_115843`
- Trọng số đánh giá: `C:\traffic\runs\detect\clean090_yolov8s_20261116_115843\weights\best.pt`
- Tập đánh giá: val.

| Chỉ số | Kết quả |
| --- | --- |
| precision | 0.8259 (82.59%) |
| recall | 0.6859 (68.59%) |
| mAP50 | 0.7575 (75.75%) |
| mAP50-95 | 0.5195 (51.95%) |

## Theo từng lớp

| Lớp | Precision | Recall | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| Cấm ngược chiều | 0.8702 | 0.5472 | 0.6816 | 0.4260 |
| Cấm dừng và đỗ | 0.9383 | 0.7527 | 0.8322 | 0.5637 |
| Cấm rẽ | 0.7777 | 0.7887 | 0.8263 | 0.6149 |
| Giới hạn tốc độ | 0.6673 | 0.6885 | 0.7157 | 0.4825 |
| Cấm còn lại | 0.9002 | 0.5904 | 0.7477 | 0.5127 |
| Nguy hiểm | 0.8453 | 0.6970 | 0.7600 | 0.5234 |
| Hiệu lệnh | 0.7821 | 0.7365 | 0.7390 | 0.5135 |

Các chỉ số nằm trong khoảng 0–1; giá trị cao hơn thể hiện kết quả tốt hơn theo từng chỉ số.
Precision phản ánh mức đúng của dự đoán; recall phản ánh khả năng tìm đủ đối tượng.
mAP50-95 đánh giá ở nhiều ngưỡng IoU và khắt khe hơn mAP50.
Validation được dùng khi chọn mô hình nên chưa thể hiện chất lượng trên tập test độc lập.

Biểu đồ và ma trận nhầm lẫn nằm trong `validation/`. Số liệu các epoch nằm trong `results.csv` nếu có.
Trọng số không được sao chép vào báo cáo: hãy giữ cả thư mục huấn luyện gốc để sử dụng mô hình về sau.
