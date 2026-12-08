# AP theo từng lớp — validation v2

## Phạm vi và đầu vào

Phân tích dùng `datasets/vn_signs_split_v2_reviewed/annotations/val.json` (441 ảnh, 1.017 ground-truth, 7 lớp) và prediction JSON đã có:

- `experiments/compare_yolo_640_1280_val/yolo640_predictions.json`
- `experiments/compare_yolo_640_1280_val/yolo1280_predictions.json`
- `experiments/compare_yolo_frcnn_val/fasterrcnn_predictions.json`

Các file được đọc trực tiếp; không chạy inference, không huấn luyện lại và không ghi đè prediction. `phan_tich_theo_lop.py` tính AP tương tự nhưng cố định trên tập test, vì vậy `run_per_class_analysis.py` tái sử dụng cách trích xuất precision tensor của nó với đầu vào validation và bổ sung kiểm tra.

## Định nghĩa

Sử dụng `pycocotools.COCOeval` bbox, 10 ngưỡng IoU 0,50–0,95, 101 mức recall nội suy, `area=all`, `maxDets=100` và toàn bộ dự đoán lưu trong JSON; **không áp ngưỡng confidence 0,25**. Category ID được lấy theo COCO 1–7. Mỗi AP và mức chênh lệch trong CSV/JSON là số thực 0–1; nhân 100 để được phần trăm. Chênh lệch là AP1280 trừ AP640 hoặc Faster R-CNN, không phải phần trăm tương đối.

`validation_checks.json` so sánh giá trị trung bình chưa làm tròn của 7 lớp và mAP tổng thể COCOeval với `ket_qua_v2/*_val_metrics.json`, ngưỡng sai lệch tuyệt đối 1e-12. File ghi đầy đủ độ lệch; không chỉnh kết quả để ép khớp. `summary.json` lưu đường dẫn, SHA-256 của đầu vào, số prediction và hạn chế. Ảnh không có prediction được xem là không có box dự đoán, không tự coi là thiếu ảnh.

YOLOv8s 640/1280 và Faster R-CNN có kích thước đầu vào, NMS và thiết lập train khác nhau; cấu hình 1280 đã đổi batch trong quá trình train. Validation được dùng chọn mô hình nên kết quả không phải test độc lập. JSON prediction không chứng minh tuyệt đối checkpoint hoặc cấu hình đã tạo ra nó; cấu hình tham khảo trong `ket_qua_v2/bao_cao_so_sanh_validation.md` và các script gốc.

## Chạy lại

Từ thư mục gốc repository, trong môi trường đã cài NumPy, matplotlib, pycocotools:

```powershell
..\.venv\Scripts\python.exe experiments\per_class_analysis_v2\run_per_class_analysis.py
```

Script ghi lại CSV, JSON và PNG trong chính thư mục kết quả; không ghi đè đầu vào. Thiếu file bắt buộc hoặc sai số lượng/ID sẽ báo lỗi. Nếu một chỉ số không khớp log gốc, xem `validation_checks.json` để điều tra; không thay số để ép khớp. Các checkpoint và toàn bộ dataset không được đưa vào thư mục này.

## File đầu ra

- `ap50_per_class.csv`, `ap50_95_per_class.csv`: bảy lớp, số GT, AP ba mô hình và hai chênh lệch.
- `summary.json`: thiết lập, số liệu đầy đủ, đường dẫn và mã SHA-256 đầu vào.
- `validation_checks.json`: đối chiếu trung bình bảy lớp với mAP gốc.
- `figures/ap50_per_class.png`, `figures/ap50_95_per_class.png`: ba mô hình.
- `figures/yolo_resolution_comparison.png`, `figures/yolo_frcnn_comparison.png`: so sánh AP50:95.
