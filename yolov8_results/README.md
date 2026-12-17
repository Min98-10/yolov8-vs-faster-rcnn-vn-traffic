# Kết quả huấn luyện YOLOv8s

Thư mục này lưu kết quả của 7 lần huấn luyện YOLOv8s phát hiện 7 nhóm biển báo. Mỗi thư mục trong `runs/` chứa `results.csv`, `args.yaml` và các biểu đồ có sẵn. `reports/` chứa những báo cáo đánh giá YOLOv8 đã lưu. Đường dẫn Windows trong các báo cáo và `args.yaml` là thông tin lịch sử của máy huấn luyện, không phải đường dẫn cần dùng trên máy mới.

## Tổng hợp kết quả

Các chỉ số dưới đây lấy ở epoch có mAP50-95 validation cao nhất trong `results.csv`, không phải kết quả test độc lập. Các lần dùng dữ liệu khác nhau hoặc số epoch khác nhau không thể so sánh trực tiếp một cách công bằng.

| Thư mục | Dữ liệu | Epoch cuối / dự kiến | Epoch tốt nhất | mAP50 | mAP50-95 |
| --- | --- | ---: | ---: | ---: | ---: |
| `clean090` | vn_signs | 61/100 | 41 | 75,81% | 51,62% |
| `reviewed_v1` | vn_signs_reviewed_v1 | 17/100 | 16 | 73,89% | 49,54% |
| `baseline_1280_2` | vn_signs | 62/100 | 42 | 70,76% | 48,16% |
| `continued_1280_2` | vn_signs | 74/100 | 54 | 71,27% | 48,11% |
| `continued_1280` | vn_signs | 15/100 | 14 | 69,90% | 46,97% |
| `baseline_1280_4` | vn_signs | 4/100 | 4 | 61,82% | 39,12% |
| `baseline_1280_3` | vn_signs | 1/100 | 1 | 49,27% | 30,07% |

Các báo cáo validation được chạy riêng nên có thể khác chỉ số ghi trong quá trình train. Nhiều lần chưa đạt 100 epoch; dữ liệu hiện có không xác định được nguyên nhân dừng.

## Trọng số

Các tệp `best.pt` của bảy lần chạy này không được lưu trong Git do dung lượng. Đây là các lần huấn luyện trước thí nghiệm v2 và không dùng cho bảng kết quả trong báo cáo.
