# Kết quả huấn luyện YOLOv8s

Thư mục này lưu kết quả của 7 lần huấn luyện YOLOv8s phát hiện 7 nhóm biển báo. Mỗi thư mục trong `runs/` chứa `best.pt`, `results.csv`, `args.yaml` và các biểu đồ có sẵn. `reports/` chứa những báo cáo đánh giá YOLOv8 đã lưu. Đường dẫn Windows trong các báo cáo và `args.yaml` là thông tin lịch sử của máy huấn luyện, không phải đường dẫn cần dùng trên máy mới.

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

## Dùng trên máy khác

Các lệnh sau chạy tại thư mục gốc của repository trên Windows, sau khi clone hoặc tải ZIP. Cần Python 3.10 trở lên và internet để cài thư viện:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install ultralytics==8.4.208
.\.venv\Scripts\yolo.exe predict model=yolov8_results/runs/clean090/best.pt source=duong_dan_den_anh.jpg imgsz=1280
```

Thay `duong_dan_den_anh.jpg` bằng đường dẫn ảnh thực tế. Kết quả dự đoán được Ultralytics lưu trong `runs/detect/predict*`. Các checkpoint đã được kiểm tra tải bằng Ultralytics 8.4.208; việc cài đặt phụ thuộc vào Python và nền tảng trên máy mới. Nếu muốn đánh giá lại hoặc train, cần chuẩn bị đúng dữ liệu và cập nhật đường dẫn cấu hình theo máy mới; dữ liệu không nằm trong thư mục này.

`best.pt` là trọng số để suy luận/đánh giá. Các checkpoint lớn đã được loại trạng thái optimizer để mỗi tệp dưới giới hạn 100 MB của GitHub; chúng không dùng để tiếp tục chính xác phiên huấn luyện cũ. Bản gốc không bị thay đổi. `SHA256SUMS.txt` lưu mã kiểm tra các tệp kết quả để đối chiếu khi sao chép.

Khi đưa lên GitHub, chỉ stage thư mục này nếu chỉ muốn thêm kết quả: `git add yolov8_results`. Không đưa dữ liệu, môi trường ảo hoặc các tệp kết quả khác vào cùng commit ngoài chủ ý.
