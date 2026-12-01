# So sánh YOLOv8s 1280 và Faster R-CNN trên validation v2

Cùng 441 ảnh validation, ground truth COCO v2, COCOeval, confidence 0,001 và tối đa 100 dự đoán/ảnh. YOLO: imgsz 1280, NMS IoU 0,7, checkpoint epoch 55. Faster R-CNN: min_size 800, max_size 1333, NMS IoU 0,5, checkpoint epoch 18.

| Chỉ số | YOLOv8s 1280 | Faster R-CNN |
|---|---:|---:|
| mAP@0.5 | 69,72% | 63,01% |
| mAP@0.5:0.95 | 45,94% | 39,10% |
| AP nhỏ | 42,67% | 33,64% |
| AP vừa | 62,51% | 63,05% |
| AP lớn | 68,51% | 73,75% |
| Thời gian trung bình | 39,97 ms/ảnh | 88,92 ms/ảnh |
| FPS | 25,02 | 11,25 |

Đo tốc độ trên cùng 50 ảnh validation, batch 1, RTX 3060, 10 lượt làm nóng, gồm đọc ảnh, tiền xử lý, suy luận, NMS và chuyển kết quả về CPU, không gồm vẽ/lưu ảnh. Đây là phép đo một lần; GPU còn phục vụ desktop.

Các mô hình dùng độ phân giải đầu vào và NMS khác nhau. YOLO 1280 thay batch 8 xuống 4 sau epoch 2. Tập validation đã được dùng chọn mô hình; kết quả không phải đánh giá test độc lập. Một số ảnh test cũng đã được xem khi rà soát nhãn và phân tích kết quả trước đây.
