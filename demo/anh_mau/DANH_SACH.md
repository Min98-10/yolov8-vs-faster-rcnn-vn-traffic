# Ảnh dùng cho buổi demo

Ảnh lấy từ tập validation v2. Số liệu đo bằng đúng ba checkpoint trong ứng dụng demo, confidence 0,25 và IoU 0,45 (mặc định trên giao diện). Nhãn trùng trên cùng một biển (cùng lớp, IoU từ 0,5) đã được gộp khi đếm. "Đúng" là khớp nhãn và IoU từ 0,5. Thư mục `ket_qua_du_phong` là kết quả YOLOv8s 1280 đã vẽ sẵn, dùng khi demo gặp sự cố.

## 1_tung_loai_bien

| Ảnh | Biển trong ảnh | YOLO 1280 | YOLO 640 | Faster R-CNN |
|---|---|---|---|---|
| 17.png | 1 Cấm dừng và đỗ | 1/1 đúng, 0 thừa | 1/1 đúng, 1 thừa | 1/1 đúng, 1 thừa |
| 3016.png | 1 Nguy hiểm | 1/1 đúng, 0 thừa | 1/1 đúng, 0 thừa | 1/1 đúng, 1 thừa |
| 3159.png | 1 Cấm rẽ | 1/1 đúng, 0 thừa | 1/1 đúng, 0 thừa | 1/1 đúng, 1 thừa |
| 3554.png | 1 Cấm ngược chiều, 1 Hiệu lệnh | 2/2 đúng, 0 thừa | 2/2 đúng, 0 thừa | 2/2 đúng, 0 thừa |
| 3827.png | 1 Cấm còn lại | 1/1 đúng, 0 thừa | 1/1 đúng, 1 thừa | 1/1 đúng, 0 thừa |
| 8452.png | 1 Hiệu lệnh | 1/1 đúng, 0 thừa | 1/1 đúng, 0 thừa | 1/1 đúng, 0 thừa |
| 11135.png | 3 Giới hạn tốc độ | 3/3 đúng, 0 thừa | 3/3 đúng, 1 thừa | 3/3 đúng, 0 thừa |

## 2_nhieu_bien

| Ảnh | Biển trong ảnh | YOLO 1280 | YOLO 640 | Faster R-CNN |
|---|---|---|---|---|
| 3702.png | 1 Nguy hiểm, 1 Cấm ngược chiều, 1 Hiệu lệnh | 3/3 đúng, 0 thừa | 3/3 đúng, 0 thừa | 3/3 đúng, 0 thừa |
| 9399.png | 1 Cấm dừng và đỗ, 2 Nguy hiểm, 1 Cấm còn lại | 4/4 đúng, 0 thừa | 3/4 đúng, 0 thừa | 4/4 đúng, 2 thừa |
| 12210.png | 5 Giới hạn tốc độ, 1 Cấm ngược chiều, 1 Hiệu lệnh, 2 Cấm dừng và đỗ, 2 Nguy hiểm | 11/11 đúng, 0 thừa | 7/11 đúng, 2 thừa | 11/11 đúng, 2 thừa |
| 12424.png | 4 Giới hạn tốc độ, 1 Cấm dừng và đỗ, 1 Nguy hiểm, 1 Cấm ngược chiều, 1 Hiệu lệnh | 8/8 đúng, 0 thừa | 8/8 đúng, 2 thừa | 8/8 đúng, 0 thừa |

## 3_bien_nho_1280_hon_640

| Ảnh | Biển trong ảnh | YOLO 1280 | YOLO 640 | Faster R-CNN |
|---|---|---|---|---|
| 3414.png | 1 Cấm còn lại | 1/1 đúng, 0 thừa | 0/1 đúng, 1 thừa | 1/1 đúng, 0 thừa |
| 8909.png | 1 Nguy hiểm | 1/1 đúng, 0 thừa | 0/1 đúng, 1 thừa | 1/1 đúng, 0 thừa |
| 9486.png | 1 Cấm còn lại | 1/1 đúng, 0 thừa | 0/1 đúng, 1 thừa | 0/1 đúng, 0 thừa |
| 10754.png | 1 Nguy hiểm | 1/1 đúng, 0 thừa | 0/1 đúng, 0 thừa | 1/1 đúng, 0 thừa |

## 4_mo_hinh_sai

| Ảnh | Biển trong ảnh | YOLO 1280 | YOLO 640 | Faster R-CNN |
|---|---|---|---|---|
| 6948.png | 3 Giới hạn tốc độ, 1 Cấm dừng và đỗ, 1 Cấm còn lại, 1 Nguy hiểm, 1 Cấm ngược chiều, 1 Hiệu lệnh | 4/8 đúng, 1 thừa | 1/8 đúng, 2 thừa | 2/8 đúng, 2 thừa |
| 8195.png | 2 Nguy hiểm, 5 Giới hạn tốc độ, 2 Cấm dừng và đỗ | 5/9 đúng, 4 thừa | 0/9 đúng, 3 thừa | 3/9 đúng, 5 thừa |
| 10460.png | 2 Cấm dừng và đỗ, 4 Cấm còn lại, 2 Nguy hiểm, 1 Cấm ngược chiều, 1 Hiệu lệnh, 1 Cấm rẽ | 6/11 đúng, 0 thừa | 0/11 đúng, 2 thừa | 4/11 đúng, 7 thừa |
| 11470.png | 2 Cấm dừng và đỗ, 5 Giới hạn tốc độ, 2 Nguy hiểm, 1 Cấm ngược chiều, 1 Hiệu lệnh, 1 Cấm còn lại | 8/12 đúng, 2 thừa | 4/12 đúng, 3 thừa | 10/12 đúng, 5 thừa |

## Video (thư mục `demo/video_mau`)

Cắt từ "Hanoi2.webm" của Poiana11, Wikimedia Commons, giấy phép CC0: https://commons.wikimedia.org/wiki/File:Hanoi2.webm

- `goc_16s.mp4`: giây 135-151 của video gốc.
- `goc_34s.mp4`: ghép hai đoạn, giây 135-151 và 87-105.

Video không có nhãn thật nên không dùng để tính độ chính xác. Các đoạn được chọn vì có biển báo rõ. Bản đã nhận diện sẵn là `da_nhan_dien_16s.mp4` và `da_nhan_dien_34s.mp4`.
