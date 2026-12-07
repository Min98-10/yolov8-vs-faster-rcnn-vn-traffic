# Hoàng Anh — Ngày 3: Rà soát thủ công nhãn biển nhỏ

**Ngày thực hiện:** 07/12/2026

## Mục tiêu và cách chọn mẫu

Đối chiếu annotation COCO gốc với ảnh RGB, không chạy detector. Chọn 28 ảnh validation v2, mỗi lớp 4 ảnh, có box diện tích từ 150 đến dưới 1.024 pixel². Mẫu được chia đều theo 7 lớp để kiểm tra tính hợp lý của vị trí box và khả năng đọc lớp. Tập test không được dùng.

Script tạo mẫu và ảnh xem phóng to: `audit_nhan_ngay3.py`. Ảnh xem trước và CSV manifest được tạo trong thư mục Temp của máy, không nằm trong repo; chạy lại script để tạo lại.

## Kết quả rà soát

Ở cả 28 ví dụ, box GT đều nằm trên một vật thể có dạng biển báo trong ảnh. Không thấy trường hợp box rõ ràng đặt lệch khỏi biển. Tuy nhiên, nhiều biển chỉ rộng/cao 13–33 pixel ở ảnh gốc; phóng to không khôi phục được chi tiết đã mất. Vì vậy, với phần lớn mẫu, có thể kiểm tra sự hiện diện/vị trí chung của biển nhưng không xác nhận chắc chắn lớp chính xác hoặc toàn bộ nhãn trong cảnh.

| Ảnh | Lớp GT | Box xywh (px) | Nhận xét thủ công |
|---|---|---|---|
| 3371.png | Cấm ngược chiều (1) | 554, 484, 14, 13 | Box đặt trên biển nhỏ ven đường; biểu tượng mờ, chưa xác nhận chắc lớp. |
| 12389.png | Cấm ngược chiều (1) | 469, 347, 17, 17 | Có biển trên cột; box bao vùng biển, chi tiết biểu tượng chưa rõ. |
| 6195.png | Cấm ngược chiều (1) | 20, 284, 24, 22 | Biển ở sát mép trái ảnh; box có vẻ trúng biển, lớp khó đọc. |
| 12328.png | Cấm ngược chiều (1) | 323, 329, 32, 27 | Biển trên cột nhìn thấy được; ảnh phóng vẫn mờ, nên giữ nhãn hiện tại, chưa đủ căn cứ sửa. |
| 6632.png | Cấm dừng và đỗ (2) | 856, 274, 13, 13 | Box nằm trên biển cấm nhỏ; ký hiệu không đọc rõ. |
| 12210.png | Cấm dừng và đỗ (2) | 922, 340, 15, 17 | Biển tròn trên cột có mặt trong crop; lớp cần xem ảnh gốc độ phân giải cao hơn để xác nhận. |
| 9575.png | Cấm dừng và đỗ (2) | 770, 168, 20, 21 | Biển cấm ở cột ven đường; box hợp vị trí, biểu tượng chưa đủ rõ. |
| 499.png | Cấm dừng và đỗ (2) | 839, 273, 27, 27 | Biển tròn ven đường; box bao biển, không thấy lệch rõ. |
| 12192.png | Cấm rẽ (3) | 832, 323, 13, 14 | Biển tròn nhỏ; hướng mũi tên không đọc chắc chắn. |
| 1170.png | Cấm rẽ (3) | 798, 240, 17, 16 | Biển ở cột sát lề; box đúng vùng biển, lớp chưa thể kết luận chắc bằng ảnh này. |
| 3253.png | Cấm rẽ (3) | 835, 501, 18, 19 | Có biển nhỏ trên cột; chi tiết biểu tượng/viền mờ, cần người rà nhãn xem bản gốc. |
| 12154.png | Cấm rẽ (3) | 1168, 579, 28, 29 | Biển cấm rẽ nhìn thấy trong crop; box đặt đúng vùng biển. |
| 11470.png | Giới hạn tốc độ (4) | 378, 351, 14, 14 | Biển tròn nhỏ; số tốc độ không đọc rõ ở kích thước gốc. |
| 8120.png | Giới hạn tốc độ (4) | 918, 246, 22, 21 | Biển tốc độ “60” nhìn thấy rõ trong crop; nhãn phù hợp. |
| 12207.png | Giới hạn tốc độ (4) | 519, 155, 26, 24 | Biển “60” nằm trong box; nhãn phù hợp. |
| 12424.png | Giới hạn tốc độ (4) | 685, 244, 30, 27 | Biển “60” nằm trong box; nhãn phù hợp. |
| 3433.png | Cấm còn lại (5) | 1047, 256, 15, 14 | Biển nhỏ xa; chỉ xác nhận được vị trí gần biển, chưa đọc được lớp cụ thể. |
| 9192.png | Cấm còn lại (5) | 491, 485, 16, 15 | Biển nhỏ ven đường; ký hiệu không đủ nét để xác nhận lớp. |
| 11106.png | Cấm còn lại (5) | 464, 188, 23, 20 | Biển giới hạn chiều cao gần cổng; nhãn nhóm cấm còn lại có vẻ hợp lý. |
| 8317.png | Cấm còn lại (5) | 442, 150, 33, 29 | Biển “3,3 m” ở cổng được bao bởi box; nhãn nhóm cấm còn lại có vẻ hợp lý. |
| 3177.png | Nguy hiểm (6) | 768, 532, 13, 13 | Biển cảnh báo nhỏ; box đặt trên biển, hình bên trong khó đọc. |
| 3086.png | Nguy hiểm (6) | 786, 374, 17, 16 | Vật thể trong box nhỏ và mờ; cần ảnh gốc để xác nhận biểu tượng cảnh báo. |
| 7629.png | Nguy hiểm (6) | 1009, 538, 23, 21 | Biển cảnh báo tam giác có vẻ hiện diện; box đặt trên biển. |
| 10600.png | Nguy hiểm (6) | 1094, 531, 32, 29 | Biển cảnh báo ven đường nằm trong box; biểu tượng chưa đủ nét để xác nhận loại nguy hiểm. |
| 7902.png | Hiệu lệnh (7) | 559, 370, 14, 13 | Biển nhỏ trên cột; biểu tượng hiệu lệnh bị mờ. |
| 3384.png | Hiệu lệnh (7) | 507, 467, 19, 17 | Biển hiệu lệnh xanh nằm dưới biển cấm khác; box đặt trên biển xanh. |
| 10603.png | Hiệu lệnh (7) | 499, 488, 24, 23 | Biển hiệu lệnh xanh nằm trong box; nhãn có vẻ hợp lý. |
| 8452.png | Hiệu lệnh (7) | 850, 301, 28, 29 | Biển chỉ hướng xanh ven đường; box đặt đúng vùng biển. |

## Kết luận và giới hạn

- Mẫu này không phát hiện lỗi vị trí box rõ ràng. Bốn mẫu lớp 4 cho thấy số “60” nhất quán với nhãn giới hạn tốc độ; các mẫu 11106/8317 có biển hạn chế chiều cao phù hợp nhóm cấm còn lại.
- Nhiều box rất nhỏ hoặc mờ. Không thể khẳng định toàn bộ 28 nhãn lớp chính xác chỉ từ các ảnh này; các trường hợp chưa rõ được giữ nguyên, không tự sửa ground truth.
- Đây là rà soát annotation, không phải bảng phân tích lỗi dự đoán của YOLO/Faster R-CNN. Checkpoint/dự đoán v2 không có trong checkout hiện tại, nên cột dự đoán mô hình chưa thể điền một cách đáng tin cậy.
- Mẫu 28 ảnh có tính mô tả và được chọn theo lớp/kích thước box; không phải lấy mẫu ngẫu nhiên để ước lượng tỷ lệ lỗi của toàn bộ dataset.
