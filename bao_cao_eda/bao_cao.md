# Báo cáo EDA dữ liệu split v1

- Ảnh: 4500; train/val/test: {'train': 3595, 'val': 445, 'test': 460}.
- Box sau loại trùng chính xác: 10830; số box trung bình mỗi ảnh: 2.41.
- Theo diện tích: {'small': 8491, 'medium': 2121, 'large': 218}.
- Nhóm ảnh trùng byte theo SHA-256: 16; nhóm trùng giữa các tập: 0.
- Biểu đồ kích thước giới hạn 200 pixel; số box ngoài giới hạn: 5.

## Số box theo lớp

- 1: Cấm ngược chiều — 1377
- 2: Cấm dừng và đỗ — 2199
- 3: Cấm rẽ — 550
- 4: Giới hạn tốc độ — 938
- 5: Cấm còn lại — 1759
- 6: Nguy hiểm — 3008
- 7: Hiệu lệnh — 999

Biểu đồ vị trí dùng tọa độ tâm box chuẩn hóa. Kiểm tra SHA-256 chỉ phát hiện ảnh có nội dung file giống hệt; không phát hiện ảnh gần trùng hoặc cùng cảnh. 50 ảnh vẽ nhãn là mẫu kiểm tra, không chứng minh toàn bộ annotation chính xác.
