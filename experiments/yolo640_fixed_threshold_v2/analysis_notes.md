# Nhận xét thực nghiệm — validation v2

- YOLO 640: TP=516, FP=123, FN=501; small TP/FN=369/457.
- Trên toàn bộ GT: 1280 phát hiện thêm 202 box mà 640 không đạt, trong khi 640 phát hiện 33 box mà 1280 không đạt; 299 box cả hai không đạt.
- Trên biển nhỏ: 1280 phát hiện thêm 195 box, 640 phát hiện riêng 24 box; 262 box cả hai không đạt.
- Chênh lệch recall lớn nhất: Cấm còn lại (+26.73 điểm phần trăm).
- Chênh lệch small recall lớn nhất: Cấm còn lại (+34.67 điểm phần trăm).

Các kết quả dùng confidence ≥0,25 và IoU ≥0,50; FP được phân loại bằng quy tắc gốc. Small Recall không phải AP_small. Mỗi FP nhầm lớp/định vị có thể đồng thời liên quan đến một FN, không cộng hai loại như sự kiện độc lập.

Đây là đối chiếu thực nghiệm đã có; vì batch huấn luyện thay đổi cùng độ phân giải, không thể quy toàn bộ khác biệt cho độ phân giải. Nguyên nhân các lỗi cụ thể cần kiểm tra thủ công, không được suy ra từ số đếm.
