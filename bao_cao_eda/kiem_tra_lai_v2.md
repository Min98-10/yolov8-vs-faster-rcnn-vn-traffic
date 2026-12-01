# Kiểm tra lại v2 theo từng nhóm ảnh trùng

Đã đối chiếu tất cả box trong 16 nhóm với các box của ảnh đại diện ở v2. Các box được so khớp theo IoU từ 0,30; đây là kiểm tra hỗ trợ, không phải xác nhận toàn bộ nhãn gốc.

- Không có box nào ở các bản ảnh trùng bị bỏ mà không có box tương ứng trên ảnh được giữ theo ngưỡng trên. Vì vậy, kiểm tra này không phát hiện biển nào bị bỏ sót do chọn ảnh đại diện.
- Có 5 annotation bất đồng lớp, đều thuộc nhóm 07 và 08. Nhóm 08 có ba biển ghi 60, nên chọn lớp 4 (giới hạn tốc độ) thay vì lớp 5. Nhóm 07 có biển ghi 10, nên lựa chọn lớp 4 phù hợp hơn lớp 5. Các nhóm này vẫn có thể có lỗi khác không được phép so khớp phát hiện.
- Nhóm 11: các box lớp 6 chồng lên cùng biển cảnh báo; bản v2 giữ một box.
- Các nhóm còn lại có box tương ứng cùng lớp. Việc khớp box không chứng minh biển được đánh nhãn đúng hoặc dữ liệu đầy đủ: tất cả bản sao có thể cùng thiếu một biển, và biển nhỏ có thể khó đọc.

Danh sách bất đồng chi tiết nằm ở kiem_tra_coverage_v2.json; ảnh đối chiếu tại nhom_anh_trung/. Trước khi dùng cho báo cáo, rà soát tập mẫu 50 ảnh và ghi phương pháp làm sạch; dùng cùng phiên bản dữ liệu cho hai mô hình. Không điều chỉnh theo kết quả test.
