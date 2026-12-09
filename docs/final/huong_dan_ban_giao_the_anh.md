# Bàn giao và trình bày – phần Thế Anh

## Tệp nên mở

- `bao_cao_cap_nhat.pdf`, `slide_cap_nhat.pdf`: bản PDF gốc kèm một trang bổ sung kết quả epoch 6. Các trang cũ được giữ nguyên; trang bổ sung cập nhật chỗ cũ nói tiling chỉ là hướng tương lai. Mã nguồn `bao_cao.tex`, `slide.tex` cũng được bổ sung, nhưng các PDF này được ghép phụ lục, không phải bản biên dịch lại từ LaTeX.
- Video: `video/demo.mp4` trong gói bàn giao; ảnh dự phòng `video/frame_120.jpg`.
- `ket_qua_tiling_video_the_anh.md`: số liệu, cấu hình, nguồn video và giới hạn. Checkpoint đi kèm là bản sao epoch 6 dùng cho các phép đo, không phải checkpoint lịch sử và không nhất thiết là checkpoint tốt nhất sau khi huấn luyện kết thúc.
- `baseline/`, `tiling/`: dự đoán, cấu hình, COCO metrics và thời gian. `training/` là ảnh chụp log và cấu hình tại thời điểm đóng gói, không phải log cuối.

## Lời trình bày ngắn

Nhóm thử chia ảnh thành mảnh 640 pixel với chồng lấn 20%, dự đoán từng mảnh rồi đưa các hộp về ảnh gốc và gộp bằng NMS. Trên 441 ảnh validation với checkpoint mới ở epoch 6, AP nhỏ tăng từ 32,10% lên 33,77%, còn AP tổng thể giảm từ 37,71% xuống 34,70%. Thời gian tăng từ 42,21 lên 136,78 ms/ảnh; GPU đang huấn luyện cùng lúc nên đây chỉ là phép đo tham khảo. Mô hình và tập validation đã dùng để lựa chọn checkpoint, vì vậy không gọi đây là đánh giá test độc lập.

Demo dùng 600 khung hình đầu từ video đường phố Hà Nội của Poiana11, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Hanoi2.webm), CC0; chưa xác minh video từ camera hành trình ô tô. Tốc độ xử lý đo được 14,51 khung hình/giây, gồm vẽ và ghi, không gồm đọc, trong lúc GPU cũng huấn luyện. Video không có nhãn để đánh giá định lượng.

## Câu hỏi có thể gặp

- **Vì sao tiling có thể giúp biển nhỏ?** Mỗi mảnh được resize để suy luận nên biển có thể chiếm nhiều pixel hơn. Hiệu quả phụ thuộc cấu hình và phải kiểm chứng bằng AP_small.
- **Vì sao chồng lấn và NMS?** Chồng lấn giúp hạn chế cắt mất biển ở biên, nhưng tạo hộp trùng; NMS gộp theo lớp sau khi chuyển về tọa độ ảnh gốc.
- **Vì sao AP nhỏ tăng mà AP tổng thể giảm?** Hai chỉ số tổng hợp các nhóm đối tượng khác nhau; cấu hình cắt có thể làm giảm khả năng phát hiện hoặc định vị đối tượng lớn. Cần thêm thí nghiệm trước khi kết luận nguyên nhân.
- **Vì sao FPS chỉ tham khảo?** GPU đồng thời huấn luyện, thời gian gồm khung đầu, gồm vẽ/ghi nhưng không gồm đọc; khác phép đo 50 ảnh trên RTX 3060 trong kết quả lịch sử.
- **Vì sao số liệu không giống bảng chính?** Bảng chính dùng checkpoint lịch sử; thí nghiệm tiling dùng checkpoint huấn luyện lại mới ở epoch 6. Không gán số liệu của checkpoint này cho checkpoint kia.

## Trước khi bảo vệ

Xác nhận với nhóm/giảng viên nội dung đóng góp, quyền chia sẻ log và dữ liệu. Mở thử PDF và video trên máy trình chiếu, kiểm tra âm thanh/cáp, chuẩn bị video và ảnh dự phòng. Nhóm chịu trách nhiệm xem lại nội dung, thuyết trình và trả lời vấn đáp. Nếu dùng checkpoint mới hơn, cần chạy lại các phép đo và cập nhật tài liệu thay vì thay riêng tệp checkpoint.
