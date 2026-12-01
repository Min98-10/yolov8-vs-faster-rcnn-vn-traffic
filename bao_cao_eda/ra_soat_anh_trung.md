# Rà soát ảnh trùng và nhãn

Đây là danh sách ưu tiên kiểm tra, không phải xác nhận nhãn đúng. Tập test cần giữ kín cho lựa chọn mô hình; chỉ sửa lỗi ground truth theo quy tắc dữ liệu cố định, ghi lại trước khi đánh giá.

| Nhóm | Tập | Ảnh và số box | Nhận xét tự động | Ảnh đối chiếu |
|---|---|---|---|---|
| 01 | train | 190.png (1), 382.png (1), 865.png (1) | cùng số box và tập lớp; tọa độ khác | [Xem](nhom_anh_trung/nhom_01.jpg) |
| 02 | train | 1503.png (2), 7120.png (2) | cùng số box và tập lớp; tọa độ khác | [Xem](nhom_anh_trung/nhom_02.jpg) |
| 03 | train | 3247.png (1), 3524.png (1), 3559.png (1), 3591.png (1), 3881.png (1) | cùng số box và tập lớp; tọa độ khác | [Xem](nhom_anh_trung/nhom_03.jpg) |
| 04 | train | 3264.png (1), 3663.png (1), 3707.png (1), 3843.png (1) | cùng số box và tập lớp; tọa độ khác | [Xem](nhom_anh_trung/nhom_04.jpg) |
| 05 | train | 5113.png (5), 5454.png (5) | cùng số box và tập lớp; tọa độ khác | [Xem](nhom_anh_trung/nhom_05.jpg) |
| 06 | train | 5653.png (2), 5924.png (2) | cùng số box và tập lớp; tọa độ khác | [Xem](nhom_anh_trung/nhom_06.jpg) |
| 07 | train | 7288.png (4), 8248.png (6), 10718.png (10) | số box khác nhau, có box chồng lấn IoU > 0,5 | [Xem](nhom_anh_trung/nhom_07.jpg) |
| 08 | train | 7426.png (4), 10799.png (8) | số box khác nhau, tập lớp khác nhau, có box chồng lấn IoU > 0,5 | [Xem](nhom_anh_trung/nhom_08.jpg) |
| 09 | train | 7590.png (2), 9300.png (5), 9478.png (2), 11652.png (2) | số box khác nhau, có box chồng lấn IoU > 0,5 | [Xem](nhom_anh_trung/nhom_09.jpg) |
| 10 | train | 8433.png (2), 9107.png (4) | số box khác nhau, có box chồng lấn IoU > 0,5 | [Xem](nhom_anh_trung/nhom_10.jpg) |
| 11 | train | 8615.png (3), 9010.png (4) | số box khác nhau, có box chồng lấn IoU > 0,5 | [Xem](nhom_anh_trung/nhom_11.jpg) |
| 12 | train | 9272.png (1), 10544.png (2) | số box khác nhau, có box chồng lấn IoU > 0,5 | [Xem](nhom_anh_trung/nhom_12.jpg) |
| 13 | train | 10350.png (2), 10483.png (1) | số box khác nhau, có box chồng lấn IoU > 0,5 | [Xem](nhom_anh_trung/nhom_13.jpg) |
| 14 | val | 1170.png (1), 1720.png (1) | cùng số box và tập lớp; tọa độ khác | [Xem](nhom_anh_trung/nhom_14.jpg) |
| 15 | val | 8201.png (1), 9189.png (2), 10215.png (2), 10613.png (1) | số box khác nhau, có box chồng lấn IoU > 0,5 | [Xem](nhom_anh_trung/nhom_15.jpg) |
| 16 | test | 6989.png (1), 8766.png (4), 8968.png (3), 9122.png (1), 9216.png (2), 11843.png (2) | số box khác nhau, có box chồng lấn IoU > 0,5 | [Xem](nhom_anh_trung/nhom_16.jpg) |

## Nhận xét đã xem trực quan

- Nhóm 08: ảnh 7426.png có ba biển giới hạn tốc độ được gán lớp 4; ảnh 10799.png còn gán các biển này thêm lớp 5. Bản 7426 là lựa chọn hợp lý hơn, nhưng vẫn cần kiểm tra đầy đủ.
- Nhóm 07: hai bản có thêm biển phía phải mà 7288.png không có; 8248.png và 10718.png cũng có mâu thuẫn lớp. Chưa tự gộp hoặc chọn nhãn.
- Nhóm 11: nhiều box lớp 6 chồng lên cùng vị trí biển nhỏ; cần kiểm tra tọa độ box và giữ một nhãn phù hợp.

Bản v2_proposed chọn ảnh ít box hơn theo quy tắc cơ học, không phải xác nhận đầy đủ. Không dùng để báo cáo chính trước khi rà soát.
