# Kết quả tiling và video – checkpoint tạm thời

## Cập nhật: checkpoint epoch 6

Đã chạy lại trên cùng 441 ảnh validation với bản sao checkpoint mới tốt nhất tại thời điểm chạy, epoch 6, tại `experiments/theanh_epoch6/checkpoint.pt`. Cấu hình inference, phương pháp và điều kiện đo như bên dưới. Đây vẫn là checkpoint tạm thời, không phải checkpoint cũ của nhóm hay kết quả huấn luyện cuối.

| Chỉ số | Toàn ảnh | Tiling |
| --- | ---: | ---: |
| AP@0.5:0.95 | 37,71% | 34,70% |
| AP@0.5 | 62,29% | 65,31% |
| AP nhỏ | 32,10% | 33,77% |
| Thời gian trung bình | 42,21 ms/ảnh | 136,78 ms/ảnh |

AP nhỏ tăng 1,67 điểm phần trăm, trong khi AP tổng thể giảm 3,01 điểm và thời gian tăng khoảng 3,24 lần. GPU đồng thời huấn luyện; thời gian có tính lần đầu, không gồm đọc ảnh, chỉ để tham khảo. Không suy rộng kết quả sang mọi cấu hình tiling. Các file cấu hình, dự đoán và số liệu nằm trong `experiments/theanh_epoch6/baseline/` và `tiling/`.

Video mới: `experiments/theanh_epoch6/video/demo.mp4`, 600 khung hình (~20 giây), đọc lại thành công; ảnh dự phòng `frame_120.jpg`. Tốc độ xử lý là 14,51 khung hình/giây trong lúc GPU đồng thời huấn luyện, gồm vẽ và ghi, không gồm đọc, có tính khung đầu; FPS phát lại là 29,97. Một khung hình được kiểm tra có hai box trên biển báo; video không có nhãn để đánh giá định lượng. Nguồn video: Poiana11, [Hanoi2.webm, Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Hanoi2.webm), CC0; chưa xác minh là camera hành trình ô tô.

## Thử nghiệm trước: checkpoint epoch 4

## Thiết lập

Ngày 09/12/2026, dùng bản sao checkpoint YOLOv8s mới được huấn luyện đến **epoch 4**, batch 2, ảnh đầu vào 1280. Checkpoint được lưu tại `experiments/theanh_thunghiem/checkpoint.pt`; SHA-256 đầy đủ nằm trong `settings.json` của từng lần chạy. Đây không phải checkpoint lịch sử của nhóm và quá trình huấn luyện vẫn tiếp tục.

Đánh giá 441 ảnh validation v2 được khôi phục theo danh sách và đối chiếu số lượng; dùng COCOeval, confidence 0,001, NMS IoU 0,7, tối đa 100 dự đoán/ảnh. Baseline xử lý toàn ảnh. Tiling dùng mảnh 640×640 pixel, chồng lấn 20%, suy luận từng mảnh với imgsz 1280, ánh xạ box về ảnh gốc và NMS theo lớp; không kết hợp dự đoán toàn ảnh. Thứ tự bảy lớp checkpoint đã được đối chiếu với tên lớp COCO.

| Chỉ số | Toàn ảnh | Tiling |
| --- | ---: | ---: |
| AP@0.5:0.95 | 35,17% | 29,65% |
| AP@0.5 | 58,50% | 58,42% |
| AP nhỏ | 30,46% | 29,03% |
| Thời gian trung bình | 44,03 ms/ảnh | 143,67 ms/ảnh |

Với checkpoint và cấu hình này, tiling giảm AP nhỏ khoảng 1,43 điểm phần trăm và chậm khoảng 3,26 lần. Đây là một cấu hình thử nghiệm, không chứng minh mọi cấu hình tiling đều kém. Thời gian tính từ sau đọc ảnh đến khi có dự đoán trên CPU, gồm lần đầu, không tính đọc ảnh. GPU RTX 4050 Laptop đang đồng thời huấn luyện và phục vụ desktop; kết quả tốc độ chỉ mang tính tham khảo, cần đo lại khi máy không chạy huấn luyện. Validation đã dùng để chọn checkpoint và test từng được xem/đánh giá.

Minh chứng: `experiments/theanh_thunghiem/baseline/` và `experiments/theanh_thunghiem/tiling/` chứa dự đoán, `settings.json`, `timing.json` và `coco_metrics.json`. Đây là thư mục kết quả cục bộ bị Git bỏ qua; phải sao chép riêng khi bàn giao.

## Video

Đã xử lý 600 khung hình đầu của video giao thông Hà Nội và lưu `experiments/theanh_thunghiem/video/demo.mp4`, khoảng 20 giây ở 29,97 FPS phát lại. Video nguồn: Poiana11, [Hanoi2.webm, Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Hanoi2.webm), CC0. Đây là video giao thông, chưa xác minh là camera hành trình ô tô; không có ground truth.

Mô hình dùng cùng checkpoint epoch 4, imgsz 1280, confidence 0,25, NMS IoU 0,7. Tốc độ xử lý đo được **12,64 khung hình/giây** trên RTX 4050 khi GPU đồng thời huấn luyện; tính suy luận, chuyển kết quả về CPU, vẽ và ghi khung, không tính đọc video, có gồm khung đầu. Con số này không phải FPS phát lại video và không phải kết quả đo trên máy rảnh.

Đã mở lại video, kiểm tra đủ 600 khung hình và xem khung 120: có một box nhận diện nhưng biển cấm rẽ trong khung hình không được đánh dấu. Đây là ví dụ bỏ sót, không phải đánh giá toàn bộ video. Có thể dùng `video/frame_120.jpg` làm ảnh dự phòng; cần kiểm tra video thực tế trước khi thuyết trình.
