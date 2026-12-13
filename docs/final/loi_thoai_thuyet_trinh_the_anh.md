# Lời thoại thuyết trình — Vũ Thế Anh

Tài liệu này đi cùng file `Slide_rieng_The_Anh.pptx`. Thời lượng gợi ý: khoảng 4–5 phút, chưa tính phần mở video và trả lời câu hỏi. Hãy luyện nói theo ý, không cần đọc nguyên văn.

## Slide 1 — Giới thiệu

“Em xin chào thầy cô. Em là Vũ Thế Anh. Trong đề tài phát hiện biển báo giao thông, em xin trình bày phần khảo sát phương pháp chia ảnh, hay còn gọi là tiling, và phần video demo nhận diện biển báo. Các kết quả em trình bày sử dụng checkpoint tạm thời ở epoch 6.”

**Nhớ:** Phần trình bày của mình là tiling và video; đây là checkpoint tạm thời.

## Slide 2 — Phần việc được giao

“Phần công việc của em tập trung vào ba nội dung. Thứ nhất là chuẩn bị môi trường, thư viện và tài nguyên để chạy demo. Thứ hai là khảo sát tiling và so sánh với phương pháp xử lý toàn ảnh. Thứ ba là chạy mô hình trên video, lưu kết quả và đo tốc độ xử lý. Các file kết quả và cấu hình được lưu để có thể đối chiếu.”

**Nhớ:** Môi trường → tiling → video. Chỉ nhận phần việc mình thực sự đã thực hiện.

## Slide 3 — Thiết lập thí nghiệm

“Em thực hiện thí nghiệm trên 441 ảnh validation v2, với mô hình YOLOv8s có bảy lớp và checkpoint tạm thời ở epoch 6. Hai cách chạy dùng cùng checkpoint và các tham số đánh giá chính, gồm kích thước đầu vào 1280, confidence 0,001 và NMS IoU 0,7. GPU sử dụng là RTX 4050 Laptop. Checkpoint này khác checkpoint lịch sử trong bảng kết quả chính của nhóm.”

**Nhớ:** 441 ảnh; YOLOv8s epoch 6; đầu vào 1280; confidence 0,001; IoU 0,7. Đây là cấu hình đánh giá validation, không phải ngưỡng của video.

## Slide 4 — Tiling hoạt động như thế nào?

“Với phương pháp tiling, em chia ảnh thành các mảnh 640 nhân 640 pixel, chồng lấn 20%. Mô hình dự đoán trên từng mảnh. Sau đó chương trình chuyển tọa độ các hộp về ảnh gốc và dùng NMS theo từng lớp để giảm các hộp trùng. Cuối cùng, em đánh giá dự đoán bằng COCOeval và so sánh thời gian với cách xử lý toàn ảnh. Việc chia ảnh có thể giúp biển nhỏ chiếm nhiều chi tiết hơn ở đầu vào, nhưng phải chạy mô hình nhiều lần nên tốn thời gian hơn.”

**Nhớ:** Chia ảnh → dự đoán → chuyển tọa độ và NMS → đánh giá. Chồng lấn giúp giảm nguy cơ cắt biển ở mép mảnh.

## Slide 5 — Kết quả tiling

“Trên tập validation với checkpoint epoch 6, AP biển nhỏ tăng từ 32,10% khi chạy toàn ảnh lên 33,77% khi dùng tiling, tức tăng 1,67 điểm phần trăm. Tuy nhiên, AP tổng thể từ 37,71% giảm xuống 34,70%. Thời gian trung bình tăng từ 42,21 lên 136,78 mili giây mỗi ảnh, tức chậm khoảng 3,24 lần. Như vậy cấu hình này có lợi cho chỉ số biển nhỏ nhưng đánh đổi bằng AP tổng thể và tốc độ. Do GPU đang huấn luyện đồng thời, số đo thời gian chỉ mang tính tham khảo.”

**Nhớ:** AP nhỏ 32,10 → 33,77%; AP tổng thể 37,71 → 34,70%; thời gian 42,21 → 136,78 ms/ảnh.

## Slide 6 — Demo video

“Em dùng mô hình để xử lý 600 khung hình đầu của một video giao thông Hà Nội, tương đương khoảng 20 giây phát lại. Mỗi khung hình được dự đoán, sau đó chương trình vẽ hộp, tên lớp và độ tin cậy rồi ghi thành video. Tốc độ xử lý đo được là 14,51 khung hình mỗi giây; phép đo gồm dự đoán, vẽ và ghi, không gồm đọc video, và GPU đang huấn luyện cùng lúc. Tốc độ phát lại của video là 29,97 FPS, khác với tốc độ xử lý. Video không có nhãn để đánh giá định lượng. Nguồn video là Poiana11 trên Wikimedia Commons, giấy phép CC0.”

**Thao tác:** Mở PowerShell tại thư mục dự án và gõ `ii experiments\theanh_epoch6\video\demo.mp4`. Ảnh dự phòng: `experiments\theanh_epoch6\video\frame_120.jpg`.

## Slide 7 — Kết luận và giới hạn

“Qua thử nghiệm, cấu hình tiling giúp tăng AP biển nhỏ nhưng làm giảm AP tổng thể và tăng thời gian xử lý. Đây mới là kết quả của một cấu hình và một checkpoint tạm thời, chưa thể kết luận cho mọi cấu hình tiling. Tập validation đã dùng để chọn checkpoint nên đây không phải đánh giá test độc lập; video cũng chưa có nhãn để tính độ chính xác. Hướng tiếp theo là thử thêm cấu hình, dùng checkpoint đã chốt và đo lại tốc độ khi GPU không chạy tác vụ khác. Em xin hết phần trình bày và cảm ơn thầy cô.”

## Câu hỏi có thể gặp

**Tiling là gì?** Chia ảnh thành các mảnh có chồng lấn, dự đoán từng mảnh rồi ghép hộp về ảnh gốc.

**Vì sao chồng lấn?** Để giảm khả năng một biển nằm ở ranh giới bị cắt và không xuất hiện đầy đủ trong mảnh nào.

**NMS dùng làm gì?** NMS giảm các hộp dự đoán trùng nhau. Trong mã này, các hộp được xét trùng theo từng lớp dựa trên độ chồng lấn IoU và điểm tin cậy.

**AP nhỏ tăng thì mô hình có chắc chắn tốt hơn không?** Không thể kết luận chung: trong thử nghiệm này AP nhỏ tăng, nhưng AP tổng thể giảm và thời gian tăng. Cần xét mục tiêu sử dụng và thử thêm cấu hình.

**Tại sao AP tổng thể giảm?** Việc cắt ảnh có thể làm mất ngữ cảnh hoặc ảnh hưởng vật thể lớn. Đây chỉ là giả thuyết; chưa có thí nghiệm bổ sung chứng minh nguyên nhân cụ thể.

**14,51 FPS và 29,97 FPS khác nhau thế nào?** 14,51 là tốc độ xử lý đo được; 29,97 là tốc độ phát lại của file video. Điều kiện đo xử lý có GPU đang huấn luyện, gồm vẽ và ghi, không gồm đọc.

**Có thể nói video đạt bao nhiêu phần trăm chính xác không?** Không. Video chưa có nhãn đối chiếu nên chưa tính được chỉ số chính xác định lượng.

**Vì sao không dùng kết quả epoch 55 cho slide này?** Bảng so sánh chính của nhóm dùng checkpoint lịch sử khác; thí nghiệm tiling và video trong slide dùng bản sao checkpoint tạm epoch 6. Hai bộ số liệu không được gán cho cùng một checkpoint.

**Kết quả có phải test độc lập không?** Không. Đây là validation đã dùng chọn checkpoint; tài liệu nhóm còn ghi một số ảnh test từng được xem.

**File minh chứng nằm ở đâu?** Mã: `demo_the_anh.py`; báo cáo: `docs/ket_qua_tiling_video_the_anh.md`; số liệu: `experiments/theanh_epoch6/baseline/` và `tiling/`; video: `experiments/theanh_epoch6/video/demo.mp4`.
