# Nguồn viết báo cáo cá nhân — Hoàng Tuấn Anh (24022249)

## Phần việc có minh chứng

- Ngày 1–2, đọc đề bài, đối chiếu cấu trúc dữ liệu, thống kê phân bố lớp và rà nhật ký 16 nhóm ảnh trùng. Xem [Ngày 1](2026-12-03/Hoang_Anh_Ngay_01.md), [Ngày 2](2026-12-03/Hoang_Anh_Ngay_02.md) và [tóm tắt 03/12](2026-12-03/Bao_cao_Hoang_Anh_2026-12-03.md).
- Ngày 3, rà thủ công 28 ảnh validation, bốn ảnh mỗi lớp, với hộp diện tích 150–1.023 px². Có nhận xét theo ảnh, tọa độ và quy tắc lấy mẫu. Xem [Ngày 3](2026-12-07/Hoang_Anh_Ngay_03.md) và [script lấy mẫu](2026-12-07/audit_nhan_ngay3.py).
- Ngày 4, dựng bảng số hộp theo lớp cho train/validation/test, viết nháp phần dữ liệu, tổng hợp bất đồng annotation và giới hạn rà nhãn. Xem [Ngày 4](2026-12-07/Hoang_Anh_Ngay_04.md).

Bộ gốc gồm 4.500 ảnh, 11.000 hộp, 38 tuyến và 7 lớp. v2 có 4.469 ảnh và 10.749 hộp. Train có 3.573 ảnh và 8.521 hộp, validation có 441 ảnh và 1.017 hộp, test có 455 ảnh và 1.211 hộp. Trên train, nguy hiểm có 2.279 hộp và cấm rẽ có 456 hộp. Con số 8.656 hộp nhỏ lấy từ bộ gốc. Nhóm ảnh trùng 7 và 8 có bất đồng giữa lớp giới hạn tốc độ và cấm còn lại. Nhóm 11 có hộp cảnh báo chồng lặp. Các kết luận từ mẫu rà soát áp dụng cho những ảnh đã xem.

## Kiểm chứng và tài liệu dùng chung

- Đã tái tạo dataset v1/v2 từ dữ liệu gốc. Danh sách ảnh của cả ba tập khớp manifest, kiểm tra ID, tuyến, kích thước ảnh và nhất quán COCO/YOLO của v2 báo 0 lỗi. Nguồn gồm [manifest](../../ket_qua_v2/splits/) và [kiểm tra v2](../../bao_cao_eda/kiem_tra_v2_tai_lap.json).
- Đã chạy kiểm tra Faster R-CNN bằng CPU với 1 ảnh train và 1 ảnh validation, 1 epoch, trọng số khởi tạo ngẫu nhiên. Bước huấn luyện, lưu checkpoint và COCOeval chạy xong. AP từ lượt thử này chỉ phục vụ kiểm tra kỹ thuật.
- Đã chạy demo checkpoint bảy lớp clean090 trên ảnh 1000.png, trả hai hộp với nhãn cấm dừng và đỗ, nguy hiểm. Ảnh này thuộc train của pipeline ban đầu. Nguồn là [mã demo](../../main.py) và [ảnh đầu ra](../final/demo_1000.jpg).
- Kết quả của cả nhóm trên 441 ảnh validation v2 nằm trong [ket_qua_v2](../../ket_qua_v2/) và dựng lại được bằng [bang_ket_qua.py](../../bang_ket_qua.py). AP50 / AP50:95 / AP nhỏ lần lượt là 52,02 / 31,52 / 25,14% cho YOLO 640, 69,72 / 45,94 / 42,67% cho YOLO 1280, và 63,01 / 39,10 / 33,64% cho Faster R-CNN. Các số này dùng để mô tả kết quả nhóm. Validation đã dùng chọn checkpoint và một số ảnh test đã được xem khi phát triển.
- Đề bài và yêu cầu định dạng nằm trong [Document.pdf](../de_bai/Document.pdf). [Milestone](../proposal_milestone/Milestone.pdf) có thông tin nhóm, phân công dự kiến và giao thức đánh giá. [Bản nguồn báo cáo](../final/Nhom14_DeTai01.pdf) và [slide](../final/Nhom14_DeTai01_slide.pdf) tổng hợp phần thực nghiệm chung.
- Các commit mới của nhóm có [AP theo lớp](../../experiments/per_class_analysis_v2/ap50_95_per_class.csv), [đối chiếu AP với log gốc](../../experiments/per_class_analysis_v2/validation_checks.json), [ví dụ lỗi](../../experiments/error_analysis_v2/figures/) và [phân tích ở ngưỡng cố định](../../experiments/yolo640_fixed_threshold_v2/analysis_notes.md). SHA-256 của nhãn validation tái tạo khớp với mã trong summary phân tích. Nguồn ghi rằng ở confidence ≥0,25 và IoU ≥0,50, YOLO 1280 phát hiện 195 hộp nhỏ YOLO 640 bỏ sót, YOLO 640 phát hiện riêng 24 và cả hai bỏ sót 262. AP theo lớp dùng toàn bộ dự đoán lưu. Mục này là nguồn của nhóm, có thể dùng để thảo luận kết quả bên cạnh phần rà nhãn cá nhân.

## Thông tin cần bổ sung trước khi hoàn tất báo cáo

- Bảng và hình phân tích v2 đã có trong các thư mục ở trên. Chạy lại suy luận hoặc COCOeval từ đầu vẫn cần checkpoint hoặc COCO prediction v2 tương ứng. [danh_gia_coco.py](../../danh_gia_coco.py) xuất AP từng lớp khi nhận đúng cặp nhãn và dự đoán.
- Đã bổ sung tùy chọn `--balance-train` cho Faster R-CNN. Trọng số mỗi ảnh train là nghịch đảo số ảnh train chứa lớp hiếm nhất trong ảnh; `WeightedRandomSampler` lấy lại đúng số ảnh mỗi epoch, có hoàn lại và seed 42. Validation giữ nguyên. Cấu hình và thống kê lớp ảnh được ghi vào `sampling.json` trong thư mục kết quả. Đây là triển khai phương pháp và kiểm tra kỹ thuật; chưa có kết quả AP sau huấn luyện đầy đủ. Để so sánh, cần train baseline và bản cân bằng cùng số epoch, batch, seed và split v2, rồi đánh giá AP từng lớp trên cùng validation. Không dùng số AP của lượt smoke test làm kết quả khoa học. Phần tiling và video thuộc Thế Anh, đã có kết quả trong `ket_qua_v2/the_anh_epoch6/`.
- Mã nhóm và phần trăm đóng góp cần nhóm xác nhận. Khi viết báo cáo cá nhân, trình bày phần việc có nhật ký ở ngôi thứ nhất. Dùng phần kết quả chung làm bối cảnh và ghi rõ phần việc được ChatGPT/Codex hỗ trợ.
