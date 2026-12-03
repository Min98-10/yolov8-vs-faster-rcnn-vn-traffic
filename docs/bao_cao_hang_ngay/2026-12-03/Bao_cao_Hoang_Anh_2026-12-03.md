# Báo cáo công việc — Hoàng Tuấn Anh — 03/12/2026

**Mã sinh viên:** 24022249  
**Phạm vi phụ trách:** dữ liệu, EDA, tổng hợp rà soát nhãn/phân tích lỗi và khảo sát mất cân bằng lớp.

## Công việc đã thực hiện

1. Đọc đề bài chính thức `docs/de_bai/Document.pdf`, bản Proposal và Milestone; đối chiếu với phân công 14 ngày và phần việc của Hoàng Tuấn Anh.
2. Rà cấu trúc dự án, định vị mã chuẩn bị dữ liệu/huấn luyện/đánh giá, dữ liệu cục bộ, EDA, split v2, báo cáo và kết quả mô hình đã lưu.
3. Tổng hợp split v2: train 3.573 ảnh/8.521 box/30 tuyến; validation 441 ảnh/1.017 box/4 tuyến; test 455 ảnh/1.211 box/4 tuyến. Tổng cộng 4.469 ảnh và 10.749 box trên 38 tuyến.
4. Tổng hợp mất cân bằng trên train v2: lớp ID 3 (cấm rẽ) có ít nhất 456 box; ID 6 (nguy hiểm) có nhiều nhất 2.279 box, chênh khoảng 5 lần. Đây là số box, không phải số ảnh chứa lớp.
5. Đối chiếu EDA v1 và v2, ghi rõ không dùng số liệu v1 (4.500 ảnh, 10.830 box sau loại trùng chính xác) thay cho số liệu v2 trong thí nghiệm.
6. Tổng hợp nhật ký 16 nhóm ảnh trùng: 22 ảnh train, 4 validation và 5 test đã bị loại theo change log. Ghi nhận nhóm 7, 8 có bất đồng lớp và nhóm 11 có box chồng lặp cần xem khi lập ví dụ lỗi.
7. Cập nhật báo cáo kiểm kê ngày 1 và tạo báo cáo tổng hợp ngày 2.

## Kết quả và tài liệu

- [Kiểm kê ngày 1](Hoang_Anh_Ngay_01.md)
- [Tổng hợp split/EDA ngày 2](Hoang_Anh_Ngay_02.md)
- Nguồn chính: `ket_qua_v2/split_v2_summary.json`, `ket_qua_v2/splits/`, `ket_qua_v2/split_v2_decisions.json`, `ket_qua_v2/split_v2_change_log.json`, `bao_cao_eda/` và `ket_qua_v2/bao_cao_so_sanh_validation.md`.

## Điểm cần theo dõi

- Đề bài và các tài liệu hiện có quy định mốc cuối tuần 1, 3 và 6, chưa nêu ngày lịch nộp chính thức; cần xác nhận với giảng viên/nhóm.
- Proposal hiện có tự ghi là bản tái dựng kế hoạch nghiên cứu. Milestone ghi tiến độ đến 03/12/2026, nhóm bắt đầu 01/12/2026 và đối chiếu với mục tiêu tuần 3; tài liệu nói rõ tuần kế hoạch không biểu thị thời lượng thực tế. Cần trình bày nhất quán cách tính tiến độ trong bản nộp cuối.
- Cả 16 quyết định trong `split_v2_decisions.json` vẫn mang trạng thái `proposed`; kiểm tra cấu trúc không xác nhận nhãn đúng ngữ nghĩa hoặc không bỏ sót biển.
- Không sử dụng test để chọn mô hình, lấy mẫu, chỉnh ngưỡng hay phát triển phương pháp mất cân bằng.
- Ngày 3 theo phân công là rà 20–30 ví dụ biển nhỏ/lỗi; chưa thực hiện trong báo cáo hôm nay.

## Mốc tiếp theo

Chọn 20–30 ví dụ có quy trình rõ ràng, ghi ảnh/split, ground truth, dự đoán, loại lỗi và nhận xét; ưu tiên biển nhỏ và các nhóm cần chú ý. Tập validation dùng để phân tích phát triển; giữ test kín.
