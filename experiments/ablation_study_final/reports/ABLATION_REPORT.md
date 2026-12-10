# ĐẠI HỌC CÔNG NGHỆ – ĐẠI HỌC QUỐC GIA HÀ NỘI

# BÁO CÁO ABLATION STUDY

**Đề tài:** Phát hiện biển báo giao thông Việt Nam  
**Môn học:** Học Sâu (Deep Learning)  
**Giảng viên:** Nguyễn Việt Hà  
**Thành viên:** 24022411 – Phạm Văn Minh; 24022249 – Hoàng Tuấn Anh

---

## Tóm tắt

Nghiên cứu đối chiếu hai cấu hình YOLOv8s với kích thước đầu vào 640 và 1280 trên cùng tập test V2 reviewed. COCOeval cho mAP@0,50:0,95 lần lượt 29,97% và 45,50%; AP nhỏ lần lượt 22,97% và 40,81%. Tại confidence 0,25 và IoU ghép 0,50, cấu hình 1280 phát hiện đúng thêm ròng 169 trong 980 biển nhỏ. Kết quả mô tả một cặp lượt huấn luyện, chưa chứng minh quan hệ nhân quả độc lập với phần cứng, quá trình tiếp tục huấn luyện và các khác biệt khác.

Từ khóa: biển báo giao thông Việt Nam; YOLOv8s; ablation; vật thể nhỏ; COCOeval.

## 1. Mục tiêu Ablation Study

Mục tiêu là đo sự khác biệt về độ chính xác phát hiện và chi phí suy luận khi sử dụng đầu vào 640 hoặc 1280 pixel, chú trọng các biển báo có diện tích nhỏ trong ảnh gốc. Hai checkpoint được đánh giá lại theo cùng tập test, cùng nhãn, cùng công cụ và cùng máy benchmark. Nguồn số liệu chính: metrics/ablation_summary.json, metrics/per_class_ap.csv và benchmarks/benchmark_summary.csv.

## 2. Giả thuyết nghiên cứu

Giả thuyết H1: ảnh đầu vào lớn hơn có thể giữ lại nhiều chi tiết hơn của biển ở xa, từ đó cải thiện phát hiện biển nhỏ. H2: cấu hình lớn hơn cần nhiều phép tính và thời gian hơn. Đây là giả thuyết có điều kiện, không khẳng định mọi lớp đều được cải thiện hoặc độ phân giải là nguyên nhân duy nhất của khác biệt quan sát.

Khi resize một ảnh về đầu vào nhỏ, biển rất nhỏ có thể chỉ còn ít pixel; sau các tầng giảm kích thước đặc trưng, thông tin hình dạng và vị trí có thể bị suy giảm. Tăng kích thước ảnh có thể giúp duy trì chi tiết qua feature map, nhưng cũng làm tăng số phần tử cần xử lý. Chi phí thực tế phụ thuộc cách resize, padding, kiến trúc và phần cứng [1, 2].

## 3. Thiết lập thực nghiệm

**Bảng 1. Cấu hình được ghi trong checkpoint.**

| Thành phần | YOLO 640 | YOLO 1280 |
| --- | --- | --- |
| Đầu vào | 640 | 1280 |
| Số lớp / tham số | 7 / 11.138.309 | 7 / 11.138.309 |
| Batch / seed | 4 / 42 | 4 / 42 |
| Optimizer / lr0 | AdamW / 0,000909 | AdamW / 0,000909 |
| Momentum / weight decay | 0,9 / 0,0005 | 0,9 / 0,0005 |
| AMP / patience / NBS | Bật / 20 / 64 | Bật / 20 / 64 |
| Fliplr / mosaic / scale | 0 / 1 / 0,5 | 0 / 1 / 0,5 |
| Workers ghi trong checkpoint | 4 | 2 |
| Checkpoint tốt nhất | Khớp chỉ số epoch 90 | Checkpoint epoch 83 |

Hai checkpoint khai báo cùng V2, batch, seed và các tham số nêu trên; khác kích thước, workers và môi trường huấn luyện. Checkpoint 640 đã loại metadata epoch; đối chiếu chỉ số lưu trong file với CSV cho thấy khớp epoch 90, nhưng không loại trừ hoàn toàn ảnh hưởng do từng có hai tiến trình dùng chung thư mục. Checkpoint 1280 ghi epoch 83. SHA-256 và đường dẫn được lưu trong metadata/checkpoint_provenance.json.

Prediction test được xuất với confidence tối thiểu 0,001, NMS IoU 0,70, max_det 100 và batch 1, trên cùng GPU RTX 3060. AP tính bằng COCOeval với 10 ngưỡng IoU 0,50–0,95 và 101 mức recall; không dùng confidence 0,25 để tính AP. Phân tích lỗi dùng confidence ≥ 0,25 và IoU ghép ≥ 0,50; IoU ghép khác với ngưỡng NMS [3].

## 4. Dataset và phân bố đối tượng

**Bảng 2. Split V2 reviewed đã kiểm tra.**

| Tập | Số ảnh | Số box |
| --- | --- | --- |
| Train | 3.573 | 8.521 |
| Validation | 441 | 1.017 |
| Test | 455 | 1.211 |

Bộ dữ liệu có bảy nhóm lớp. Kiểm tra hiện có không phát hiện street_id giao nhau giữa các tập; test có 980 box nhỏ theo diện tích bbox. Validation được dùng cho lựa chọn checkpoint. Test từng được xem và đánh giá trong dự án, vì vậy không còn là tập hoàn toàn chưa quan sát. Nguồn: annotations/*.json và metrics/validation_checks.json.

![Hình 1. Phân bố ground truth và biển nhỏ theo nhóm lớp trên test.](../figures/class_distribution.png)

Hình 1. Phân bố ground truth và biển nhỏ theo nhóm lớp trên test.

## 5. Phương pháp xác định biển nhỏ

Diện tích A được tính từ bbox gốc theo A = w × h, với w và h tính bằng pixel trước resize. Phân tích ghép dùng nhỏ: A < 1.024; vừa: 1.024 ≤ A < 9.216; lớn: A ≥ 9.216 pixel². Pycocotools COCOeval dùng khoảng diện tích với điều kiện bao gồm biên ở cả hai đầu; vì vậy cần lưu ý trường hợp đúng biên khi đối chiếu AP theo kích thước. AP_small là diện tích dưới đường precision–recall trung bình theo giao thức COCO, không phải recall nhỏ tại một confidence cố định [3].

## 6. Kết quả định lượng tổng thể

**Bảng 3. Kết quả test; chênh lệch AP là điểm phần trăm.**

| Chỉ số | 640 | 1280 | Chênh lệch |
| --- | --- | --- | --- |
| mAP@0,50 | 48,76% | 67,97% | 19,21 đpt |
| mAP@0,75 | 32,45% | 51,75% | 19,30 đpt |
| mAP@0,50:0,95 | 29,97% | 45,50% | 15,53 đpt |
| AP nhỏ | 22,97% | 40,81% | 17,84 đpt |
| AP vừa | 54,15% | 61,96% | 7,81 đpt |
| AP lớn | 76,38% | 77,85% | 1,47 đpt |

AP nhỏ tăng 17,84 điểm phần trăm trong cặp kết quả này. Các giá trị là đánh giá trên test đã từng được xem; không dùng chúng để chọn lại checkpoint hay threshold. Khác biệt giữa COCOeval và metric Ultralytics trong log có thể xuất phát từ pipeline và quy trình tính khác nhau; chúng không được xem là cùng một phép đo.

![Hình 2. So sánh mAP@0,50 trên cùng tập test.](../figures/accuracy_metrics_comparison.png)

Hình 2. So sánh mAP@0,50 trên cùng tập test.

## 7. Phân tích AP từng lớp

**Bảng 4. AP50:95 theo lớp trên test.**

| Nhóm biển | GT | GT nhỏ | 640 | 1280 | Δ đpt |
| --- | --- | --- | --- | --- | --- |
| Cấm ngược chiều | 204 | 193 | 26,09% | 42,32% | 16,23 |
| Cấm dừng và đỗ | 240 | 194 | 44,98% | 57,43% | 12,46 |
| Cấm rẽ | 46 | 35 | 18,24% | 36,10% | 17,86 |
| Giới hạn tốc độ | 82 | 58 | 27,90% | 47,90% | 20,00 |
| Cấm còn lại | 270 | 218 | 27,09% | 46,14% | 19,05 |
| Nguy hiểm | 250 | 184 | 35,24% | 42,60% | 7,36 |
| Hiệu lệnh | 119 | 98 | 30,27% | 46,02% | 15,75 |

Theo AP50:95, mức tăng lớn nhất thuộc Giới hạn tốc độ (+20,00 điểm phần trăm); mức tăng nhỏ nhất thuộc Nguy hiểm (+7,36 điểm phần trăm). Cả bảy nhóm đều tăng theo chỉ số này. Tuy nhiên, AP_large của nhóm Nguy hiểm giảm khoảng 4,26 điểm phần trăm; mẫu lớp Cấm rẽ chỉ có 46 GT, trong đó 35 biển nhỏ, nên mức ước lượng theo lớp dễ dao động. Không suy từ một chỉ số để khẳng định mọi điều kiện đều cải thiện.

![Hình 3. AP nhỏ theo lớp; AP không xác định được giữ trống trong bảng nguồn.](../figures/per_class_ap_small_comparison.png)

Hình 3. AP nhỏ theo lớp; AP không xác định được giữ trống trong bảng nguồn.

## 8. Phân tích TP, FP, FN

**Bảng 5. Phân tích ngưỡng cố định.**

| Chỉ số | 640 | 1280 |
| --- | --- | --- |
| TP | 597 | 777 |
| FP | 143 | 106 |
| FN | 614 | 434 |
| Precision | 80,68% | 88,00% |
| Recall | 49,30% | 64,16% |
| F1 | 61,20% | 74,21% |

Dự đoán được xét theo confidence giảm dần, ghép một–một với GT cùng lớp chưa ghép có IoU lớn nhất; hòa IoU ưu tiên ID GT nhỏ hơn. TP + FN = 1.211 cho mỗi mô hình. Precision = TP/(TP + FP), Recall = TP/(TP + FN), F1 = 2TP/(2TP + FP + FN). Dự đoán trùng sau khi GT đã ghép được tính là FP.

**Bảng 6. Các nhóm false positive theo quy tắc phân tích hiện có.**

| Nhóm FP | 640 | 1280 |
| --- | --- | --- |
| Nhầm lớp | 60 | 34 |
| Sai vị trí | 19 | 4 |
| Trùng lặp | 11 | 3 |
| Nền | 36 | 56 |
| Khác chưa ghép | 17 | 9 |

Các nhóm FP loại trừ nhau theo thứ tự ưu tiên của scripts/error_analysis.py và matcher gốc; một FP nhầm lớp hoặc sai vị trí vẫn có thể liên quan đến một FN. Số FP nền tăng từ 36 lên 56 ở cấu hình 1280; đây là kết quả bất lợi cần được kiểm tra thêm trên ảnh, không tự suy diễn nguyên nhân.

## 9. Đối chiếu từng biển nhỏ theo cặp

**Bảng 7. Kết quả của 980 GT nhỏ.**

| Nhóm | Diễn giải | Số GT |
| --- | --- | --- |
| A | Cả hai phát hiện đúng | 385 |
| B | Chỉ 640 phát hiện đúng | 43 |
| C | Chỉ 1280 phát hiện đúng | 212 |
| D | Cả hai chưa phát hiện đúng | 340 |

Số phát hiện đúng thêm ròng của 1280 là C − B = 212 − 43 = 169 box. Recall nhỏ tăng từ 428/980 = 43,67% lên 597/980 = 60,92%, tức 17,24 điểm phần trăm; số bỏ sót giảm từ 552 xuống 383. Kiểm định McNemar chính xác theo đối tượng cho p ≈ 5,06 × 10⁻²⁸, nhưng giả định độc lập có thể vi phạm vì nhiều biển cùng ảnh hoặc street_id. Bootstrap theo ảnh với 2.000 mẫu, seed 42 cho khoảng 95% xấp xỉ [14,19; 20,30] điểm phần trăm; cách này chưa xử lý phụ thuộc giữa các ảnh cùng street_id.

![Hình 4. Bốn nhóm kết quả ghép theo cùng GT nhỏ.](../figures/small_objects_pairwise_comparison.png)

Hình 4. Bốn nhóm kết quả ghép theo cùng GT nhỏ.

## 10. Phân tích định tính

Các ảnh được chọn tự động cân bằng theo bốn nhóm: cả hai đúng, chỉ 640 đúng, chỉ 1280 đúng và cả hai bỏ sót. Các khung được vẽ theo cùng ảnh gốc; khung vàng chỉ vùng được chọn, tiêu đề nêu trạng thái ghép. Ví dụ dưới đây minh họa một trường hợp chỉ 1280 phát hiện đúng, không đại diện cho toàn bộ test. Chưa có nhãn gốc xác nhận các điều kiện che khuất, ánh sáng yếu hay khoảng cách; không gán nguyên nhân từ ảnh một cách tự động.

![Hình 5. Ví dụ crop: YOLO 1280 ghép đúng GT được chọn, YOLO 640 chưa ghép đúng; đây là một minh họa đơn lẻ.](../visual_examples/only_1280/3266_027_crop.jpg)

Hình 5. Ví dụ crop: YOLO 1280 ghép đúng GT được chọn, YOLO 640 chưa ghép đúng; đây là một minh họa đơn lẻ.

## 11. Benchmark tốc độ

Benchmark dùng Intel Core i5-14400F, NVIDIA RTX 3060 12 GB, Windows, Python 3.13.13, PyTorch 2.11.0+cu128 và Ultralytics 8.4.220. Hai model chạy tuần tự, FP32, batch 1, cùng 455 ảnh test, ba lượt; có 30 lượt warm-up cho mỗi model trong từng lượt. Đo end-to-end bao gồm đọc ảnh từ đĩa và model.predict, đồng bộ CUDA; không gồm tải model, vẽ hoặc lưu kết quả. Inference latency là thành phần do Ultralytics profile. Nguồn: benchmarks/benchmark_environment.json và benchmark_summary.csv.

**Bảng 8. Độ trễ và bộ nhớ trên cùng RTX 3060.**

| Chỉ số | 640 | 1280 |
| --- | --- | --- |
| Inference mean / median / P95 (ms) | 7,64 / 7,61 / 10,38 | 11,74 / 10,76 / 17,81 |
| End-to-end mean (ms) | 27,47 | 33,93 |
| Inference FPS | 130,91 | 85,18 |
| End-to-end FPS | 36,40 | 29,47 |
| Peak PyTorch allocated (MiB) | 62,87 | 101,74 |
| GFLOPs ước tính ảnh vuông | 28,65 | 114,62 |

Peak allocated là bộ nhớ cấp phát do PyTorch ghi nhận, không phải tổng VRAM tiến trình/GPU. GFLOPs được ước tính bởi Ultralytics get_flops cho đầu vào vuông; ảnh benchmark có thể được xử lý theo hình chữ nhật nên chi phí thực tế có thể khác. Kích thước checkpoint không so sánh trực tiếp vì bản 1280 còn optimizer.

![Hình 6. Đánh đổi AP nhỏ và end-to-end FPS trên cùng máy.](../figures/small_ap_speed_tradeoff.png)

Hình 6. Đánh đổi AP nhỏ và end-to-end FPS trên cùng máy.

## 12. Đánh đổi giữa độ chính xác và tốc độ

So với 640, cấu hình 1280 tăng AP nhỏ 17,84 điểm phần trăm, tăng inference latency trung bình khoảng 53,69% và giảm end-to-end FPS khoảng 19,04%. Số biển nhỏ phát hiện đúng tăng ròng 169, nhưng 43 trường hợp chỉ 640 phát hiện đúng và 340 trường hợp cả hai đều chưa đạt. Lựa chọn phụ thuộc yêu cầu độ trễ và độ chính xác; kết quả không chứng minh 1280 vượt trội trong mọi bối cảnh.

## 13. Giới hạn thực nghiệm

Hai cấu hình đã được huấn luyện trên phần cứng khác nhau; YOLO 1280 được tiếp tục từ Windows sang Google Colab T4 và runtime từng gián đoạn. Nhóm cung cấp thông tin có bản vá tương thích AdamW khi resume; mã vá và tác động cụ thể chưa được xác minh độc lập từ artifact hiện có. Cần lưu bản vá và log Colab để kiểm chứng trước khi đưa ra kết luận mạnh hơn.

Hai tiến trình từng dùng chung thư mục YOLO 640, tạo nguy cơ trộn log hoặc ghi đè artifact. Kiểm tra 100 dòng epoch, 20 checkpoint định kỳ và chỉ số best khớp epoch 90 giúp tăng mức tin cậy nhưng không chứng minh tuyệt đối không xảy ra ghi chồng. Chỉ sử dụng các artifact đã được kiểm tra tính nhất quán, đồng thời công bố bất định về nguồn gốc này.

Workers, hệ điều hành, GPU và quá trình resume không hoàn toàn giống nhau; do đó không thể quy toàn bộ chênh lệch cho kích thước ảnh. Mỗi cấu hình chỉ có một seed, chưa có phân bố giữa nhiều lượt huấn luyện. Tập test từng được xem; benchmark chỉ trên một GPU. Dự đoán đã qua NMS và giới hạn max_det=100, không đủ để tái dựng mọi thí nghiệm NMS khác. Định nghĩa diện tích box là cách đo tuyệt đối trên ảnh gốc và không mô tả đầy đủ mức độ khó, che khuất hay chất lượng ảnh.

## 14. Kết luận

Trên tập test đã khảo sát, YOLOv8s 1280 đạt mAP@0,50:0,95 và AP nhỏ cao hơn YOLOv8s 640; phép ghép theo cặp cho thấy tăng ròng 169 GT nhỏ phát hiện đúng. Kết quả đi kèm độ trễ và bộ nhớ cấp phát cao hơn trên RTX 3060. Đây là bằng chứng quan sát cho hai lượt cụ thể; để đánh giá tác động của độ phân giải chặt chẽ hơn cần các lượt huấn luyện độc lập, nhiều seed, cùng môi trường và tập đánh giá chưa được dùng để lựa chọn cấu hình.

## Tài liệu tham khảo

[1] J. Redmon, S. Divvala, R. Girshick và A. Farhadi. You Only Look Once: Unified, Real-Time Object Detection. CVPR, 2016. https://arxiv.org/abs/1506.02640. Bài YOLO gốc, không phải bài riêng của YOLOv8.

[2] Ultralytics. Explore Ultralytics YOLOv8. https://docs.ultralytics.com/models/yolov8/. Truy cập ngày 11/12/2026.

[3] T.-Y. Lin và cộng sự. Microsoft COCO: Common Objects in Context. ECCV, 2014. https://arxiv.org/abs/1405.0312. Công cụ: https://github.com/cocodataset/cocoapi.

[4] F. C. Akyon, S. O. Altınuç và A. Temizel. Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection. ICIP, 2022. https://arxiv.org/abs/2202.06934. Tài liệu tham khảo về phát hiện vật thể nhỏ; nghiên cứu này không áp dụng SAHI trong bảng ablation.

