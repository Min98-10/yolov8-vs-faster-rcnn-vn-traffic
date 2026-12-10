# Huấn luyện trên Google Colab Free

Gói này chỉ phục vụ huấn luyện và đánh giá validation. Code, giao diện và phân tích khác tiếp tục làm trên Windows. Colab Free có giới hạn thay đổi theo thời điểm, không bảo đảm được cấp GPU T4 hoặc thời gian chạy liên tục; xem [Colab FAQ](https://research.google.com/colaboratory/faq.html). Ghi lại loại GPU và môi trường thực tế khi báo cáo.

## 1. Chuẩn bị trên Windows và Google Drive

1. Tải `colab_training.zip` lên `MyDrive/vn_traffic/`. ZIP không bao gồm dataset, pretrained weights hoặc checkpoint.
2. Dataset ZIP hiện có tại `/content/vn_signs_split_v2_reviewed.zip`; notebook được cấu hình dùng trực tiếp file này, không cần tải dataset lên Drive. Cần `annotations/{train,val,test}.json`, `images/{train,val,test}`, `labels/{train,val,test}` và `data.yaml`. Chỉ thay đường dẫn, không chỉnh dataset gốc.
3. Dùng thư mục upload đã chuẩn bị `colab_upload_yolo1280/vn_traffic`: tải `colab_training.zip` và thư mục `experiments` lên `MyDrive/vn_traffic/` theo đúng cấu trúc. File `weights/last_resume.pt` là bản sao last epoch 22, `weights/best_resume.pt` là bản sao best epoch 20; `results.csv` đặt tại gốc run. Không đổi checkpoint nguồn trên Windows.
4. YOLO 640 đã hoàn tất: `last.pt` của lượt đó đã bị loại optimizer nên **không** thể resume nguyên trạng. Faster R-CNN `experiments/F1_fasterrcnn_v2/last.pt` tại thời điểm kiểm tra đã tới epoch 20/20; script sẽ dừng nếu checkpoint đã đủ epoch. Không coi việc kéo dài thêm epoch là cùng một thí nghiệm. Chỉ tải checkpoint từ nguồn bạn tin cậy: `torch.load` có thể thực thi mã khi giải tuần tự.
5. Kiểm tra dung lượng Drive và dung lượng `/content` đủ cho dataset giải nén, checkpoint và file tạm. Các checkpoint Faster R-CNN lớn; khi ghi nguyên tử cần thêm dung lượng tạm.

## 2. Mở và chạy notebook

1. Mở [Google Colab](https://colab.research.google.com/), tải lên hoặc mở `train_yolov8.ipynb` **hoặc** `train_faster_rcnn.ipynb` trong ZIP. Chọn Runtime → Change runtime type → GPU.
2. Chạy từng cell. Mount Drive và cấp quyền qua giao diện Google; không ghi token vào notebook. Sửa `PACKAGE_ZIP`, `DATASET_SOURCE` và `DRIVE_OUTPUT` cho đúng Drive của bạn.
3. `SOURCE_MODE='zip'` dùng source trong gói. `SOURCE_MODE='github'` còn clone repository để tham khảo và ghi commit, nhưng pipeline vẫn chạy source được đóng gói để tránh phiên bản thay đổi. Nếu GitHub cần xác thực, dùng cơ chế an toàn của Git/Colab; không đặt token trong file.
4. Cell setup giữ cặp torch/torchvision CUDA có sẵn trong runtime và cài Ultralytics 8.4.220, pycocotools, PyYAML. Cell kế kiểm tra phiên bản, GPU và dung lượng. Cần xác nhận chúng tương thích với checkpoint của bạn; việc đọc checkpoint qua phiên bản torch/Ultralytics khác nhau chưa được kiểm thử trên Colab.
5. Dataset được copy/giải nén vào `/content/traffic_data`, kiểm tra số ảnh/annotation của ba split, kiểm tra SHA-256 của `val.json` v2, rồi sửa `data.yaml` **chỉ trong bản tạm** cho Linux. Dataset, nhãn và checkpoint gốc trên Drive không bị sửa. Nếu chạy lại cell dataset trong cùng runtime, dùng đường dẫn đích khác hoặc xóa riêng bản tạm sau khi tự kiểm tra.
6. Điền `RUN_NAME`, thông số và `RESUME`. Để `RESUME=''` cho lượt mới. Với YOLO 1280 đang dở, đặt `IMG_SIZE=1280`, `BATCH=4`, và `RESUME` trỏ file `last.pt` vừa tải lên Drive. Chạy cell train **một lần**. Đừng chạy hai model hoặc hai lượt cùng ghi một thư mục.

## 3. Checkpoint và ngắt kết nối

- YOLO lưu `weights/last_resume.pt`, `weights/best_resume.pt`, `results.csv` và `args.yaml` lên Drive đồng bộ sau mỗi epoch qua callback. File được chép qua `.tmp` rồi thay thế. Trạng thái scheduler được lưu riêng theo epoch trong `scheduler/` để kiểm tra; Ultralytics 8.4.220 tái dựng scheduler theo epoch khi resume, không tự nạp file scheduler riêng này. `last_resume.pt` được sao chép trước khi Ultralytics có thể strip optimizer sau khi kết thúc; `last.pt` và `best.pt` cuối là trọng số inference. Resume dùng `last_resume.pt`, đặt cùng `IMG_SIZE`, `BATCH` và `RUN_NAME`, khôi phục dataset YAML sang đường dẫn Linux. Theo [hướng dẫn Ultralytics](https://docs.ultralytics.com/modes/train/), resume khôi phục trạng thái huấn luyện; kiểm tra phiên bản tương thích.
- Faster R-CNN ghi `last.pt` và, khi AP50:95 cải thiện, `best.pt` trực tiếp lên Drive sau validation mỗi epoch. Bao gồm model, optimizer, scheduler, epoch, best AP, RNG, và AMP scaler khi AMP được bật. `metrics_colab.jsonl` chứa loss, AP50, AP50:95, AP_small và precision/recall tại confidence 0,25, IoU 0,50. Metric này khác AP. Với checkpoint Windows cũ, giữ bản `metrics.jsonl` cũ để lịch sử không bị thiếu; file log mới bắt đầu từ phiên Colab.
- Nếu runtime bị ngắt trong epoch, công việc sau checkpoint gần nhất có thể mất. Copy Drive chỉ được xem hoàn tất khi log `Drive checkpoint saved` hoặc `Epoch checkpoint saved` xuất hiện. Không bảo đảm đồng bộ nếu Google Drive lỗi hoặc quota đầy. Backup checkpoint cũ trước khi thử resume.
- `/content` là lưu trữ tạm, bị xóa khi runtime kết thúc. Không xóa các bản trên Drive. Mỗi phiên cần mount lại Drive và chuẩn bị dataset lại.
- Thư mục YOLO run có mức chặn an toàn 700 MB khi sao lưu checkpoint; log console giới hạn 10 MiB, không lưu checkpoint riêng từng epoch mà ghi đè `last_resume.pt`/`best_resume.pt` sau mỗi epoch. Đây là giới hạn nội bộ thư mục, không phải kiểm soát quota toàn Drive; nếu Drive không còn đủ chỗ thì sao chép vẫn có thể lỗi. Các checkpoint epoch 22 chỉ nên được nạp từ nguồn tin cậy. Theo dõi quota và giữ bản gốc ở Windows.

## 4. Tính công bằng và đánh giá

YOLO mặc định 640 hoặc 1280, batch 4, seed 42, pretrained YOLOv8s COCO, AdamW/lr 0,000909/nbs 64/patience 20, fliplr 0, AMP bật theo ablation hiện tại. `workers=2` là điều chỉnh nạp dữ liệu cho Colab, cần ghi nhận khác biệt và khả năng thay đổi thứ tự/sinh ngẫu nhiên. Callback dừng nếu batch bị thư viện tự giảm sau OOM; nếu batch 4 không phù hợp phải chọn cùng batch mới cho cả hai cấu hình và bắt đầu cặp thí nghiệm mới. Không so sánh chính thức với một run đã đổi batch.

Faster R-CNN giữ ResNet50-FPN, 8 class gồm background, SGD 0,005, scheduler như code gốc; mặc định `AMP=False` để giữ baseline FP32. AMP có thể bật cho lượt mới nhưng làm thay đổi điều kiện, không bật khi resume checkpoint FP32. Batch mặc định 2 như code gốc. Thiết lập của hai kiến trúc khác nhau; công bằng trong đánh giá là dùng cùng split, quy trình COCO và công bố cấu hình, không nhất thiết ép cùng batch.

Sau train YOLO, chạy cell COCOeval: confidence 0,001, NMS IoU 0,7, max detections 100; báo cáo AP50, AP50:95, AP_small/medium/large và AR. Faster R-CNN log AP_small mỗi epoch, score 0,001, max detections 100, NMS theo torchvision baseline. Không dùng confidence 0,25 để tính AP. Dùng validation để chọn cấu hình; không dùng test cho lựa chọn siêu tham số/checkpoint.

## 5. Chẩn đoán

- Thiếu GPU: chọn GPU trong Runtime; nếu Free không cấp GPU, chờ hoặc thử lại sau, không tự chuyển sang dịch vụ trả phí.
- Thiếu RAM/VRAM: giảm `WORKERS` trước, ghi nhận; nếu vẫn OOM, dừng và thiết kế lại cấu hình chung, không âm thầm giảm batch một model. Không tự hạ kích thước ảnh trong ablation.
- Đổi GPU/phiên bản/runtime: ghi lại trong báo cáo; resume trên Linux với cùng trạng thái không bảo đảm kết quả bit-identical. Các log trước và sau resume cần được giữ lại.
- Cell lỗi đường dẫn: kiểm tra `DATASET_SOURCE`, `PACKAGE_ZIP`, cấu trúc ZIP và Drive; nếu dataset khác validation hash thì dừng, không thay bằng v1.

## 6. Kiểm thử

Các notebook và wrapper cần chạy smoke test trên phiên Colab thực trước khi dùng để train chính. Kiểm tra sau một epoch rằng checkpoint Drive tải được, chứa optimizer/scaler, log khớp, rồi thử resume trong một run thử riêng. Môi trường Windows đã kiểm tra cấu trúc/nhập thư viện, không chứng minh Drive mount, T4 hay resume liên nền tảng hoạt động trên Colab.
