# Phát hiện biển báo giao thông Việt Nam bằng YOLOv8

Dự án dùng YOLOv8s để phát hiện 7 nhóm biển báo trên bộ dữ liệu [ZA Traffic 2020](https://www.kaggle.com/datasets/phhasian0710/za-traffic-2020). Metadata ghi năm 2020, đơn vị đóng góp là Zalo.ai.

## 1. Yêu cầu

- Python 3.10 trở lên; Git nếu tải mã nguồn bằng lệnh clone.
- Internet để cài thư viện, tải dữ liệu và trọng số ban đầu.
- Trên 10 GB dung lượng trống cho dữ liệu gốc, bản YOLO, cộng thêm dung lượng cho thư viện và kết quả.
- Mặc định dùng GPU NVIDIA với PyTorch hỗ trợ CUDA; có thể đổi sang CPU nhưng chậm hơn.

Các lệnh dưới đây dùng PowerShell trên Windows. Chạy tại thư mục gốc dự án sau bước tải mã nguồn.

### Chạy toàn bộ quy trình

Sau khi tạo và kích hoạt môi trường Python, chạy `python run_all.py` tại thư mục dự án. File này cài thư viện, chuẩn bị dữ liệu và huấn luyện; tự chọn GPU CUDA nếu có, nếu không sẽ dùng CPU (có thể rất chậm). Việc dự đoán trên ảnh riêng thực hiện sau khi huấn luyện theo mục 6. Chạy lại sẽ chuyển đổi dữ liệu và bắt đầu một lần huấn luyện mới.

## 2. Tải mã nguồn và tạo môi trường Python

```powershell
git clone https://github.com/Min98-10/vn-traffic-sign-detection.git
cd vn-traffic-sign-detection
python -m venv .venv
```

Nếu dùng **Code → Download ZIP** trên GitHub, giải nén rồi mở terminal tại thư mục chứa `setup_data.py` và chạy lệnh tạo `.venv` ở trên.

Các bước sau gọi trực tiếp Python trong `.venv`, không cần kích hoạt môi trường.

## 3. Cài đặt và chuẩn bị dữ liệu

```powershell
.\.venv\Scripts\python.exe setup_data.py
```

Script tự thực hiện:

1. Cài `kagglehub`, `ultralytics`, `tqdm`, `pillow`.
2. Tải dữ liệu Kaggle và sắp xếp vào `data/raw/traffic_train/`.
3. Chuyển nhãn COCO sang YOLO, chia train/val theo `street_id`, với validation khoảng 20% số street và seed 42.
4. Tạo 5 ảnh có khung nhãn trong `check/`.

Nếu đã có đủ ảnh và nhãn gốc, script bỏ qua tải lại; chuyển đổi và tạo ảnh kiểm tra vẫn chạy lại. Script không tự huấn luyện.

Dữ liệu công khai thường không cần xác thực. Nếu Kaggle yêu cầu đăng nhập hoặc chấp nhận điều khoản, cần hoàn tất yêu cầu đó trước khi tải.

### Tải thủ công nếu cần

Mở [ZA Traffic 2020 trên Kaggle](https://www.kaggle.com/datasets/phhasian0710/za-traffic-2020), chọn **Download**, giải nén và đặt dữ liệu đúng vị trí:

```text
data/raw/traffic_train/
├── images/
│   └── ... các ảnh gốc
└── train_traffic_sign_dataset.json
```

Sau đó chạy lại `setup_data.py`. Script cần nhãn JSON COCO; bộ dữ liệu chỉ có nhãn YOLO `.txt` không dùng trực tiếp cho bước chuyển đổi này.

## 4. Kiểm tra nhãn

Mở các ảnh trong `check/` để kiểm tra khung và tên lớp. Đây là ảnh kiểm tra nhãn gốc, chưa phải kết quả dự đoán.

Để tạo lại ảnh kiểm tra hoặc xem cấu trúc dữ liệu gốc:

```powershell
.\.venv\Scripts\python.exe check_labels.py
.\.venv\Scripts\python.exe inspect_data.py
```

| ID | Tên lớp |
| --- | --- |
| 0 | cam_nguoc_chieu |
| 1 | cam_dung_do |
| 2 | cam_re |
| 3 | gioi_han_toc_do |
| 4 | cam_con_lai |
| 5 | nguy_hiem |
| 6 | hieu_lenh |

## 5. Huấn luyện

Kiểm tra PyTorch có nhận GPU CUDA không:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

Nếu kết quả là `True`, chạy:

```powershell
.\.venv\Scripts\python.exe train_yolov8.py
```

Nếu kết quả là `False`, cần cài PyTorch hỗ trợ CUDA phù hợp, hoặc sửa `device=0` thành `device="cpu"` trong `train_yolov8.py`, rồi chạy lệnh trên.

| Tham số | Mặc định | Ý nghĩa |
| --- | --- | --- |
| Model | yolov8s.pt | Trọng số ban đầu, tự tải khi cần |
| epochs | 100 | Số epoch tối đa |
| imgsz | 1280 | Kích thước ảnh huấn luyện |
| batch | 8 | Số ảnh mỗi batch |
| device | 0 | GPU CUDA đầu tiên |
| patience | 20 | Dừng sớm khi không cải thiện |
| name | yolov8s_1280 | Tên lần huấn luyện |

Nếu hết bộ nhớ GPU, giảm `batch` từ 8 xuống 4 hoặc 2; có thể giảm `imgsz` để giảm nhu cầu bộ nhớ.

## 6. Xem kết quả và thử dự đoán

Sau khi huấn luyện thành công, xem đường dẫn kết quả in trong terminal. Thường là `runs/detect/yolov8s_1280/`; lần chạy sau có thể có hậu tố như `yolov8s_12802/`.

- `weights/best.pt`: trọng số tốt nhất theo đánh giá validation.
- `weights/last.pt`: trọng số cuối cùng.
- `results.csv`, `results.png`: số liệu và biểu đồ huấn luyện khi được tạo.

Dự đoán trên một ảnh gốc bằng trọng số vừa huấn luyện (thay đường dẫn ảnh bằng file thực tế):

```powershell
.\.venv\Scripts\yolo.exe predict model=runs/detect/yolov8s_1280/weights/best.pt source="duong_dan_anh.jpg" save=True
```

Sửa đường dẫn `model` theo vị trí `best.pt` thực tế. `source` cũng có thể là đường dẫn thư mục ảnh. Xem ảnh dự đoán tại đường dẫn được lệnh in ra.

## Cấu trúc dự án

Thư mục dữ liệu, môi trường và kết quả được tạo sau khi chạy, không nhất thiết có sẵn trên GitHub.

```text
vn-traffic-sign-detection/
├── README.md
├── setup_data.py                  # Cài thư viện, tải và chuẩn bị dữ liệu
├── convert_to_yolo.py             # Chuyển COCO sang YOLO, chia train/val
├── inspect_data.py                # Xem cấu trúc JSON gốc
├── check_labels.py                # Vẽ nhãn lên 5 ảnh
├── train_yolov8.py                # Huấn luyện YOLOv8s
├── main.py                       # File Python mẫu, không dùng để train
├── .venv/                        # Môi trường Python cục bộ
├── data/raw/traffic_train/
│   ├── images/                   # Ảnh gốc
│   └── train_traffic_sign_dataset.json
├── datasets/vn_signs/
│   ├── data.yaml                 # Đường dẫn dữ liệu và tên lớp
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── labels/
│       ├── train/
│       └── val/
├── check/                        # 5 ảnh kiểm tra nhãn
├── yolov8s.pt                    # Trọng số ban đầu
└── runs/detect/
    └── yolov8s_1280/             # Kết quả huấn luyện
        └── weights/
            ├── best.pt
            └── last.pt
```

`data.yaml` chứa đường dẫn tuyệt đối trên máy đang chạy. Nếu chuyển dự án sang vị trí hoặc máy khác, chạy lại `setup_data.py` hoặc `convert_to_yolo.py` để cập nhật đường dẫn.

## Thí nghiệm v2: YOLOv8 và Faster R-CNN

Phần dưới mô tả thí nghiệm cục bộ bổ sung; hướng dẫn phía trên là pipeline YOLO ban đầu. Dữ liệu và checkpoint không đi kèm commit này. Cần Python, PyTorch/torchvision tương thích, `ultralytics`, `pycocotools`, `numpy`, `pillow`, `matplotlib`, `tqdm` và `kagglehub`; máy đã chạy dùng Python 3.13, torch 2.11.0+cu128, torchvision 0.26.0+cu128 và ultralytics 8.4.220. Cài PyTorch CUDA phù hợp với hệ thống trước khi cài các thư viện còn lại.

- `prepare_split.py`: tạo split v1 từ dữ liệu gốc `data/raw/traffic_train`, theo `street_id`, seed 42. Script không ghi đè dữ liệu đích đã tồn tại.
- `tao_split_v2_reviewed.py`: tạo v2 từ v1 và `bao_cao_eda/anh_trung_khac_nhan.json`. Các lựa chọn ảnh đại diện và giới hạn kiểm tra nhãn cần được xem xét theo `bao_cao_eda/kiem_tra_lai_v2.md`. Kiểm tra bằng `python kiem_tra_v2.py`.
- `train_y1_v2.py`, `train_y2_v2_1280.py`: huấn luyện YOLOv8s 640/1280. Lần chạy 1280 đã giảm batch 8 xuống 4 sau epoch 2 do hết bộ nhớ; đây là khác biệt cần ghi trong báo cáo.
- `train_fasterrcnn.py`: huấn luyện Faster R-CNN pretrained COCO, chọn checkpoint bằng AP validation. `python train_fasterrcnn.py --help` hiển thị tùy chọn.
- `compare_yolo_val.py`, `evaluate_frcnn_val.py`, `danh_gia_coco.py` và `do_toc_do_yolo_frcnn_val.py`: xuất dự đoán validation, tính COCO và đo tốc độ. Các script so sánh hiện dùng đường dẫn checkpoint cố định dưới `experiments/`; cần đặt checkpoint đúng vị trí hoặc sửa đường dẫn trước khi chạy. `compare_test_v2.py` tạo thư mục kết quả mới và từ chối ghi đè.
- `ket_qua_v2/` lưu số liệu và cấu hình đã công bố, không chứa trọng số. Các file có đường dẫn tuyệt đối là dữ liệu lịch sử, không phải đường dẫn di động.

So sánh trên validation bằng COCOeval: YOLOv8s 1280 mAP50 69,72%, mAP50:95 45,94%, AP nhỏ 42,67%; Faster R-CNN lần lượt 63,01%, 39,10%, 33,64%. Hai mô hình dùng đầu vào và NMS khác nhau. Validation được dùng chọn mô hình; một số ảnh test cũng đã được xem và test đã được đánh giá trước đây, cần ghi rõ khi báo cáo. Kết quả so sánh nằm trong `ket_qua_v2/bao_cao_so_sanh_validation.md`.
