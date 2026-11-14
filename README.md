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
