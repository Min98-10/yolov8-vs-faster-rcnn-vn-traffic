# vn-traffic-sign-detection

Phát hiện biển báo giao thông Việt Nam bằng YOLOv8.

## Tải dữ liệu từ Kaggle

Dữ liệu ảnh được tải riêng từ Kaggle, không đi kèm mã nguồn trên GitHub.

**Bộ dữ liệu: [ZA Traffic 2020 trên Kaggle](https://www.kaggle.com/datasets/phhasian0710/za-traffic-2020).** Metadata của dữ liệu ghi năm 2020, đơn vị đóng góp là Zalo.ai.

1. Đăng nhập [Kaggle](https://www.kaggle.com/) và mở [ZA Traffic 2020](https://www.kaggle.com/datasets/phhasian0710/za-traffic-2020).
2. Chọn **Download** để tải dữ liệu, sau đó giải nén.
3. Đặt thư mục `images` và file `train_traffic_sign_dataset.json` vào `data/raw/traffic_train/` trong thư mục dự án. Nếu dữ liệu giải nén có nhiều thư mục lồng nhau, tìm hai mục này và đặt đúng cấu trúc bên dưới.

```text
vn-traffic-sign-detection/
├── data/
│   └── raw/
│       └── traffic_train/
│           ├── images/
│           │   └── ... các file ảnh gốc
│           └── train_traffic_sign_dataset.json
├── convert_to_yolo.py
├── check_labels.py
└── train_yolov8.py
```

Script chuyển đổi cần ảnh gốc và nhãn JSON theo định dạng COCO; bộ dữ liệu chỉ có nhãn YOLO `.txt` không dùng trực tiếp cho bước chuyển đổi này.

## Chuẩn bị và chạy

Mở terminal tại thư mục gốc của dự án và cài các thư viện:

```powershell
python -m pip install ultralytics tqdm pillow
```

Chuyển nhãn COCO sang YOLO và chia dữ liệu train/val:

```powershell
python convert_to_yolo.py
```

Lệnh này tạo `datasets/vn_signs/`, gồm ảnh, nhãn và `data.yaml` với đường dẫn phù hợp với máy đang chạy. Chạy lại lệnh nếu chuyển dự án sang vị trí khác.

Tạo 5 ảnh để kiểm tra nhãn:

```powershell
python check_labels.py
```

Mở thư mục `check/` để xem kết quả, sau đó huấn luyện:

```powershell
python train_yolov8.py
```

Mặc định script dùng GPU CUDA đầu tiên (`device=0`). Nếu chạy bằng CPU, sửa thành `device="cpu"` trong `train_yolov8.py`. File trọng số `yolov8s.pt` sẽ được Ultralytics tải khi cần nếu máy có kết nối mạng.

## Đẩy mã nguồn lên GitHub

Chỉ thêm các file mã nguồn và tài liệu cần chia sẻ. Tải dữ liệu từ Kaggle theo hướng dẫn trên thay vì đưa toàn bộ ảnh hoặc file ZIP vào Git.

```powershell
git add README.md
git commit -m "Huong dan tai du lieu tu Kaggle"
git push origin main
```
