# YOLO 1280 trên Colab với Hugging Face — không dùng Google Drive

Repository dataset private: `Min98-10/vn-traffic-sign-dataset`. Dataset gốc giữ trên nhánh `main`; checkpoint dùng nhánh riêng `yolo1280-v2-checkpoints`, trong `training/yolo1280_v2/`. Không tải lại dataset: dùng `/content/vn_signs_split_v2_reviewed.zip` đã có. Không train đồng thời hai phiên trên cùng nhánh.

## 1. Thiết lập bí mật và upload ban đầu

1. Trong Colab mở biểu tượng Secrets, tạo secret `hf_token` chứa Hugging Face token có quyền **read và write** với repository dataset private. Bật quyền truy cập notebook. Không dán token vào code, log hay chat.
2. Trên máy Windows tìm thư mục `colab_upload_yolo1280/vn_traffic`: trong đó có `colab_training.zip`, `experiments/ablation_yolo1280/results.csv` và hai file `weights/last_resume.pt`, `weights/best_resume.pt`.
3. Mở notebook `upload_yolo1280_hf.ipynb` trên Colab. Dùng Files → Upload to session storage để tải **bốn file riêng** trên vào `/content` (không upload lại dataset). Chạy từng cell. Nếu thiếu dung lượng hoặc tải gián đoạn, kiểm tra lại các file cục bộ.
4. Cell upload kiểm tra hash của 3 file snapshot, yêu cầu repo private, tạo nhánh `yolo1280-v2-checkpoints` từ main nếu chưa có rồi tạo một commit chứa 4 file. Nếu remote đã có checkpoint, lệnh sẽ từ chối ghi đè; xác minh tiến độ hiện tại, không tự xóa remote.

Máy làm việc của Codex đã thử kết nối nhưng bị chặn, do đó không khẳng định bốn file đã được upload. Cell này chỉ cần chạy một lần, sau khi hoàn tất sẽ in thông báo thành công.

## 2. Resume trên T4

1. Mở `train_yolo1280_hf.ipynb` trong cùng runtime, chọn GPU. Notebook lấy token từ Secret, tải ZIP package và 3 file checkpoint/log từ nhánh riêng trên Hugging Face.
2. Cell preflight in phiên bản torch/torchvision/Ultralytics, GPU và kiểm tra CUDA NMS. File dataset `/content/vn_signs_split_v2_reviewed.zip` được giải nén vào `/content/traffic_data`; kiểm tra SHA-256 train/val/test và counts v2. Nếu thư mục tạm đã tồn tại, dùng runtime sạch hoặc xác minh rồi xóa riêng bản tạm; không xóa file ZIP gốc.
3. Cell train kiểm tra checkpoint có optimizer/scaler và đúng seed 42, AdamW, batch 4, imgsz 1280, tổng 100 epochs; đối chiếu epoch trong CSV. Snapshot ban đầu đã xong epoch 22 nên bắt đầu 23/100. Khi đã tiếp tục lần sau, notebook sẽ dùng checkpoint remote mới nhất.
4. Ở cuối mỗi epoch, callback sao chép snapshot vào `/content/yolo1280_hf/pending`, sau đó commit **đồng thời** last và CSV lên HF; best chỉ được cập nhật khi fitness cải thiện. Nếu upload lỗi, tự thử tối đa 4 lần rồi dừng train, giữ local pending. Chạy cell `--sync-only` khi mạng ổn định; sau đó chạy lại cell train để resume từ bản remote. Không restart runtime trước khi đồng bộ thành công, vì `/content` là lưu trữ tạm.

Trong script, checkpoint dùng full optimizer/scaler của Ultralytics; scheduler được Ultralytics tái tạo theo epoch, không phải bảo đảm chuỗi tính toán giống bit trên Windows và T4. `workers=2` thay đổi quy trình nạp dữ liệu so với Windows; công bố khác biệt phần cứng, thư viện và workers. Không dùng `best.pt` stripped optimizer để resume. AP_small cần đánh giá riêng bằng COCOeval sau khi train hoàn tất.

## 3. Dung lượng và lịch sử

Chỉ có tên file `last_resume.pt`, `best_resume.pt`, `results.csv` cố định trong trạng thái hiện tại của nhánh; không tạo file checkpoint mang tên epoch. Tuy nhiên, **Hugging Face vẫn có thể giữ nội dung cũ trong lịch sử Git/LFS/Xet**. Cách này không bảo đảm dung lượng vật lý hay quota sẽ không tăng. Không tự động squash/xóa lịch sử vì thao tác đó viết lại lịch sử và có thể ảnh hưởng các phiên khác; cân nhắc thao tác bảo trì riêng sau khi sao lưu và kiểm tra nhánh. Các tệp dataset trên `main` không bị chỉnh sửa.

Hugging Face và Colab có thể ngắt kết nối, giới hạn tài nguyên, hoặc hết quota. Nếu phiên Colab bị hủy trước khi checkpoint pending được gửi thành công, dữ liệu chỉ có trên `/content` có thể mất. Kiểm tra thông báo `Hugging Face synced epoch ...` sau mỗi epoch.

## 4. Kiểm thử và giới hạn

Đã kiểm tra cục bộ: Python syntax, cấu trúc notebook, đọc checkpoint epoch 22, kiểm thử giả lập commit thành công/thất bại/retry, so khớp SHA-256 checkpoint. Chưa kiểm thử upload thực, secret, Google Colab, T4, hoặc khả năng resume trên PyTorch 2.14.1+cu130. Trước train chính cần xác minh đầy đủ các bước trên runtime thật. Không chia sẻ token; chỉ giải nén/tải checkpoint từ repo bạn tin cậy.
