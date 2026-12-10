"""Build the technical report from repository evidence.
Requires matplotlib; generates OOXML using the Python standard library.
Run: python docs/build_report.py. Open in Word and update the TOC (Ctrl+A, F9).
"""
from __future__ import annotations
import ast, datetime, html, json, pathlib, zipfile, re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT=pathlib.Path(__file__).resolve().parent.parent
DOCS=ROOT/'docs'; DOCS.mkdir(exist_ok=True)
OUTPUT=DOCS/'Bao_cao_ky_thuat_nhan_dien_bien_bao.docx'

def load(path):
 p=ROOT/path
 return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None
summary=load('ket_qua_v2/split_v2_summary.json')
yolo=load('ket_qua_v2/yolo1280_val_metrics.json'); frcnn=load('ket_qua_v2/fasterrcnn_val_metrics.json'); speeds=load('ket_qua_v2/toc_do_validation.json')
classes=['cam_nguoc_chieu','cam_dung_do','cam_re','gioi_han_toc_do','cam_con_lai','nguy_hiem','hieu_lenh']
if summary is None: raise SystemExit('Missing ket_qua_v2/split_v2_summary.json')

# Figures are produced from known code flow and tracked split summary.
fig,ax=plt.subplots(figsize=(12,2.5)); ax.set_xlim(0,12); ax.set_ylim(0,3); ax.axis('off')
boxes=[('Ảnh RGB',.15,1.9),('Đọc ảnh /\nresize',2.45,1.9),('YOLOv8s hoặc\nFaster R-CNN',4.75,1.9),('NMS + lọc\nđiểm',7.25,1.9),('BBox + lớp\n+ score / JSON',9.6,1.9)]
for text,x,y in boxes:
 ax.add_patch(FancyBboxPatch((x,y-.65),2.1,1,boxstyle='round,pad=.08',facecolor='#eaf2f8',edgecolor='#285c85')); ax.text(x+1.05,y-.15,text,ha='center',va='center',fontsize=10)
for i in range(len(boxes)-1): ax.add_patch(FancyArrowPatch((boxes[i][1]+2.18,1.75),(boxes[i+1][1]-.08,1.75),arrowstyle='->',mutation_scale=13))
ax.text(6,0.45,'COCOeval đối chiếu dự đoán với nhãn thật (val/test)',ha='center',fontsize=10); fig.tight_layout(); flow=DOCS/'so_do_luong.png'; fig.savefig(flow,dpi=160,bbox_inches='tight'); plt.close(fig)
fig,ax=plt.subplots(figsize=(10,4.4)); ids=list(range(1,8)); width=.25
for offset,split in enumerate(('train','val','test')):
 values=[summary[split]['classes'].get(str(i),0) for i in ids]; ax.bar([i+(offset-1)*width for i in ids],values,width,label=split)
ax.set_xticks(ids,[str(i) for i in ids]); ax.set_xlabel('ID lớp COCO (YOLO = ID − 1)'); ax.set_ylabel('Số box'); ax.set_title('Phân bố box v2 theo lớp và tập'); ax.legend(); fig.tight_layout(); chart=DOCS/'phan_bo_lop.png'; fig.savefig(chart,dpi=160); plt.close(fig)

# Document as structured blocks, with sources next to substantive claims.
blocks=[]
def H(level,text): blocks.append(('h',level,text))
def P(text): blocks.append(('p',text))
def C(text): blocks.append(('code',text))
def T(caption,headers,rows): blocks.append(('table',caption,headers,rows))
def I(path,caption): blocks.append(('image',path,caption))
def missing(name): P('Chưa có trong repo: '+name+'. Đề xuất: bổ sung cấu hình hoặc bằng chứng thực nghiệm và cập nhật tài liệu.')

blocks.append(('cover',))
blocks.append(('toc',))
H(1,'Chương 1. Tổng quan dự án')
P('Bài toán là phát hiện biển báo giao thông Việt Nam trong ảnh đường phố: xác định vị trí box, nhóm biển và điểm tin cậy. Các thí nghiệm chính dùng YOLOv8s một giai đoạn và Faster R-CNN ResNet50-FPN hai giai đoạn. Người đọc phù hợp là nhóm nghiên cứu, giảng viên và người phát triển; đây là đối tượng tài liệu, không phải một giao diện sản phẩm đã triển khai. Nguồn: README.md; train_y1_v2.py::main; train_fasterrcnn.py::main.')
P('Phạm vi hiện có: chuẩn bị nhãn, huấn luyện, xuất dự đoán, đánh giá COCO và đo thời gian. Hai mô hình dùng chung v2; nhãn là 7 nhóm, không mã hóa riêng tất cả giá trị tốc độ hoặc hướng rẽ. Dữ liệu có thể còn nhãn thiếu/sai; phép kiểm tra tự động chỉ xác minh tính nhất quán. Nguồn: prepare_split.py::NAMES; kiem_tra_v2.py; bao_cao_eda/kiem_tra_lai_v2.md.')
T('Bảng 1.1. Danh sách nhóm biển', ['YOLO','COCO','Tên lớp'],[[str(i),str(i+1),name] for i,name in enumerate(classes)])
H(2,'1.1. Cấu trúc và thành phần')
C('''README.md; setup_data.py; convert_to_yolo.py; prepare_split.py
train_y1_v2.py; train_y2_v2_1280.py; train_fasterrcnn.py
danh_gia_coco.py; compare_yolo_val.py; compare_test_v2.py
ket_qua_v2/; bao_cao_eda/; yolov8_results/
data/; datasets/; experiments/ (tài nguyên cục bộ, bị Git bỏ qua)''')
P('Ngôn ngữ chính là Python; mã sử dụng Ultralytics, PyTorch/torchvision, pycocotools, Pillow, NumPy, matplotlib, tqdm và kagglehub. Khảo sát Python mức gốc bằng AST được liệt kê tại Phụ lục B. Không tìm thấy notebook hoặc file requirements.txt/pyproject.toml ở phạm vi kiểm tra; phiên bản thư viện tham chiếu từ config và README, không suy ra phiên bản cho các thư viện chưa lưu. Nguồn: setup_data.py::main; train_fasterrcnn.py; ket_qua_v2/fasterrcnn_config.json; README.md.')
H(1,'Chương 2. Kiến trúc và luồng hoạt động')
I(flow,'Hình 2.1. Luồng phát hiện ảnh và đánh giá; nhánh so sánh sử dụng COCOeval.')
P('Ảnh được đọc từ đường dẫn; YOLO.predict xử lý ảnh và trả box xyxy, class, score. TrafficDataset.__getitem__ đọc RGB, chuyển tensor và đổi box COCO xywh thành xyxy cho Faster R-CNN. Bộ dự đoán Faster R-CNN trả box/lớp/score; evaluate chuyển về JSON COCO xywh. Không có module phân loại độc lập sau phát hiện. Nguồn: compare_yolo_val.py; train_fasterrcnn.py::TrafficDataset.__getitem__; train_fasterrcnn.py::evaluate.')
P('Các script so sánh dùng NMS được thư viện cung cấp; logic đầu mô hình và transform không được cài đặt lại trong repo. README có ví dụ lệnh Ultralytics dự đoán ảnh; repo chưa có giao diện, API phục vụ chung hoặc pipeline video/webcam riêng. Nguồn: compare_test_v2.py::main; README.md mục dự đoán.')
H(1,'Chương 3. Dữ liệu và tiền xử lý')
P('Nguồn: ZA Traffic 2020 qua Kaggle dataset phhasian0710/za-traffic-2020. setup_data.py::dataset_ready kiểm tra JSON và ảnh, main cài phụ thuộc, tải và gọi chuyển đổi; pipeline cũ convert_to_yolo.py chia train/val theo street_id, seed 42, khoảng 20% số street cho val, không tạo test.')
T('Bảng 3.1. Dữ liệu v2 được lưu trong repo', ['Tập','Ảnh','Box','Street'],[[s,str(summary[s]['images']),str(summary[s]['annotations']),str(summary[s]['streets'])] for s in ('train','val','test')])
P('prepare_split.py::main tạo v1: kiểm tra ảnh, class 1–7, box hợp lệ; loại box trùng chính xác; xáo trộn street với seed 42 và chấm 15.000 phương án theo kích thước tập và phân bố lớp mục tiêu 80/10/10. tao_split_v2_reviewed.py tạo v2 bằng lựa chọn ảnh đại diện, xử lý nhóm ảnh trùng; các quyết định và loại bỏ nằm tại ket_qua_v2/split_v2_decisions.json và split_v2_change_log.json. Các ảnh được hard link nếu có thể, nếu không sẽ sao chép.')
I(chart,'Hình 3.1. Phân bố số box từng lớp từ ket_qua_v2/split_v2_summary.json.')
P('COCO: ảnh, annotation, category_id từ 1; bbox=[x,y,w,h] theo pixel ảnh gốc. YOLO: một txt/ảnh với class ID từ 0 và tọa độ chuẩn hóa; x_c=(x+w/2)/W, y_c=(y+h/2)/H, w_n=w/W, h_n=h/H. Nguồn: prepare_split.py::main; tao_split_v2_reviewed.py; kiem_tra_v2.py.')
P('Theo cấu hình YOLO 1280 đã lưu: HSV H=0,015, S=0,7, V=0,4; translate=0,1; scale=0,5; mosaic=1,0; close_mosaic=10; fliplr=0, flipud=0, mixup=0, copy_paste=0. Các trường auto_augment và erasing có trong cấu hình chung, không đủ bằng chứng khẳng định chúng được áp dụng cho detect. Faster R-CNN dataset chỉ thấy RGB/to_tensor; resize/normalize nội bộ torchvision. Nguồn: ket_qua_v2/yolo1280_args.yaml; train_fasterrcnn.py::TrafficDataset.__getitem__, main.')
H(1,'Chương 4. Mô hình')
P('YOLO: train_y1_v2.py::main và train_y2_v2_1280.py::main dùng yolov8s.pt pretrained, 7 lớp từ data.yaml, input 640 hoặc 1280. Log phiên train ban đầu ghi mô hình 11.138.309 tham số trước khi fuse; số liệu checkpoint/fused có thể khác. Nguồn: train_1280_output.log (nếu có cục bộ). Cấu trúc backbone/neck/head chi tiết nằm trong Ultralytics/checkpoint, không được khai báo kiến trúc lại trong repo. Lý do chọn: đề bài không nằm trong repo; nhận định người viết: mô hình một giai đoạn phù hợp làm baseline tốc độ. Nguồn: train_y1_v2.py::main; train_y2_v2_1280.py::main; ket_qua_v2/yolo1280_args.yaml.')
P('Faster R-CNN: torchvision fasterrcnn_resnet50_fpn, backbone ResNet-50 + FPN, RPN đề xuất vùng và ROI heads phân loại/hồi quy; thay predictor thành 8 đầu ra (7 lớp + nền). Pretrained FasterRCNN_ResNet50_FPN_Weights.DEFAULT; min_size=800, max_size=1333. Số tham số Faster R-CNN: chưa được lưu trong repo. Nguồn: train_fasterrcnn.py::main.')
P('Trọng số tham khảo cục bộ: experiments/Y1_v2_yolov8s_640-2/weights/best.pt; experiments/Y2_v2_yolov8s_1280/weights/best.pt; experiments/F1_fasterrcnn_v2/best.pt. Các file experiments được .gitignore loại khỏi commit; khả dụng phụ thuộc máy. yolov8s.pt là trọng số khởi tạo mặc định. Nguồn: .gitignore; train_y1_v2.py::main; train_fasterrcnn.py::main.')
H(1,'Chương 5. Thuật toán chi tiết')
H(2,'5.1. Hàm mất mát và tối ưu')
P('Mục đích: giảm sai số định vị và phân loại trong huấn luyện. YOLO log ghi box_loss, cls_loss, dfl_loss; cấu hình gain box=7,5; cls=0,5; dfl=1,5. Công thức cụ thể, cách gán nhãn, objectness riêng và cách kết hợp do phiên bản Ultralytics thực hiện, không được định nghĩa trong mã repo; không khẳng định thêm thành phần objectness. Nguồn: ket_qua_v2/yolo1280_results.csv; ket_qua_v2/yolo1280_args.yaml; train_y2_v2_1280.py::main.')
P('Faster R-CNN: model(images, targets) trả từ điển loss; script cộng các giá trị thành L=Σ Lᵢ, backprop và SGD.step. Công thức thành phần cụ thể do torchvision thực hiện, chưa được cài đặt trong repo. Các tham số SGD lr=0,005; momentum=0,9; weight_decay=0,0005; MultiStepLR milestones [12,17], gamma=0,1; batch 2 và 20 epoch. Nguồn: train_fasterrcnn.py::main; ket_qua_v2/fasterrcnn_config.json.')
C('loss_dict = model(images, targets)\nloss = sum(loss_dict.values())\noptimizer.zero_grad(); loss.backward(); optimizer.step()\nscheduler.step()')
P('YOLO: optimizer=AdamW trong args.yaml đã lưu, lr0=0,000909, lrf=0,01; script train tối đa 100 epoch, patience 20, seed 42. Với 1280 cấu hình lưu sau resume là batch 4; batch ban đầu 8 theo script. Scheduler chi tiết cần kiểm tra phiên bản Ultralytics và log; không suy ra từ tên cấu hình. Nguồn: train_y2_v2_1280.py::main; ket_qua_v2/yolo1280_args.yaml.')
H(2,'5.2. IoU, NMS và đánh giá')
P('IoU(A,B)=diện tích giao(A,B)/diện tích hợp(A,B). NMS sắp theo điểm, giữ box tốt nhất rồi loại các box chồng lấn vượt ngưỡng theo cách thư viện thực hiện. Với so sánh test: YOLO conf=0,001, IoU NMS=0,7, max_det=100; Faster R-CNN score_thresh=0,001, max=100, NMS mặc định torchvision, báo cáo cấu hình ghi 0,5. Nguồn: compare_test_v2.py::main; experiments/comparison_v2_test/settings.json.')
C('Sắp xếp dự đoán theo score giảm dần\nLặp: giữ box điểm cao nhất; loại box tương tự khi IoU vượt ngưỡng\nGhép dự đoán với nhãn cùng lớp theo ngưỡng IoU để đánh giá')
P('YOLOv8 thuộc họ anchor-free theo tài liệu mô hình; chi tiết assigner là triển khai thư viện, không phải thuật toán tự viết ở repo. Faster R-CNN dùng RPN/anchor và ROI head trong torchvision; cấu hình anchor mặc định không được chép tường minh trong script. Nguồn: train_fasterrcnn.py::main; Ultralytics và torchvision (Phụ lục E).')
missing('tracking, OCR, ROI tự định nghĩa, làm mượt khung hình, HSV/contour/Hough để phát hiện')
H(1,'Chương 6. Quy trình huấn luyện')
P('Quy trình v2: tải dữ liệu → prepare_split.py → tao_split_v2_reviewed.py → kiem_tra_v2.py → train_y1_v2.py hoặc train_y2_v2_1280.py → train_fasterrcnn.py. setup_data.py tự gọi pipeline cũ, không tự tạo v2; script v2 từ chối ghi đè thư mục có sẵn. Chuẩn bị file gốc, JSON nhóm ảnh trùng và checkpoint là điều kiện thực tế. Nguồn: setup_data.py::main; prepare_split.py::main; tao_split_v2_reviewed.py.')
C('python setup_data.py\npython prepare_split.py\npython tao_split_v2_reviewed.py\npython kiem_tra_v2.py\npython train_y1_v2.py\npython train_y2_v2_1280.py\npython train_fasterrcnn.py')
P('YOLO log epoch tại ket_qua_v2/yolo640_results.csv và yolo1280_results.csv; Faster R-CNN tại ket_qua_v2/fasterrcnn_metrics.jsonl. xuat_tensorboard.py xuất lại tóm tắt epoch nếu cài TensorBoard; không phải log sự kiện gốc theo thời gian thực, chưa có bằng chứng chia sẻ W&B/TensorBoard. Nguồn: xuat_tensorboard.py; ket_qua_v2/.')
H(1,'Chương 7. Suy luận và vận hành')
P('README có lệnh dự đoán ảnh bằng Ultralytics CLI; replace model và source bằng đường dẫn có thật. compare_yolo_val.py xuất JSON cả tập val; compare_test_v2.py::main xuất YOLO 640 và Faster R-CNN trên test và từ chối ghi đè thư mục kết quả hiện có. Script đánh giá kiểm tra định dạng bbox và score. Nguồn: README.md; compare_yolo_val.py; compare_test_v2.py::main; danh_gia_coco.py::main.')
C('yolo predict model=runs/detect/yolov8s_1280/weights/best.pt source="duong_dan_anh.jpg" save=True\npython danh_gia_coco.py --annotations datasets/vn_signs_split_v2_reviewed/annotations/val.json --predictions experiments/compare_yolo_640_1280_val/yolo1280_predictions.json --output metrics.json')
P('Cài đặt trên Windows theo README: tạo môi trường python -m venv .venv, kích hoạt môi trường, chạy python setup_data.py; GPU cần bản torch CUDA tương thích. Không có requirements.txt/environment.yml được tìm thấy trong repo; config Faster R-CNN ghi torch 2.11.0+cu128 và torchvision 0.26.0+cu128, README ghi ultralytics 8.4.220. Đường dẫn data.yaml sinh ra là tuyệt đối; phải tạo lại/điều chỉnh khi chuyển máy. Nguồn: README.md; ket_qua_v2/fasterrcnn_config.json; prepare_split.py::main.')
missing('hướng dẫn Linux đã xác thực, lệnh video/webcam riêng, xuất ONNX/TensorRT, quantization và benchmark real-time')
P('Sự cố quan sát trong log cục bộ: hết dung lượng khi giải nén hoặc output_dir không rỗng, và CUDA OOM với batch 8. Không tự xóa dữ liệu dở; kiểm tra dung lượng, cấu trúc và checkpoint. YOLO 1280 đã resume batch 4; ví dụ resume phải trỏ last.pt còn optimizer. Nguồn: setup_data.py::dataset_ready; ket_qua_v2/yolo1280_args.yaml; train_1280_error.log nếu file cục bộ tồn tại.')
H(1,'Chương 8. Đánh giá hiệu năng')
P('Precision=TP/(TP+FP), Recall=TP/(TP+FN), F1=2PR/(P+R). AP là diện tích dưới đường precision–recall theo quy ước COCO; mAP trung bình AP theo lớp. AP50 dùng IoU 0,50; AP50:95 trung bình các ngưỡng 0,50 đến 0,95, bước 0,05. AP nhỏ xét area <32² pixel² trong hệ tọa độ gốc; FPS=số ảnh/tổng giây đo. Nguồn: danh_gia_coco.py::main; train_fasterrcnn.py::evaluate.')
if yolo and frcnn and speeds:
 a=yolo['metrics']; b=frcnn['metrics']; rows=[]
 for label,key in [('mAP50','AP50'),('mAP50:95','AP50_95'),('AP nhỏ','AP_small'),('AP vừa','AP_medium'),('AP lớn','AP_large')]: rows.append([label,f"{a[key]*100:.2f}%",f"{b[key]*100:.2f}%"])
 rows.append(['FPS (50 ảnh)',f"{speeds['yolo']['fps']:.2f}",f"{speeds['fasterrcnn']['fps']:.2f}"])
 T('Bảng 8.1. Validation v2; số liệu từ file JSON được lưu', ['Chỉ số','YOLOv8s 1280','Faster R-CNN'],rows)
else: missing('file JSON chỉ số so sánh validation')
curve=ROOT/'experiments/Y2_v2_yolov8s_1280/results.png'
if curve.exists(): I(curve,'Hình 8.1. Đường cong train/validation YOLO 1280 từ experiments/Y2_v2_yolov8s_1280/results.png; ảnh là kết quả cục bộ.')
else: P('Chưa có trong repo: ảnh results.png của lần YOLO 1280 trong checkout hiện tại.')
P('Nguồn bảng: ket_qua_v2/yolo1280_val_metrics.json; ket_qua_v2/fasterrcnn_val_metrics.json; ket_qua_v2/toc_do_validation.json. 441 ảnh validation; YOLO 1280/NMS 0,7 và Faster R-CNN min 800/max 1333/NMS 0,5. Đo 50 ảnh, 10 warmup, batch 1 trên RTX 3060, gồm decode đến chuyển kết quả về CPU, không vẽ/lưu. Một lần đo, không phải benchmark đa lần. Nguồn: ket_qua_v2/bao_cao_so_sanh_validation.md; do_toc_do_yolo_frcnn_val.py::run.')
P('Validation đã tham gia chọn mô hình; test đã đánh giá YOLO 640 và Faster R-CNN và một số ảnh test từng được xem. Vì thế không trình bày test như hoàn toàn chưa được tiếp cận. Các ví dụ lỗi được chọn tự động không chứng minh nguyên nhân mờ, che khuất hay ánh sáng; chưa có phân tích thủ công đầy đủ trong repo. Nguồn: compare_test_v2.py::main; ket_qua_v2/bao_cao_so_sanh_validation.md; minh_hoa_bien_nho.py.')
H(1,'Chương 9. Hạn chế và hướng phát triển')
P('Hạn chế dựa trên hiện trạng: nhãn có trường hợp trùng và mâu thuẫn; phát hiện gần trùng không chứng minh không rò rỉ; các ảnh nhỏ khó kiểm tra; cấu hình 640/1280 khác batch, Faster R-CNN khác resize/NMS. Việc đánh giá và script có đường dẫn cố định; thiếu file requirements và benchmark video. Nguồn: bao_cao_eda/kiem_tra_lai_v2.md; train_y2_v2_1280.py::main; README.md; .gitignore.')
P('Đề xuất chưa triển khai: rà soát nhãn và tập đánh giá độc lập mới; thí nghiệm kiểm soát batch/augmentation; tiling với đo độ trễ; cân bằng lớp; tracking/video, edge và quantization; thu thập thêm ảnh mưa/đêm. Đây là hướng phát triển, không phải tính năng đã có. Nguồn cho khoảng trống: kiểm kê script repo và README.md.')
H(1,'Phụ lục A. Bảng cấu hình lưu trong repo')
args=ROOT/'ket_qua_v2/yolo1280_args.yaml'
if args.exists():
 for line in args.read_text(encoding='utf8').splitlines():
  if line.strip() and not line.lstrip().startswith('#'): blocks.append(('smallcode',line))
 P('Nguồn: ket_qua_v2/yolo1280_args.yaml, cấu hình được lưu sau resume; không phải mọi trường đều được dùng cho detect. Faster R-CNN: ket_qua_v2/fasterrcnn_config.json và train_fasterrcnn.py::main.')
else: missing('ket_qua_v2/yolo1280_args.yaml')
H(1,'Phụ lục B. Danh sách mã Python được khảo sát')
rows=[]
for p in sorted(ROOT.glob('*.py')):
 try:
  text=p.read_text(encoding='utf-8-sig'); tree=ast.parse(text); names=[n.name for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef))]; rows.append([p.name,', '.join(names) if names else 'Script mức mô-đun'])
 except Exception as e: rows.append([p.name,'Không phân tích AST: '+str(e)])
T('Bảng B.1. Kiểm kê các file Python ở gốc repository', ['File','Hàm/lớp hoặc loại'],rows)
H(1,'Phụ lục C. Mã lớp và mô tả')
T('Bảng C.1. Mapping từ dữ liệu sang mô hình', ['ID COCO','ID YOLO','Tên nhóm'],[[str(i+1),str(i),name] for i,name in enumerate(classes)])
P('Nguồn: prepare_split.py::NAMES; chuyển category_id − 1 trong prepare_split.py::main; train_fasterrcnn.py::TrafficDataset.__getitem__ giữ category_id COCO.')
H(1,'Phụ lục D. Thuật ngữ')
T('Bảng D.1. Thuật ngữ', ['Thuật ngữ','Ý nghĩa'],[['BBox','Khung chữ nhật định vị đối tượng'],['IoU','Tỷ lệ giao trên hợp giữa hai box'],['NMS','Lọc box dự đoán chồng lấn'],['AP / mAP','Độ chính xác trung bình / trung bình theo lớp'],['RPN / FPN','Mạng đề xuất vùng / mạng đặc trưng đa tỉ lệ'],['Epoch / batch','Một lượt qua tập train / nhóm ảnh trong một bước']])
H(1,'Phụ lục E. Tài liệu và nguồn công cụ')
P('Nguồn repo: README.md; ket_qua_v2/; train_fasterrcnn.py; prepare_split.py; tài liệu này dẫn đường dẫn và tên hàm tại từng mục. Tài liệu gốc và mô hình dùng: Ultralytics YOLOv8 — https://docs.ultralytics.com/models/yolov8/ ; torchvision Faster R-CNN — https://pytorch.org/vision/stable/models/faster_rcnn.html ; COCO API — https://github.com/cocodataset/cocoapi ; bộ dữ liệu ZA Traffic 2020 — https://www.kaggle.com/datasets/phhasian0710/za-traffic-2020. Đề xuất bổ sung trích dẫn paper theo tài liệu nhóm thực sự đã đọc.')

# Lightweight OOXML renderer. It creates standard headings, TOC field, header, footer,
# page number, framed tables and embedded PNG; Word updates the TOC field on opening.
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'; R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
def esc(s): return html.escape(str(s),quote=False)
def run(s,props=''): return f'<w:r>{props}<w:t xml:space="preserve">{esc(s)}</w:t></w:r>'
def para(text='',style=None,prop='',rprop=''):
 pp=f'<w:pPr>{f"<w:pStyle w:val={chr(34)}{style}{chr(34)}/>" if style else ""}{prop}</w:pPr>'
 return f'<w:p>{pp}{run(text,rprop)}</w:p>'
def fld(code,placeholder=''):
 return '<w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText xml:space="preserve">'+esc(code)+'</w:instrText></w:r><w:r><w:fldChar w:fldCharType="separate"/></w:r>'+run(placeholder)+'<w:r><w:fldChar w:fldCharType="end"/></w:r>'
def pagebreak(): return '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'
def table(headers,rows):
 border=''.join(f'<w:{x} w:val="single" w:sz="4" w:color="777777"/>' for x in ('top','left','bottom','right','insideH','insideV'))
 result='<w:tbl><w:tblPr><w:tblW w:w="0" w:type="auto"/><w:tblBorders>'+border+'</w:tblBorders></w:tblPr>'
 for ix,row in enumerate([headers]+rows):
  result+='<w:tr>'
  for val in row: result+='<w:tc><w:tcPr><w:tcW w:w="0" w:type="auto"/>' + ('<w:shd w:fill="DFEAF2"/>' if ix==0 else '') + '</w:tcPr>'+para(val,rprop='<w:rPr><w:b/></w:rPr>' if ix==0 else '')+'</w:tc>'
  result+='</w:tr>'
 return result+'</w:tbl>'
rels=[]; pics=[]; body=[]; rid=10
for b in blocks:
 if b[0]=='cover':
  body += [para('ĐỀ TÀI: PHÁT HIỆN BIỂN BÁO GIAO THÔNG VIỆT NAM','Title'),para('BÁO CÁO KỸ THUẬT','Title'),para('Phiên bản: 1.0'),para('Ngày: '+datetime.date.today().isoformat()),para('Tác giả: .................................................................'),pagebreak()]
 elif b[0]=='toc': body += [para('MỤC LỤC','Heading1'),'<w:p>'+fld(' TOC \\o "1-3" \\h \\z \\u ','Mở tài liệu trong Word, chọn toàn bộ (Ctrl+A), nhấn F9 để cập nhật mục lục.')+'</w:p>',pagebreak()]
 elif b[0]=='h': body.append(para(b[2],f'Heading{b[1]}'))
 elif b[0]=='p': body.append(para(b[1]))
 elif b[0]=='code':
  for line in b[1].split('\n'): body.append(para(line,prop='<w:shd w:fill="EEEEEE"/>',rprop='<w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/><w:sz w:val="20"/></w:rPr>'))
 elif b[0]=='smallcode': body.append(para(b[1],prop='<w:spacing w:after="0"/>',rprop='<w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/><w:sz w:val="18"/></w:rPr>'))
 elif b[0]=='table': body.extend([para(b[1],'Caption'),table(b[2],b[3])])
 elif b[0]=='image':
  path=b[1]; rel=f'rId{rid}'; rid+=1; name=f'image{len(pics)+1}.png'; pics.append((name,path)); rels.append(f'<Relationship Id="{rel}" Type="{R}/image" Target="media/{name}"/>'); cx=5600000; cy=1500000 if 'luong' in path.name else 2600000
  body.append(f'<w:p><w:r><w:drawing><wp:inline xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"><wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{rid}" name="{name}"/><a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr><pic:cNvPr id="0" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="{rel}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>'); body.append(para(b[2],'Caption'))
sect='<w:sectPr><w:headerReference w:type="default" r:id="rIdHeader"/><w:footerReference w:type="default" r:id="rIdFooter"/><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1417" w:bottom="1417" w:left="1417" w:right="1417" w:header="700" w:footer="700"/></w:sectPr>'
document=f'<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="{W}" xmlns:r="{R}"><w:body>'+''.join(body)+sect+'</w:body></w:document>'
styles=f'''<?xml version="1.0" encoding="UTF-8"?><w:styles xmlns:w="{W}"><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/><w:sz w:val="26"/><w:szCs w:val="26"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="100" w:line="312" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults><w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style><w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:pPr><w:jc w:val="center"/></w:pPr><w:rPr><w:b/><w:sz w:val="36"/></w:rPr></w:style><w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:pPr><w:outlineLvl w:val="0"/><w:spacing w:before="240" w:after="120"/></w:pPr><w:rPr><w:b/><w:sz w:val="30"/></w:rPr></w:style><w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:pPr><w:outlineLvl w:val="1"/></w:pPr><w:rPr><w:b/><w:sz w:val="27"/></w:rPr></w:style><w:style w:type="paragraph" w:styleId="Heading3"><w:name w:val="heading 3"/><w:basedOn w:val="Normal"/><w:pPr><w:outlineLvl w:val="2"/></w:pPr><w:rPr><w:b/></w:rPr></w:style><w:style w:type="paragraph" w:styleId="Caption"><w:name w:val="caption"/><w:rPr><w:i/><w:sz w:val="22"/></w:rPr></w:style></w:styles>'''
content='<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/><Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/><Override PartName="/word/header1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.header+xml"/><Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/></Types>'
rootrels=f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="{R}/officeDocument" Target="word/document.xml"/></Relationships>'
docrels=f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rIdStyles" Type="{R}/styles" Target="styles.xml"/><Relationship Id="rIdSettings" Type="{R}/settings" Target="settings.xml"/><Relationship Id="rIdHeader" Type="{R}/header" Target="header1.xml"/><Relationship Id="rIdFooter" Type="{R}/footer" Target="footer1.xml"/>'+''.join(rels)+'</Relationships>'
with zipfile.ZipFile(OUTPUT,'w',zipfile.ZIP_DEFLATED) as z:
 for name,data in {'[Content_Types].xml':content,'_rels/.rels':rootrels,'word/document.xml':document,'word/styles.xml':styles,'word/_rels/document.xml.rels':docrels,'word/settings.xml':f'<w:settings xmlns:w="{W}"><w:updateFields w:val="true"/></w:settings>','word/header1.xml':f'<w:hdr xmlns:w="{W}">'+para('Dự án phát hiện biển báo giao thông Việt Nam')+'</w:hdr>','word/footer1.xml':f'<w:ftr xmlns:w="{W}"><w:p><w:pPr><w:jc w:val="center"/></w:pPr>'+fld(' PAGE ','1')+'</w:p></w:ftr>'}.items(): z.writestr(name,data)
 for name,path in pics: z.write(path,'word/media/'+name)
print('Created',OUTPUT,'with',len(pics),'figures')
