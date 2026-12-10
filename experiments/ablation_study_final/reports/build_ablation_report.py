"""Generate UTF-8 Markdown, DOCX and PDF from the verified ablation artifacts."""
from pathlib import Path
import csv,datetime,html,json,math,textwrap,zipfile
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib import font_manager

HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; REPO=ROOT.parents[1]
def readcsv(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def pct(x):return f'{float(x)*100:.2f}%'.replace('.',',')
def num(x):return f'{float(x):.2f}'.replace('.',',')
metrics=json.loads((ROOT/'metrics/ablation_summary.json').read_text(encoding='utf8')); m={x['input_size']:x for x in metrics['models']};p=metrics['pair'];classes=readcsv(ROOT/'metrics/per_class_ap.csv');fps=readcsv(ROOT/'metrics/fp_error_categories.csv'); sizes=readcsv(ROOT/'metrics/error_analysis_by_size.csv'); checks=json.loads((ROOT/'metrics/validation_checks.json').read_text(encoding='utf8'));provenance=json.loads((ROOT/'metadata/checkpoint_provenance.json').read_text(encoding='utf8'));assert checks['passed'] and len(classes)==7 and p['N']==980

# Each object is a heading, paragraph, table or figure, shared by all three outputs.
content=[]
def H(x):content.append(('h',x))
def P(x):content.append(('p',x))
def T(title,headers,rows):content.append(('table',{'title':title,'headers':headers,'rows':rows}))
def F(path,caption):
 f=ROOT/path
 if not f.is_file():raise FileNotFoundError(f)
 content.append(('figure',{'path':f,'caption':caption,'relative':path}))

H('Tóm tắt')
P('Nghiên cứu đối chiếu hai cấu hình YOLOv8s với kích thước đầu vào 640 và 1280 trên cùng tập test V2 reviewed. COCOeval cho mAP@0,50:0,95 lần lượt 29,97% và 45,50%; AP nhỏ lần lượt 22,97% và 40,81%. Tại confidence 0,25 và IoU ghép 0,50, cấu hình 1280 phát hiện đúng thêm ròng 169 trong 980 biển nhỏ. Kết quả mô tả một cặp lượt huấn luyện, chưa chứng minh quan hệ nhân quả độc lập với phần cứng, quá trình tiếp tục huấn luyện và các khác biệt khác.')
P('Từ khóa: biển báo giao thông Việt Nam; YOLOv8s; ablation; vật thể nhỏ; COCOeval.')

H('1. Mục tiêu Ablation Study')
P('Mục tiêu là đo sự khác biệt về độ chính xác phát hiện và chi phí suy luận khi sử dụng đầu vào 640 hoặc 1280 pixel, chú trọng các biển báo có diện tích nhỏ trong ảnh gốc. Hai checkpoint được đánh giá lại theo cùng tập test, cùng nhãn, cùng công cụ và cùng máy benchmark. Nguồn số liệu chính: metrics/ablation_summary.json, metrics/per_class_ap.csv và benchmarks/benchmark_summary.csv.')
H('2. Giả thuyết nghiên cứu')
P('Giả thuyết H1: ảnh đầu vào lớn hơn có thể giữ lại nhiều chi tiết hơn của biển ở xa, từ đó cải thiện phát hiện biển nhỏ. H2: cấu hình lớn hơn cần nhiều phép tính và thời gian hơn. Đây là giả thuyết có điều kiện, không khẳng định mọi lớp đều được cải thiện hoặc độ phân giải là nguyên nhân duy nhất của khác biệt quan sát.')
P('Khi resize một ảnh về đầu vào nhỏ, biển rất nhỏ có thể chỉ còn ít pixel; sau các tầng giảm kích thước đặc trưng, thông tin hình dạng và vị trí có thể bị suy giảm. Tăng kích thước ảnh có thể giúp duy trì chi tiết qua feature map, nhưng cũng làm tăng số phần tử cần xử lý. Chi phí thực tế phụ thuộc cách resize, padding, kiến trúc và phần cứng [1, 2].')

H('3. Thiết lập thực nghiệm')
T('Bảng 1. Cấu hình được ghi trong checkpoint.', ['Thành phần','YOLO 640','YOLO 1280'],[
 ['Đầu vào','640','1280'],['Số lớp / tham số','7 / 11.138.309','7 / 11.138.309'],['Batch / seed','4 / 42','4 / 42'],['Optimizer / lr0','AdamW / 0,000909','AdamW / 0,000909'],['Momentum / weight decay','0,9 / 0,0005','0,9 / 0,0005'],['AMP / patience / NBS','Bật / 20 / 64','Bật / 20 / 64'],['Fliplr / mosaic / scale','0 / 1 / 0,5','0 / 1 / 0,5'],['Workers ghi trong checkpoint','4','2'],['Checkpoint tốt nhất','Khớp chỉ số epoch 90','Checkpoint epoch 83']])
P('Hai checkpoint khai báo cùng V2, batch, seed và các tham số nêu trên; khác kích thước, workers và môi trường huấn luyện. Checkpoint 640 đã loại metadata epoch; đối chiếu chỉ số lưu trong file với CSV cho thấy khớp epoch 90, nhưng không loại trừ hoàn toàn ảnh hưởng do từng có hai tiến trình dùng chung thư mục. Checkpoint 1280 ghi epoch 83. SHA-256 và đường dẫn được lưu trong metadata/checkpoint_provenance.json.')
P('Prediction test được xuất với confidence tối thiểu 0,001, NMS IoU 0,70, max_det 100 và batch 1, trên cùng GPU RTX 3060. AP tính bằng COCOeval với 10 ngưỡng IoU 0,50–0,95 và 101 mức recall; không dùng confidence 0,25 để tính AP. Phân tích lỗi dùng confidence ≥ 0,25 và IoU ghép ≥ 0,50; IoU ghép khác với ngưỡng NMS [3].')

H('4. Dataset và phân bố đối tượng')
T('Bảng 2. Split V2 reviewed đã kiểm tra.', ['Tập','Số ảnh','Số box'],[['Train','3.573','8.521'],['Validation','441','1.017'],['Test','455','1.211']])
P('Bộ dữ liệu có bảy nhóm lớp. Kiểm tra hiện có không phát hiện street_id giao nhau giữa các tập; test có 980 box nhỏ theo diện tích bbox. Validation được dùng cho lựa chọn checkpoint. Test từng được xem và đánh giá trong dự án, vì vậy không còn là tập hoàn toàn chưa quan sát. Nguồn: annotations/*.json và metrics/validation_checks.json.')
F('figures/class_distribution.png','Hình 1. Phân bố ground truth và biển nhỏ theo nhóm lớp trên test.')

H('5. Phương pháp xác định biển nhỏ')
P('Diện tích A được tính từ bbox gốc theo A = w × h, với w và h tính bằng pixel trước resize. Phân tích ghép dùng nhỏ: A < 1.024; vừa: 1.024 ≤ A < 9.216; lớn: A ≥ 9.216 pixel². Pycocotools COCOeval dùng khoảng diện tích với điều kiện bao gồm biên ở cả hai đầu; vì vậy cần lưu ý trường hợp đúng biên khi đối chiếu AP theo kích thước. AP_small là diện tích dưới đường precision–recall trung bình theo giao thức COCO, không phải recall nhỏ tại một confidence cố định [3].')

H('6. Kết quả định lượng tổng thể')
T('Bảng 3. Kết quả test; chênh lệch AP là điểm phần trăm.', ['Chỉ số','640','1280','Chênh lệch'],[[label,pct(m[640][key]),pct(m[1280][key]),num((m[1280][key]-m[640][key])*100)+' đpt'] for label,key in [('mAP@0,50','AP50'),('mAP@0,75','AP75'),('mAP@0,50:0,95','AP5095'),('AP nhỏ','AP_small'),('AP vừa','AP_medium'),('AP lớn','AP_large')]])
P('AP nhỏ tăng 17,84 điểm phần trăm trong cặp kết quả này. Các giá trị là đánh giá trên test đã từng được xem; không dùng chúng để chọn lại checkpoint hay threshold. Khác biệt giữa COCOeval và metric Ultralytics trong log có thể xuất phát từ pipeline và quy trình tính khác nhau; chúng không được xem là cùng một phép đo.')
F('figures/accuracy_metrics_comparison.png','Hình 2. So sánh mAP@0,50 trên cùng tập test.')

H('7. Phân tích AP từng lớp')
T('Bảng 4. AP50:95 theo lớp trên test.', ['Nhóm biển','GT','GT nhỏ','640','1280','Δ đpt'],[[x['Class Name'],x['GT Count'],x['Small GT Count'],pct(x['AP5095_640']),pct(x['AP5095_1280']),num(x['Delta_AP5095_pp'])] for x in classes])
P('Theo AP50:95, mức tăng lớn nhất thuộc Giới hạn tốc độ (+20,00 điểm phần trăm); mức tăng nhỏ nhất thuộc Nguy hiểm (+7,36 điểm phần trăm). Cả bảy nhóm đều tăng theo chỉ số này. Tuy nhiên, AP_large của nhóm Nguy hiểm giảm khoảng 4,26 điểm phần trăm; mẫu lớp Cấm rẽ chỉ có 46 GT, trong đó 35 biển nhỏ, nên mức ước lượng theo lớp dễ dao động. Không suy từ một chỉ số để khẳng định mọi điều kiện đều cải thiện.')
F('figures/per_class_ap_small_comparison.png','Hình 3. AP nhỏ theo lớp; AP không xác định được giữ trống trong bảng nguồn.')

H('8. Phân tích TP, FP, FN')
T('Bảng 5. Phân tích ngưỡng cố định.', ['Chỉ số','640','1280'],[[label,str(m[640][key]) if key in ('TP','FP','FN') else pct(m[640][key]),str(m[1280][key]) if key in ('TP','FP','FN') else pct(m[1280][key])] for label,key in [('TP','TP'),('FP','FP'),('FN','FN'),('Precision','precision'),('Recall','recall'),('F1','F1')]])
P('Dự đoán được xét theo confidence giảm dần, ghép một–một với GT cùng lớp chưa ghép có IoU lớn nhất; hòa IoU ưu tiên ID GT nhỏ hơn. TP + FN = 1.211 cho mỗi mô hình. Precision = TP/(TP + FP), Recall = TP/(TP + FN), F1 = 2TP/(2TP + FP + FN). Dự đoán trùng sau khi GT đã ghép được tính là FP.')
T('Bảng 6. Các nhóm false positive theo quy tắc phân tích hiện có.', ['Nhóm FP','640','1280'],[[label,next(x['FP'] for x in fps if x['model']=='640' and x['category']==key),next(x['FP'] for x in fps if x['model']=='1280' and x['category']==key)] for label,key in [('Nhầm lớp','wrong_class'),('Sai vị trí','localization'),('Trùng lặp','duplicate'),('Nền','background'),('Khác chưa ghép','other_unmatched')]])
P('Các nhóm FP loại trừ nhau theo thứ tự ưu tiên của scripts/error_analysis.py và matcher gốc; một FP nhầm lớp hoặc sai vị trí vẫn có thể liên quan đến một FN. Số FP nền tăng từ 36 lên 56 ở cấu hình 1280; đây là kết quả bất lợi cần được kiểm tra thêm trên ảnh, không tự suy diễn nguyên nhân.')

H('9. Đối chiếu từng biển nhỏ theo cặp')
T('Bảng 7. Kết quả của 980 GT nhỏ.', ['Nhóm','Diễn giải','Số GT'],[['A','Cả hai phát hiện đúng',str(p['A'])],['B','Chỉ 640 phát hiện đúng',str(p['B'])],['C','Chỉ 1280 phát hiện đúng',str(p['C'])],['D','Cả hai chưa phát hiện đúng',str(p['D'])]])
P('Số phát hiện đúng thêm ròng của 1280 là C − B = 212 − 43 = 169 box. Recall nhỏ tăng từ 428/980 = 43,67% lên 597/980 = 60,92%, tức 17,24 điểm phần trăm; số bỏ sót giảm từ 552 xuống 383. Kiểm định McNemar chính xác theo đối tượng cho p ≈ 5,06 × 10⁻²⁸, nhưng giả định độc lập có thể vi phạm vì nhiều biển cùng ảnh hoặc street_id. Bootstrap theo ảnh với 2.000 mẫu, seed 42 cho khoảng 95% xấp xỉ [14,19; 20,30] điểm phần trăm; cách này chưa xử lý phụ thuộc giữa các ảnh cùng street_id.')
F('figures/small_objects_pairwise_comparison.png','Hình 4. Bốn nhóm kết quả ghép theo cùng GT nhỏ.')

H('10. Phân tích định tính')
P('Các ảnh được chọn tự động cân bằng theo bốn nhóm: cả hai đúng, chỉ 640 đúng, chỉ 1280 đúng và cả hai bỏ sót. Các khung được vẽ theo cùng ảnh gốc; khung vàng chỉ vùng được chọn, tiêu đề nêu trạng thái ghép. Ví dụ dưới đây minh họa một trường hợp chỉ 1280 phát hiện đúng, không đại diện cho toàn bộ test. Chưa có nhãn gốc xác nhận các điều kiện che khuất, ánh sáng yếu hay khoảng cách; không gán nguyên nhân từ ảnh một cách tự động.')
F('visual_examples/only_1280/3266_027_crop.jpg','Hình 5. Ví dụ crop: YOLO 1280 ghép đúng GT được chọn, YOLO 640 chưa ghép đúng; đây là một minh họa đơn lẻ.')

H('11. Benchmark tốc độ')
P('Benchmark dùng Intel Core i5-14400F, NVIDIA RTX 3060 12 GB, Windows, Python 3.13.13, PyTorch 2.11.0+cu128 và Ultralytics 8.4.220. Hai model chạy tuần tự, FP32, batch 1, cùng 455 ảnh test, ba lượt; có 30 lượt warm-up cho mỗi model trong từng lượt. Đo end-to-end bao gồm đọc ảnh từ đĩa và model.predict, đồng bộ CUDA; không gồm tải model, vẽ hoặc lưu kết quả. Inference latency là thành phần do Ultralytics profile. Nguồn: benchmarks/benchmark_environment.json và benchmark_summary.csv.')
T('Bảng 8. Độ trễ và bộ nhớ trên cùng RTX 3060.', ['Chỉ số','640','1280'],[['Inference mean / median / P95 (ms)',f"{num(m[640]['inference_ms_mean'])} / {num(m[640]['inference_ms_median'])} / {num(m[640]['inference_ms_p95'])}",f"{num(m[1280]['inference_ms_mean'])} / {num(m[1280]['inference_ms_median'])} / {num(m[1280]['inference_ms_p95'])}"],['End-to-end mean (ms)',num(m[640]['end_to_end_ms_mean']),num(m[1280]['end_to_end_ms_mean'])],['Inference FPS',num(m[640]['inference_fps']),num(m[1280]['inference_fps'])],['End-to-end FPS',num(m[640]['end_to_end_fps']),num(m[1280]['end_to_end_fps'])],['Peak PyTorch allocated (MiB)',num(m[640]['peak_allocated_bytes']/2**20),num(m[1280]['peak_allocated_bytes']/2**20)],['GFLOPs ước tính ảnh vuông',num(m[640]['GFLOPs']),num(m[1280]['GFLOPs'])]])
P('Peak allocated là bộ nhớ cấp phát do PyTorch ghi nhận, không phải tổng VRAM tiến trình/GPU. GFLOPs được ước tính bởi Ultralytics get_flops cho đầu vào vuông; ảnh benchmark có thể được xử lý theo hình chữ nhật nên chi phí thực tế có thể khác. Kích thước checkpoint không so sánh trực tiếp vì bản 1280 còn optimizer.')
F('figures/small_ap_speed_tradeoff.png','Hình 6. Đánh đổi AP nhỏ và end-to-end FPS trên cùng máy.')

H('12. Đánh đổi giữa độ chính xác và tốc độ')
P('So với 640, cấu hình 1280 tăng AP nhỏ 17,84 điểm phần trăm, tăng inference latency trung bình khoảng 53,69% và giảm end-to-end FPS khoảng 19,04%. Số biển nhỏ phát hiện đúng tăng ròng 169, nhưng 43 trường hợp chỉ 640 phát hiện đúng và 340 trường hợp cả hai đều chưa đạt. Lựa chọn phụ thuộc yêu cầu độ trễ và độ chính xác; kết quả không chứng minh 1280 vượt trội trong mọi bối cảnh.')

H('13. Giới hạn thực nghiệm')
P('Hai cấu hình đã được huấn luyện trên phần cứng khác nhau; YOLO 1280 được tiếp tục từ Windows sang Google Colab T4 và runtime từng gián đoạn. Nhóm cung cấp thông tin có bản vá tương thích AdamW khi resume; mã vá và tác động cụ thể chưa được xác minh độc lập từ artifact hiện có. Cần lưu bản vá và log Colab để kiểm chứng trước khi đưa ra kết luận mạnh hơn.')
P('Hai tiến trình từng dùng chung thư mục YOLO 640, tạo nguy cơ trộn log hoặc ghi đè artifact. Kiểm tra 100 dòng epoch, 20 checkpoint định kỳ và chỉ số best khớp epoch 90 giúp tăng mức tin cậy nhưng không chứng minh tuyệt đối không xảy ra ghi chồng. Chỉ sử dụng các artifact đã được kiểm tra tính nhất quán, đồng thời công bố bất định về nguồn gốc này.')
P('Workers, hệ điều hành, GPU và quá trình resume không hoàn toàn giống nhau; do đó không thể quy toàn bộ chênh lệch cho kích thước ảnh. Mỗi cấu hình chỉ có một seed, chưa có phân bố giữa nhiều lượt huấn luyện. Tập test từng được xem; benchmark chỉ trên một GPU. Dự đoán đã qua NMS và giới hạn max_det=100, không đủ để tái dựng mọi thí nghiệm NMS khác. Định nghĩa diện tích box là cách đo tuyệt đối trên ảnh gốc và không mô tả đầy đủ mức độ khó, che khuất hay chất lượng ảnh.')

H('14. Kết luận')
P('Trên tập test đã khảo sát, YOLOv8s 1280 đạt mAP@0,50:0,95 và AP nhỏ cao hơn YOLOv8s 640; phép ghép theo cặp cho thấy tăng ròng 169 GT nhỏ phát hiện đúng. Kết quả đi kèm độ trễ và bộ nhớ cấp phát cao hơn trên RTX 3060. Đây là bằng chứng quan sát cho hai lượt cụ thể; để đánh giá tác động của độ phân giải chặt chẽ hơn cần các lượt huấn luyện độc lập, nhiều seed, cùng môi trường và tập đánh giá chưa được dùng để lựa chọn cấu hình.')

H('Tài liệu tham khảo')
P('[1] J. Redmon, S. Divvala, R. Girshick và A. Farhadi. You Only Look Once: Unified, Real-Time Object Detection. CVPR, 2016. https://arxiv.org/abs/1506.02640. Bài YOLO gốc, không phải bài riêng của YOLOv8.')
P('[2] Ultralytics. Explore Ultralytics YOLOv8. https://docs.ultralytics.com/models/yolov8/. Truy cập ngày 11/12/2026.')
P('[3] T.-Y. Lin và cộng sự. Microsoft COCO: Common Objects in Context. ECCV, 2014. https://arxiv.org/abs/1405.0312. Công cụ: https://github.com/cocodataset/cocoapi.')
P('[4] F. C. Akyon, S. O. Altınuç và A. Temizel. Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection. ICIP, 2022. https://arxiv.org/abs/2202.06934. Tài liệu tham khảo về phát hiện vật thể nhỏ; nghiên cứu này không áp dụng SAHI trong bảng ablation.')

def markdown():
 lines=['# ĐẠI HỌC CÔNG NGHỆ – ĐẠI HỌC QUỐC GIA HÀ NỘI','', '# BÁO CÁO ABLATION STUDY','', '**Đề tài:** Phát hiện biển báo giao thông Việt Nam  ','**Môn học:** Học Sâu (Deep Learning)  ','**Giảng viên:** Nguyễn Việt Hà  ','**Thành viên:** 24022411 – Phạm Văn Minh; 24022249 – Hoàng Tuấn Anh','', '---','']
 for typ,obj in content:
  if typ=='h':lines+=['## '+obj,'']
  elif typ=='p':lines+=[obj,'']
  elif typ=='figure':lines += [f"![{obj['caption']}](../{obj['relative']})",'',obj['caption'],'']
  else:
   lines += ['**'+obj['title']+'**','', '| '+' | '.join(obj['headers'])+' |','| '+' | '.join(['---']*len(obj['headers']))+' |']
   for row in obj['rows']:lines+=['| '+' | '.join(str(x) for x in row)+' |']
   lines+=['']
 (HERE/'ABLATION_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

def docx():
 from xml.sax.saxutils import escape
 ns='http://schemas.openxmlformats.org/wordprocessingml/2006/main';body=[];images=[];relationships=[]
 def para(text,style=None,bold=False,center=False,spacing=True):
  prop=(f'<w:pStyle w:val="{style}"/>' if style else '')+('<w:jc w:val="center"/>' if center else '<w:jc w:val="both"/>')+('<w:keepNext/>' if style=='Heading1' else '')
  return '<w:p><w:pPr>'+prop+'</w:pPr><w:r>'+('<w:rPr><w:b/></w:rPr>' if bold else '')+'<w:t xml:space="preserve">'+escape(str(text))+'</w:t></w:r></w:p>'
 body += [para('ĐẠI HỌC CÔNG NGHỆ – ĐẠI HỌC QUỐC GIA HÀ NỘI',bold=True,center=True),para('MÔN HỌC: HỌC SÂU (DEEP LEARNING)',bold=True,center=True),para(''),para('BÁO CÁO ABLATION STUDY',style='Title',center=True),para('PHÁT HIỆN BIỂN BÁO GIAO THÔNG VIỆT NAM',bold=True,center=True),para(''),para('Giảng viên: Nguyễn Việt Hà',center=True),para('Thành viên: 24022411 – Phạm Văn Minh',center=True),para('Thành viên: 24022249 – Hoàng Tuấn Anh',center=True),para('Ngày: 11/12/2026',center=True),'<w:p><w:r><w:br w:type="page"/></w:r></w:p>']
 for typ,obj in content:
  if typ=='h':body.append(para(obj,style='Heading1'))
  elif typ=='p':body.append(para(obj))
  elif typ=='table':
   body.append(para(obj['title'],bold=True,center=True));cols=len(obj['headers']);width=int(9000/cols);table='<w:tbl><w:tblPr><w:tblW w:w="9000" w:type="dxa"/><w:tblLayout w:type="fixed"/><w:tblBorders><w:top w:val="single" w:sz="4"/><w:left w:val="single" w:sz="4"/><w:bottom w:val="single" w:sz="4"/><w:right w:val="single" w:sz="4"/><w:insideH w:val="single" w:sz="4"/><w:insideV w:val="single" w:sz="4"/></w:tblBorders></w:tblPr><w:tblGrid>'+''.join(f'<w:gridCol w:w="{width}"/>' for _ in range(cols))+'</w:tblGrid>'
   for i,row in enumerate([obj['headers']]+obj['rows']):
    table+='<w:tr><w:trPr><w:cantSplit/>'+('<w:tblHeader/>' if i==0 else '')+'</w:trPr>'
    for v in row:table+='<w:tc><w:tcPr><w:tcW w:w="'+str(width)+'" w:type="dxa"/>'+('<w:shd w:fill="D9EAF7"/>' if i==0 else '')+'</w:tcPr>'+para(v,bold=i==0,center=True)+'</w:tc>'
    table+='</w:tr>'
   body.append(table+'</w:tbl>')
  else:
   from PIL import Image
   file=obj['path'];idx=len(images)+1;ext=file.suffix.lower().lstrip('.');ext='jpeg' if ext in ('jpg','jpeg') else ext;images.append((file,ext));relationships.append(f'<Relationship Id="rId{idx+2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/image{idx}.{ext}"/>')
   with Image.open(file) as im:wi,he=im.size
   width=5700000;height=round(width*he/wi)
   if height>4600000:height=4600000;width=round(height*wi/he)
   body.append(f'<w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:drawing><wp:inline xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"><wp:extent cx="{width}" cy="{height}"/><wp:docPr id="{idx}" name="Hinh {idx}"/><a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr><pic:cNvPr id="{idx}" name="image{idx}"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" r:embed="rId{idx+2}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{width}" cy="{height}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>');body.append(para(obj['caption'],center=True))
 body.append('<w:sectPr><w:footerReference xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" w:type="default" r:id="rId2"/><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1417" w:right="1417" w:bottom="1417" w:left="1417" w:header="708" w:footer="708" w:gutter="0"/></w:sectPr>')
 document=f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="{ns}"><w:body>'+''.join(body)+'</w:body></w:document>'
 styles=f'''<?xml version="1.0" encoding="UTF-8"?><w:styles xmlns:w="{ns}"><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:eastAsia="Times New Roman"/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="90" w:line="310" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults><w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style><w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="200" w:after="100"/><w:outlineLvl w:val="0"/></w:pPr><w:rPr><w:b/><w:color w:val="23537A"/><w:sz w:val="28"/></w:rPr></w:style><w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:rPr><w:b/><w:sz w:val="36"/></w:rPr></w:style></w:styles>'''
 rels='<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>'+''.join(relationships)+'</Relationships>'
 types='<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/><Default Extension="jpeg" ContentType="image/jpeg"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/><Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/></Types>'
 footer=f'<w:ftr xmlns:w="{ns}"><w:p><w:pPr><w:jc w:val="center"/></w:pPr><w:r><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:instrText>PAGE</w:instrText></w:r><w:r><w:fldChar w:fldCharType="end"/></w:r></w:p></w:ftr>'
 with zipfile.ZipFile(HERE/'ABLATION_REPORT.docx','w',zipfile.ZIP_DEFLATED) as z:
  z.writestr('[Content_Types].xml',types);z.writestr('_rels/.rels','<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>');z.writestr('word/document.xml',document);z.writestr('word/styles.xml',styles);z.writestr('word/footer1.xml',footer);z.writestr('word/_rels/document.xml.rels',rels)
  for i,(p,ext) in enumerate(images,1):z.write(p,f'word/media/image{i}.{ext}')

def pdf():
 # A4; text and pictures remain vector/raster respectively, DejaVu Sans supports Vietnamese.
 from matplotlib.textpath import TextToPath
 from matplotlib.font_manager import FontProperties
 plt.rcParams['font.family']='DejaVu Sans';pages=PdfPages(HERE/'ABLATION_REPORT.pdf');fig=None;ax=None;y=0;page=0;preview=ROOT/'logs/report_preview';preview.mkdir(parents=True,exist_ok=True)
 def save_page():
  pages.savefig(fig);fig.savefig(preview/f'page_{page:02d}.png',dpi=90);plt.close(fig)
 text_measure=TextToPath();fontprop=FontProperties(family='DejaVu Sans',size=10.3);line_width_pt=.8*8.27*72
 def tw(text):return text_measure.get_text_width_height_descent(text,fontprop,False)[0]
 def paragraph_lines(text):
  result=[];line=''
  for word in str(text).split():
   candidate=(line+' '+word).strip()
   if line and tw(candidate)>line_width_pt:result.append(line);line=word
   else:line=candidate
  if line:result.append(line)
  return result
 def new():
  nonlocal fig,ax,y,page
  if fig is not None:save_page()
  fig=plt.figure(figsize=(8.27,11.69));ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off');page+=1;y=.94
  if page>1:ax.text(.5,.035,str(page),ha='center',fontsize=9)
 def ensure(h):
  nonlocal y
  if y-h<.065:new()
 def lines(text,width):return textwrap.wrap(str(text),width=width,break_long_words=True,break_on_hyphens=False) or ['']
 new()
 for text,yy,size,weight in [('ĐẠI HỌC CÔNG NGHỆ – ĐẠI HỌC QUỐC GIA HÀ NỘI',.84,13,'bold'),('MÔN HỌC: HỌC SÂU (DEEP LEARNING)',.79,12,'bold'),('BÁO CÁO ABLATION STUDY',.67,20,'bold'),('PHÁT HIỆN BIỂN BÁO GIAO THÔNG VIỆT NAM',.62,14,'bold'),('Giảng viên: Nguyễn Việt Hà',.49,12,'normal'),('24022411 – Phạm Văn Minh',.44,12,'normal'),('24022249 – Hoàng Tuấn Anh',.40,12,'normal'),('Ngày 11/12/2026',.31,11,'normal')]:ax.text(.5,yy,text,ha='center',fontsize=size,fontweight=weight)
 new()
 for typ,obj in content:
  if typ=='h':
   ensure(.14);ax.text(.10,y,obj,fontsize=13,fontweight='bold',color='#23537a',va='top');y-=.033
  elif typ=='p':
   ls=paragraph_lines(obj);height=.0175*len(ls)+.012;ensure(min(height,.1))
   for index,line in enumerate(ls):
    ensure(.022);words=line.split();word_width=sum(tw(w) for w in words);spare=line_width_pt-word_width
    if index<len(ls)-1 and len(words)>1 and 0<=spare<line_width_pt*.5:
     x=.10;gap=spare/(len(words)-1)
     for word in words:ax.text(x,y,word,fontsize=10.3,va='top');x+=(tw(word)+gap)/(8.27*72)
    else:ax.text(.10,y,line,fontsize=10.3,va='top')
    y-=.0175
   y-=.01
  elif typ=='table':
   title=lines(obj['title'],80);cols=len(obj['headers']);allrows=[obj['headers']]+obj['rows']
   full_height=.019*len(title)+sum(max(len(lines(str(v),max(9,int(80/cols)))) for v in row)*.016+.012 for row in allrows)+.015
   ensure(min(full_height,.82))
   for line in title:ax.text(.5,y,line,fontsize=10,fontweight='bold',ha='center',va='top');y-=.019
   width=0.80/cols
   for ix,row in enumerate(allrows):
    wrapped=[lines(str(v),max(9,int(80/cols))) for v in row];height=max(len(x) for x in wrapped)*.016+.012;ensure(height+.02)
    if ix==0:ax.add_patch(plt.Rectangle((.10,y-height),.80,height,color='#d9eaf7',transform=ax.transAxes,zorder=0))
    for j,cell in enumerate(wrapped):
     ax.add_patch(plt.Rectangle((.10+j*width,y-height),width,height,fill=False,edgecolor='#777777',linewidth=.4,transform=ax.transAxes))
     for k,line in enumerate(cell):ax.text(.10+j*width+.004,y-.006-k*.016,line,fontsize=8.2,fontweight='bold' if ix==0 else 'normal',va='top')
    y-=height
   y-=.015
  else:
   from PIL import Image
   with Image.open(obj['path']) as im:w,h=im.size
   height=min(.32,.80*(8.27/11.69)*h/w);cap=lines(obj['caption'],95);ensure(height+.02*len(cap)+.03)
   a=fig.add_axes([.10,y-height,.80,height]);a.imshow(plt.imread(obj['path']));a.axis('off');y-=height+.007
   for line in cap:ax.text(.5,y,line,fontsize=9,ha='center',va='top');y-=.015
   y-=.012
 save_page();pages.close()

if __name__=='__main__':
 HERE.mkdir(parents=True,exist_ok=True);markdown();docx();pdf();print('Created Markdown, DOCX and PDF in',HERE)
