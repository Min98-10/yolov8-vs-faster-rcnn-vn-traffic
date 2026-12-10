"""Generate notebooks with standard-library JSON; no notebook runtime needed."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
def md(text): return {'cell_type':'markdown','metadata':{},'source':text.splitlines(True)}
def code(text): return {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':text.splitlines(True)}
common=[md('# Huấn luyện trên Colab Free\nChọn Runtime → Change runtime type → GPU. Chạy mỗi lần một notebook/model. Colab Free không bảo đảm T4 hoặc thời gian chạy liên tục.'),code('''from google.colab import drive
drive.mount('/content/drive')

# Sửa theo vị trí bạn đã tải lên Drive.
PACKAGE_ZIP = '/content/drive/MyDrive/vn_traffic/colab_training.zip'
DATASET_SOURCE = '/content/vn_signs_split_v2_reviewed.zip'  # ZIP đã có trong /content
DRIVE_OUTPUT = '/content/drive/MyDrive/vn_traffic/experiments'
SOURCE_MODE = 'zip'  # 'zip' hoặc 'github'; GitHub dùng để tải source tham khảo
GITHUB_URL = 'https://github.com/Min98-10/vn-traffic-sign-detection.git'
'''),code('''from pathlib import Path
import zipfile, subprocess, sys
package_zip=Path(PACKAGE_ZIP)
assert package_zip.is_file(), f'Không thấy gói: {package_zip}'
dest=Path('/content/traffic_package'); dest.mkdir(exist_ok=True)
with zipfile.ZipFile(package_zip) as z:
    for item in z.infolist():
        if not (dest/item.filename).resolve().is_relative_to(dest.resolve()): raise ValueError('Unsafe ZIP path')
    z.extractall(dest)
PACKAGE=dest/'colab_training'
assert (PACKAGE/'requirements-colab.txt').is_file(), PACKAGE
if SOURCE_MODE == 'github':
    repo=Path('/content/vn-traffic-sign-detection')
    if not repo.exists(): subprocess.run(['git','clone',GITHUB_URL,str(repo)],check=True)
    subprocess.run(['git','-C',str(repo),'rev-parse','HEAD'],check=True)
elif SOURCE_MODE != 'zip': raise ValueError('SOURCE_MODE phải là zip hoặc github')
# Pipeline chạy source đã đóng gói để tránh lệch phiên bản GitHub.
subprocess.run([sys.executable,'-m','pip','install','-r',str(PACKAGE/'requirements-colab.txt')],check=True)
'''),code('''import torch, torchvision, ultralytics, sys, shutil
print('Python:',sys.version,'torch:',torch.__version__,'torchvision:',torchvision.__version__,'CUDA:',torch.version.cuda,'Ultralytics:',ultralytics.__version__)
if not torch.cuda.is_available(): raise RuntimeError('Chưa có GPU CUDA. Hãy chọn GPU trong Runtime.')
print('GPU:',torch.cuda.get_device_name(0), 'VRAM GiB:',round(torch.cuda.get_device_properties(0).total_memory/2**30,2))
print('Dung lượng trống GiB:',round(shutil.disk_usage('/content').free/2**30,2))
if 'T4' not in torch.cuda.get_device_name(0): print('Lưu ý: GPU hiện tại không phải T4; ghi lại khi báo cáo.')
from torchvision.ops import nms
try:
    result=nms(torch.tensor([[0.,0.,10.,10.]],device='cuda'),torch.tensor([.9],device='cuda'),.5)
    print('Torchvision CUDA NMS check:',result.cpu().tolist())
except Exception as exc: raise RuntimeError('Torch/torchvision CUDA không tương thích; kiểm tra phiên bản trước khi train') from exc
'''),code('''sys.path.insert(0,str(PACKAGE))
from prepare_data import prepare
# Dữ liệu tạm trên /content mất khi runtime kết thúc.
DATA=prepare(DATASET_SOURCE,'/content/traffic_data')
print('Dataset:',DATA)
'''),code('''def run_and_log(cmd, path):
    from pathlib import Path
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    max_log_bytes=10*1024*1024
    with path.open('a',encoding='utf8',buffering=1) as log:
        proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in proc.stdout:
            print(line,end='')
            if log.tell()+len(line.encode('utf8')) <= max_log_bytes: log.write(line)
        rc=proc.wait()
    if rc: raise subprocess.CalledProcessError(rc,cmd)
''')]
yolo=[md('## YOLOv8s: cấu hình và tiếp tục\nSao chép checkpoint chưa kết thúc và results.csv vào Drive trước. Không dùng checkpoint đã bị strip optimizer. Để trống RESUME cho lượt mới.'),code('''from pathlib import Path
RUN_NAME='ablation_yolo1280'
IMG_SIZE=1280 # 640 hoặc 1280
BATCH=4
WORKERS=2
EPOCHS=100
RESUME='/content/drive/MyDrive/vn_traffic/experiments/ablation_yolo1280/weights/last_resume.pt'
OUT=Path(DRIVE_OUTPUT)/RUN_NAME
LOCAL=Path('/content/traffic_runs')/RUN_NAME
cmd=[sys.executable,'-u',str(PACKAGE/'train_yolo_colab.py'),'--data',str(DATA/'data.yaml'),'--out',str(OUT),'--local',str(LOCAL),'--imgsz',str(IMG_SIZE),'--batch',str(BATCH),'--workers',str(WORKERS),'--epochs',str(EPOCHS)]
if RESUME: cmd += ['--resume',RESUME]
if RESUME:
    import hashlib
    checkpoint=Path(RESUME)
    assert checkpoint.is_file(), f'Không thấy checkpoint: {checkpoint}'
    h=hashlib.sha256()
    with checkpoint.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    print('SHA-256:',h.hexdigest())
    expected='1bbaa38751c6fb47ac7dd08252a05e611b036c1eed5a9f70440f602eac952bce'
    if h.hexdigest()!=expected: print('Lưu ý: hash khác bản epoch 22 ban đầu; nếu đã train thêm đây là bình thường. Hãy xác minh nguồn checkpoint.')
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    print('Checkpoint epoch hoàn tất:',ck.get('epoch',-1)+1,'optimizer:',ck.get('optimizer') is not None,'scaler:',ck.get('scaler') is not None)
    assert ck.get('optimizer') is not None and ck.get('scaler') is not None
    del ck
print('Command:',cmd)
'''),code('''# Bắt đầu train. Chỉ chạy cell này một lần; checkpoint được sao chép sau mỗi epoch.
run_and_log(cmd,OUT/'console.log')
'''),md('## Đánh giá validation COCO và AP_small sau khi train xong'),code('''subprocess.run([sys.executable,'-u',str(PACKAGE/'evaluate_yolo.py'),'--data',str(DATA),'--weights',str(OUT/'weights/best.pt'),'--out',str(OUT/'coco_validation'),'--imgsz',str(IMG_SIZE)],check=True)
''')]
frcnn=[md('## Faster R-CNN: cấu hình và tiếp tục\nMặc định giữ FP32 như baseline gốc. Để trống RESUME cho lượt mới. Khi chuyển checkpoint Windows, sao chép metrics.jsonl cũ vào Drive để lưu lịch sử; checkpoint chỉ tải từ nguồn tin cậy.'),code('''from pathlib import Path
RUN_NAME='frcnn_v2'
BATCH=2
WORKERS=2
EPOCHS=20
AMP=False # bật sẽ thay đổi precision so với baseline cũ; ghi rõ trong báo cáo
RESUME='' # ví dụ /content/drive/MyDrive/vn_traffic/experiments/frcnn_v2/last.pt
OUT=Path(DRIVE_OUTPUT)/RUN_NAME
cmd=[sys.executable,'-u',str(PACKAGE/'train_frcnn_colab.py'),'--data',str(DATA),'--out',str(OUT),'--batch',str(BATCH),'--workers',str(WORKERS),'--epochs',str(EPOCHS)]
if AMP: cmd += ['--amp']
if RESUME: cmd += ['--resume',RESUME]
print('Command:',cmd)
'''),code('''# Bắt đầu train. Chỉ chạy một lần; checkpoint được lưu lên Drive sau mỗi epoch.
run_and_log(cmd,OUT/'console.log')
''')]
for name,cells in [('train_yolov8.ipynb',common+yolo),('train_faster_rcnn.ipynb',common+frcnn)]:
    nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},'accelerator':'GPU','colab':{'provenance':[]}},'nbformat':4,'nbformat_minor':4}
    (HERE/name).write_text(json.dumps(nb,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
