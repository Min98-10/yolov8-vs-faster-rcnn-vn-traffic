"""Generate standalone Colab notebooks for HF bootstrap and YOLO training."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def md(s):return {'cell_type':'markdown','metadata':{},'source':s.splitlines(True)}
def code(s):return {'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':s.splitlines(True)}
secret=code('''from google.colab import userdata
import os
token=userdata.get('hf_token')
if not token: raise RuntimeError('Thêm Colab Secret hf_token có quyền read/write vào repository private.')
os.environ['HF_TOKEN']=token
''')
upload=[md('# Một lần: tải checkpoint và gói lên Hugging Face\nChỉ chạy nếu repository chưa có checkpoint trong nhánh `yolo1280-v2-checkpoints`. Dataset trên nhánh main không bị ghi đè.'),secret,code('''import subprocess,sys
subprocess.run([sys.executable,'-m','pip','install','huggingface_hub>=0.30,<3'],check=True)
'''),md('## Tải 4 file từ máy tính\nTrong Files bên trái, chọn Upload to session storage. Tải `colab_training.zip`, `last_resume.pt`, `best_resume.pt`, `results.csv` vào `/content`. Các file nằm trong thư mục upload đã chuẩn bị trên Windows; không tải dataset lại.'),code('''from pathlib import Path
import zipfile,sys
PACK=Path('/content/colab_training.zip')
for f in ['colab_training.zip','last_resume.pt','best_resume.pt','results.csv']:
    if not (Path('/content')/f).is_file(): raise FileNotFoundError('/content/'+f)
dest=Path('/content/hf_package');dest.mkdir(exist_ok=True)
with zipfile.ZipFile(PACK) as z:
    for item in z.infolist():
        if not (dest/item.filename).resolve().is_relative_to(dest.resolve()): raise ValueError('Unsafe ZIP path')
    z.extractall(dest)
pkg=dest/'colab_training'
subprocess.run([sys.executable,'-u',str(pkg/'upload_initial_hf.py'),'--files','/content'],check=True)
''')]
train=[md('# Resume YOLOv8s 1280 — Hugging Face + Colab\nChạy một model tại một thời điểm. ZIP dataset phải đã có trong `/content`; dữ liệu trên Hugging Face không bị tải lại.'),secret,code('''import sys,subprocess
subprocess.run([sys.executable,'-m','pip','install','huggingface_hub>=0.30,<3'],check=True)
'''),code('''from pathlib import Path
from huggingface_hub import HfApi
import zipfile
REPO='Min98-10/vn-traffic-sign-dataset'; BRANCH='yolo1280-v2-checkpoints'; PREFIX='training/yolo1280_v2'
api=HfApi(token=token)
info=api.repo_info(REPO,repo_type='dataset',token=token)
if not info.private: raise RuntimeError('Repository phải là private')
archive=Path(api.hf_hub_download(REPO,filename=PREFIX+'/colab_training.zip',repo_type='dataset',revision=BRANCH,token=token))
dest=Path('/content/hf_package');dest.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as z:
    for item in z.infolist():
        if not (dest/item.filename).resolve().is_relative_to(dest.resolve()): raise ValueError('Unsafe ZIP path')
    z.extractall(dest)
PACKAGE=dest/'colab_training'
subprocess.run([sys.executable,'-m','pip','install','-r',str(PACKAGE/'requirements-colab.txt')],check=True)
'''),code('''import torch,torchvision,ultralytics
from torchvision.ops import nms
print('torch',torch.__version__,'torchvision',torchvision.__version__,'CUDA',torch.version.cuda,'ultralytics',ultralytics.__version__)
if not torch.cuda.is_available():raise RuntimeError('Chọn GPU CUDA trong Colab')
print('GPU',torch.cuda.get_device_name(0),'VRAM GiB',round(torch.cuda.get_device_properties(0).total_memory/2**30,2))
print('NMS:',nms(torch.tensor([[0.,0.,10.,10.]],device='cuda'),torch.tensor([.9],device='cuda'),.5).cpu().tolist())
'''),code('''sys.path.insert(0,str(PACKAGE))
from prepare_data import prepare
dataset_zip=Path('/content/vn_signs_split_v2_reviewed.zip')
if not dataset_zip.is_file():raise FileNotFoundError(dataset_zip)
DATA=prepare(dataset_zip,'/content/traffic_data')
print('Dataset v2 local:',DATA)
'''),md('## Bắt đầu hoặc tiếp tục\nScript kiểm tra checkpoint, optimizer, batch, kích thước, seed và epoch của `results.csv` trước khi train. Sau mỗi epoch, last và CSV được commit cùng nhau; best chỉ khi thay đổi. Nếu upload thất bại, training dừng và bản cục bộ vẫn nằm tại `/content/yolo1280_hf/pending`. Không reset runtime trước khi retry.'),code('''cmd=[sys.executable,'-u',str(PACKAGE/'train_yolo_hf.py'),'--data',str(DATA),'--workers','2']
subprocess.run(cmd,check=True)
'''),md('## Chỉ chạy khi upload thất bại trong phiên hiện tại\nSau khi mạng ổn định, chạy cell này để gửi checkpoint cục bộ trước khi tiếp tục training.'),code('''subprocess.run([sys.executable,'-u',str(PACKAGE/'train_yolo_hf.py'),'--sync-only'],check=True)
''')]
for name,cells in [('upload_yolo1280_hf.ipynb',upload),('train_yolo1280_hf.ipynb',train)]:
 nb={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},'accelerator':'GPU'},'nbformat':4,'nbformat_minor':4}
 (ROOT/name).write_text(json.dumps(nb,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
