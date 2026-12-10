import csv, hashlib, json, mimetypes, os, shutil, tempfile, threading, uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
import torch
from engine import DEVICE, MODELS, ROOT, ffmpeg_path, run

BASE=Path(__file__).resolve().parent
STORE=Path(tempfile.mkdtemp(prefix='traffic_demo_'))
JOBS={}; LOCK=threading.Lock(); SYNC={'state':'idle','message':'Chưa đồng bộ trong phiên này'}

def experiments():
 out={}
 for key,filename in [('YOLOv8s 640','yolo640'),('YOLOv8s 1280','yolo1280'),('Faster R-CNN','fasterrcnn')]:
  entry={}; path=ROOT/'ket_qua_v2'/f'{filename}_val_metrics.json'
  if path.exists(): entry['metrics']=json.loads(path.read_text(encoding='utf-8'))['metrics']
  if filename.startswith('yolo'):
   path=ROOT/'ket_qua_v2'/f'{filename}_results.csv'
   if path.exists():
    with path.open(encoding='utf-8-sig',newline='') as f: entry['epochs']=list(csv.DictReader(f))
  else:
   path=ROOT/'ket_qua_v2'/'fasterrcnn_metrics.jsonl'
   if path.exists(): entry['epochs']=[json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
  out[key]=entry
 return out

def checkpoint_sync():
 try:
  from huggingface_hub import hf_hub_download
  SYNC.update(state='running',message='Đang tải checkpoint từ Hugging Face…')
  with tempfile.TemporaryDirectory(prefix='traffic_hf_') as temp:
   path=Path(hf_hub_download(repo_id='Min98-10/vn-traffic-sign-dataset',repo_type='dataset',revision='yolo1280-v2-checkpoints',filename='training/yolo1280_v2/best_resume.pt',local_dir=temp))
   SYNC['message']='Đang kiểm tra checkpoint…'
   from ultralytics import YOLO
   model=YOLO(str(path))
   if model.task!='detect' or len(model.names)!=7: raise ValueError('Checkpoint không phải mô hình phát hiện 7 lớp.')
   del model
   digest=hashlib.sha256()
   with path.open('rb') as f:
    for chunk in iter(lambda:f.read(1024*1024),b''): digest.update(chunk)
   folder=ROOT/'checkpoints'/'huggingface'; folder.mkdir(parents=True,exist_ok=True)
   dest=folder/f"yolo1280_training_{digest.hexdigest()[:16]}.pt"
   if not dest.exists(): shutil.copyfile(path,dest)
   manifest={'filename':dest.name,'sha256':digest.hexdigest(),'source':'Min98-10/vn-traffic-sign-dataset@yolo1280-v2-checkpoints','status':'training'}
   MANIFEST.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
   MODELS['YOLOv8s 1280']=('yolo',dest,1280)
   SYNC.update(state='done',message='Đã kiểm tra và nạp checkpoint trung gian đang huấn luyện.',path=str(dest),sha256=digest.hexdigest(),kind='training')
 except Exception as e:
  SYNC.update(state='error',message='Không thể đồng bộ hoặc kiểm tra checkpoint: '+str(e))

class Handler(BaseHTTPRequestHandler):
 def send_data(self,data,kind='application/json; charset=utf-8',status=200):
  if isinstance(data,dict): data=json.dumps(data,ensure_ascii=False).encode()
  self.send_response(status); self.send_header('Content-Type',kind); self.send_header('Content-Length',str(len(data))); self.send_header('Cache-Control','no-store'); self.end_headers(); self.wfile.write(data)
 def send_file(self,p):
  if not p.is_file(): return self.send_data({'error':'Không tìm thấy tệp'},status=404)
  self.send_response(200); self.send_header('Content-Type',mimetypes.guess_type(str(p))[0] or 'application/octet-stream'); self.send_header('Content-Length',str(p.stat().st_size)); self.send_header('Cache-Control','no-store'); self.end_headers()
  with p.open('rb') as f: shutil.copyfileobj(f,self.wfile,1024*1024)
 def do_GET(self):
  parts=urlparse(self.path).path.strip('/').split('/')
  if parts==['']: return self.send_file(BASE/'index.html')
  if len(parts)==2 and parts[0]=='static' and parts[1] in ('app.js','style.css'): return self.send_file(BASE/parts[1])
  if parts==['status']:
   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
   total=torch.cuda.get_device_properties(0).total_memory if gpu else None
   free=torch.cuda.mem_get_info()[0] if gpu else None
   return self.send_data({'device':DEVICE,'gpu':gpu,'cuda':torch.version.cuda if gpu else None,'vram_total':total,'vram_free':free,'models':{n:{'available':p.is_file(),'path':str(p),'kind':'training' if n=='YOLOv8s 1280' and SYNC.get('kind')=='training' else ('manual' if n=='YOLOv8s 1280' else 'local')} for n,(_,p,_) in MODELS.items()},'ffmpeg':bool(ffmpeg_path()),'sync':SYNC})
  if parts==['experiments']: return self.send_data(experiments())
  if parts==['matrix']: return self.send_file(ROOT/'experiments/Y1_v2_yolov8s_640-2/confusion_matrix.png')
  if len(parts)==2 and parts[0]=='job' and parts[1] in JOBS: return self.send_data(JOBS[parts[1]])
  if len(parts)==3 and parts[0]=='file' and parts[1] in JOBS and parts[2] in ['input','preview.jpg','model_0.png','model_1.png','model_2.png','model_0.mp4','model_1.mp4','model_2.mp4','model_0.csv','model_1.csv','model_2.csv']: return self.send_file(STORE/parts[1]/parts[2])
  return self.send_data({'error':'Không tìm thấy'},status=404)
 def do_POST(self):
  parts=urlparse(self.path).path.strip('/').split('/')
  if parts==['sync']:
   with LOCK:
    if SYNC['state']=='running' or any(j['state']=='running' for j in JOBS.values()): return self.send_data({'error':'Một tác vụ đang chạy.'},status=409)
    SYNC.update(state='running',message='Đang chuẩn bị đồng bộ…'); threading.Thread(target=checkpoint_sync,daemon=True).start()
   return self.send_data({'ok':True})
  if len(parts)==2 and parts[0]=='stop' and parts[1] in JOBS:
   JOBS[parts[1]]['cancel']=True; return self.send_data({'ok':True})
  if parts!=['start']: return self.send_data({'error':'Không tìm thấy'},status=404)
  try:
   settings=json.loads(self.headers.get('X-Settings','{}')); models=settings['models']; video=settings['video']; conf=float(settings['conf']); iou=float(settings['iou'])
   if not models or len(set(models))!=len(models) or any(m not in MODELS for m in models) or not (0.01<=conf<=1 and 0.01<=iou<=1): raise ValueError('Thông số không hợp lệ.')
   if any(not MODELS[m][1].is_file() for m in models): raise ValueError('Một checkpoint chưa có sẵn.')
   if video and not ffmpeg_path(): raise ValueError('Chưa có FFmpeg. Cài bằng: python -m pip install imageio-ffmpeg, sau đó khởi động lại ứng dụng.')
   length=int(self.headers.get('Content-Length','0'))
   if length<=0: raise ValueError('Tệp rỗng.')
   with LOCK:
    if SYNC['state']=='running' or any(j['state']=='running' for j in JOBS.values()): raise ValueError('Một tác vụ đang chạy; hãy chờ hoặc dừng tác vụ đó.')
    ident=uuid.uuid4().hex; directory=STORE/ident; directory.mkdir(); job={'state':'running','cancel':False,'message':'Đang nhận tệp','results':[],'frame':0,'total':0,'progress':0}; JOBS[ident]=job
   with (directory/'input').open('wb') as f:
    remaining=length
    while remaining:
     chunk=self.rfile.read(min(1024*1024,remaining))
     if not chunk: raise ValueError('Tải tệp bị gián đoạn.')
     f.write(chunk); remaining-=len(chunk)
   def worker():
    try: run(job,directory/'input',video,models,conf,iou,directory)
    except Exception as e:
     message=f'{type(e).__name__}: {e}'
     if 'out of memory' in str(e).lower(): message='Không đủ bộ nhớ CPU/GPU. Đóng ứng dụng khác hoặc chạy trên CPU. '+message
     job.update(state='error',message=message); print(message.encode('ascii','backslashreplace').decode('ascii'),flush=True)
   threading.Thread(target=worker,daemon=True).start(); self.send_data({'id':ident})
  except Exception as e:
   if 'job' in locals(): job.update(state='error',message=str(e))
   self.send_data({'error':str(e)},status=400)
if __name__=='__main__':
 server=ThreadingHTTPServer(('127.0.0.1',8501),Handler); print('Open http://127.0.0.1:8501 - Ctrl+C to stop',flush=True)
 try: server.serve_forever()
 except KeyboardInterrupt: pass
 finally: server.server_close(); shutil.rmtree(STORE,ignore_errors=True)
