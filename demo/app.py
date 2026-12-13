import csv, hashlib, json, math, mimetypes, os, re, shutil, tempfile, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
import torch
from engine import CHECKPOINTS, DEVICE, MODELS, ROOT, CLASS_KEYS, ffmpeg_path, run
from data_service import BASE as DATA_ROOT, FIGURES, GROUPS, dashboard

BASE=Path(__file__).resolve().parent
STORE=Path(tempfile.mkdtemp(prefix='traffic_demo_'))
MANIFEST=ROOT/'checkpoints'/'huggingface'/'latest.json'
JOBS={}; LOCK=threading.Lock(); SYNC={'state':'idle','message':'Sẵn sàng'}
MAX_UPLOAD=1024*1024*1024
REPO='Min98-10/vn-traffic-sign-dataset'; BRANCH='yolo1280-v2-checkpoints'; REMOTE_FILE='training/yolo1280_v2/best_resume.pt'
PROVENANCE=DATA_ROOT/'metadata'/'checkpoint_provenance.json'

def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
 return h.hexdigest()

def verify_yolo(path,size):
 from ultralytics import YOLO
 model=YOLO(str(path))
 if model.task!='detect' or len(model.names)!=7 or [model.names.get(i) for i in range(7)]!=CLASS_KEYS: raise ValueError('Checkpoint không khớp mô hình hoặc nhãn.')
 if model.model.args.get('imgsz')!=size: raise ValueError('Checkpoint không khớp kích thước đầu vào.')
 # YOLOv8s from the experiment has ~11.1M parameters and three detect heads.
 if not 10_000_000 < sum(p.numel() for p in model.model.parameters()) < 12_000_000: raise ValueError('Checkpoint không khớp kiến trúc YOLOv8s.')
 del model

def restore_checkpoint():
 try:
  if os.environ.get('YOLO1280_CHECKPOINT') or not MANIFEST.is_file(): return
  data=json.loads(MANIFEST.read_text(encoding='utf-8')); name=data['filename']
  if Path(name).name!=name: return
  candidate=MANIFEST.parent/name
  if candidate.is_file() and digest(candidate)==data['sha256']:
   verify_yolo(candidate,1280); MODELS['YOLOv8s 1280']=('yolo',candidate,1280)
 except Exception: pass

def checkpoint_sync():
 try:
  from huggingface_hub import HfApi, hf_hub_download
  api=HfApi(); info=api.get_paths_info(repo_id=REPO,paths=[REMOTE_FILE],repo_type='dataset',revision=BRANCH)
  if not info: raise ValueError('Không tìm thấy checkpoint trên Hugging Face.')
  lfs=getattr(info[0],'lfs',None); remote_hash=getattr(lfs,'sha256',None) if lfs else None
  if isinstance(lfs,dict): remote_hash=lfs.get('sha256') or lfs.get('oid')
  if remote_hash: remote_hash=remote_hash.removeprefix('sha256:')
  active=MODELS['YOLOv8s 1280'][1]
  if remote_hash and active.is_file() and digest(active)==remote_hash:
   verify_yolo(active,1280); SYNC.update(state='done',message='Checkpoint đã cập nhật.'); return
  with tempfile.TemporaryDirectory(prefix='traffic_hf_') as temp:
   path=Path(hf_hub_download(repo_id=REPO,repo_type='dataset',revision=BRANCH,filename=REMOTE_FILE,local_dir=temp))
   sha=digest(path)
   if remote_hash and sha!=remote_hash: raise ValueError('Mã kiểm tra checkpoint không khớp.')
   verify_yolo(path,1280)
   MANIFEST.parent.mkdir(parents=True,exist_ok=True)
   dest=MANIFEST.parent/f'yolo1280_{sha}.pt'
   if dest.exists() and digest(dest)!=sha: raise ValueError('Bản lưu checkpoint không khớp mã kiểm tra.')
   if not dest.exists():
    temporary=MANIFEST.parent/f'.{uuid.uuid4().hex}.tmp'; shutil.copyfile(path,temporary); os.replace(temporary,dest)
   data={'filename':dest.name,'sha256':sha,'repo':REPO,'revision':BRANCH,'remote_file':REMOTE_FILE}
   temp_manifest=MANIFEST.parent/f'.manifest_{uuid.uuid4().hex}.tmp'; temp_manifest.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8'); os.replace(temp_manifest,MANIFEST)
   MODELS['YOLOv8s 1280']=('yolo',dest,1280); SYNC.update(state='done',message='Đồng bộ thành công.')
 except Exception:
  SYNC.update(state='error',message='Đồng bộ thất bại. Kiểm tra kết nối và quyền truy cập.')

restore_checkpoint()

def model_available(name):
 kind,path,size=MODELS[name]
 if not path.is_file(): return False
 try:
  if path.parent==CHECKPOINTS:
   return digest(path)==json.loads((CHECKPOINTS/'sha256.json').read_text(encoding='utf-8'))[path.name]
  if kind=='yolo' and path.parent == MANIFEST.parent:
   saved=json.loads(MANIFEST.read_text(encoding='utf-8'))
   return saved.get('filename')==path.name and digest(path)==saved.get('sha256')
  if kind=='yolo' and path.parent != MANIFEST.parent:
   provenance=json.loads(PROVENANCE.read_text(encoding='utf-8'))[str(size)]
   # The two project defaults must match the experiment provenance exactly.
   if path == ROOT/Path(provenance['path'].replace('\\','/')):
    return digest(path)==provenance['sha256']
  return True
 except (OSError, KeyError, ValueError): return False

def tidy_jobs():
 now=time.time()
 for ident,j in list(JOBS.items()):
  if j['state']!='running' and now-j.get('ended',now)>3600:
   shutil.rmtree(STORE/ident,ignore_errors=True); JOBS.pop(ident,None)

def friendly(e):
 text=str(e).lower()
 if 'out of memory' in text: return 'Không đủ bộ nhớ. Hãy đóng ứng dụng khác và thử lại.'
 if 'ffmpeg' in text or 'mã hóa' in text: return 'Không thể xuất video. Hãy kiểm tra FFmpeg và codec H.264.'
 if isinstance(e,FileNotFoundError): return 'Không tìm thấy tệp hoặc checkpoint.'
 if isinstance(e,ValueError): return str(e)[:180]
 return 'Không thể xử lý tệp. Hãy kiểm tra dữ liệu và mô hình.'

class Handler(BaseHTTPRequestHandler):
 def send_data(self,data,kind='application/json; charset=utf-8',status=200):
  if isinstance(data,dict): data=json.dumps(data,ensure_ascii=False,allow_nan=False).encode('utf-8')
  self.send_response(status); self.send_header('Content-Type',kind); self.send_header('Content-Length',str(len(data))); self.send_header('Cache-Control','no-store'); self.send_header('X-Content-Type-Options','nosniff'); self.end_headers(); self.wfile.write(data)
 def send_file(self,p):
  if not p.is_file(): return self.send_data({'error':'Không tìm thấy tệp'},status=404)
  self.send_response(200); self.send_header('Content-Type',mimetypes.guess_type(str(p))[0] or 'application/octet-stream'); self.send_header('Content-Length',str(p.stat().st_size)); self.send_header('Cache-Control','no-store'); self.end_headers()
  with p.open('rb') as f: shutil.copyfileobj(f,self.wfile,1024*1024)
 def do_GET(self):
  parts=urlparse(self.path).path.strip('/').split('/')
  try:
   if parts==['']: return self.send_file(BASE/'index.html')
   if len(parts)==2 and parts[0]=='static' and parts[1] in ('app.js','style.css'): return self.send_file(BASE/parts[1])
   if parts==['status']:
    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    total=torch.cuda.get_device_properties(0).total_memory if gpu else None; free=torch.cuda.mem_get_info()[0] if gpu else None
    return self.send_data({'device':DEVICE,'gpu':gpu,'cuda':torch.version.cuda if gpu else None,'vram_total':total,'vram_free':free,'models':{n:{'available':model_available(n)} for n in MODELS},'ffmpeg':bool(ffmpeg_path()),'sync':SYNC})
   if parts in (['experiments'],['ablation']): return self.send_data(dashboard())
   if len(parts)==2 and parts[0]=='figure' and parts[1] in FIGURES: return self.send_file(DATA_ROOT/'figures'/FIGURES[parts[1]])
   if len(parts)==3 and parts[0]=='example' and parts[1] in GROUPS and re.fullmatch(r'[0-9]+_[0-9]+_full\.jpg',parts[2]): return self.send_file(DATA_ROOT/'visual_examples'/parts[1]/parts[2])
   if len(parts)==2 and parts[0]=='job' and parts[1] in JOBS: return self.send_data(JOBS[parts[1]])
   if len(parts)==3 and parts[0]=='file' and parts[1] in JOBS and re.fullmatch(r'preview\.jpg|model_[0-2]\.(png|mp4|csv)',parts[2]): return self.send_file(STORE/parts[1]/parts[2])
   return self.send_data({'error':'Không tìm thấy'},status=404)
  except (BrokenPipeError,ConnectionResetError): pass
  except Exception: self.send_data({'error':'Không thể đọc dữ liệu.'},status=500)
 def do_POST(self):
  parts=urlparse(self.path).path.strip('/').split('/')
  origin=self.headers.get('Origin')
  if origin and origin not in ('http://127.0.0.1:8501','http://localhost:8501'): return self.send_data({'error':'Nguồn yêu cầu không hợp lệ.'},status=403)
  if parts==['sync']:
   with LOCK:
    if SYNC['state']=='running' or any(j['state']=='running' for j in JOBS.values()): return self.send_data({'error':'Một tác vụ đang chạy.'},status=409)
    SYNC.update(state='running',message='Đang tải'); threading.Thread(target=checkpoint_sync,daemon=True).start()
   return self.send_data({'ok':True})
  if len(parts)==2 and parts[0]=='stop' and parts[1] in JOBS:
   JOBS[parts[1]]['cancel']=True; return self.send_data({'ok':True})
  if len(parts)==2 and parts[0]=='discard' and parts[1] in JOBS:
   if JOBS[parts[1]]['state']=='running': return self.send_data({'error':'Tác vụ đang chạy.'},status=409)
   shutil.rmtree(STORE/parts[1],ignore_errors=True); JOBS.pop(parts[1],None); return self.send_data({'ok':True})
  if parts!=['start']: return self.send_data({'error':'Không tìm thấy'},status=404)
  try:
   settings=json.loads(self.headers.get('X-Settings','{}')); models=settings['models']; video=settings['video']; conf=float(settings['conf']); iou=float(settings['iou']); ext=str(settings.get('ext','')).lower()
   if not isinstance(video,bool) or not isinstance(models,list) or not 1<=len(models)<=3 or any(not isinstance(m,str) for m in models) or len(set(models))!=len(models) or any(m not in MODELS for m in models) or not all(math.isfinite(x) and .01<=x<=1 for x in (conf,iou)): raise ValueError('Thông số không hợp lệ.')
   if ext not in (['mp4','avi','mov'] if video else ['jpg','jpeg','png']): raise ValueError('Định dạng tệp không được hỗ trợ.')
   if any(not model_available(m) for m in models): raise ValueError('Checkpoint không tồn tại hoặc không khớp.')
   if video and not ffmpeg_path(): raise ValueError('Chưa có FFmpeg. Xem hướng dẫn cài đặt trong README.')
   length=int(self.headers.get('Content-Length','0'))
   if not 0<length<=MAX_UPLOAD: raise ValueError('Tệp rỗng hoặc lớn hơn 1 GB.')
   with LOCK:
    tidy_jobs()
    if SYNC['state']=='running' or any(j['state']=='running' for j in JOBS.values()): raise ValueError('Một tác vụ đang chạy.')
    ident=uuid.uuid4().hex; directory=STORE/ident; directory.mkdir(); job={'state':'running','cancel':False,'message':'Đang tải','results':[],'frame':0,'total':0,'progress':0}; JOBS[ident]=job
   self.connection.settimeout(60)
   with (directory/('input.'+ext)).open('wb') as f:
    remaining=length
    while remaining:
     chunk=self.rfile.read(min(1024*1024,remaining))
     if not chunk: raise ValueError('Tải tệp bị gián đoạn.')
     f.write(chunk); remaining-=len(chunk)
   def worker():
    try: run(job,directory/('input.'+ext),video,models,conf,iou,directory)
    except Exception as e:
     job.update(state='error',message=friendly(e))
     if DEVICE=='cuda': torch.cuda.empty_cache()
    finally: job['ended']=time.time()
   threading.Thread(target=worker,daemon=True).start(); self.send_data({'id':ident})
  except Exception as e:
   if 'job' in locals(): job.update(state='error',message=friendly(e),ended=time.time())
   self.send_data({'error':friendly(e)},status=400)
if __name__=='__main__':
 server=ThreadingHTTPServer(('127.0.0.1',8501),Handler); print('Open http://127.0.0.1:8501 - Ctrl+C to stop',flush=True)
 try: server.serve_forever()
 except KeyboardInterrupt: pass
 finally: server.server_close(); shutil.rmtree(STORE,ignore_errors=True)
