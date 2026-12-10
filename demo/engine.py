import csv, gc, os, shutil, subprocess, time
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
NAMES = ['Cấm ngược chiều', 'Cấm dừng đỗ', 'Cấm rẽ', 'Giới hạn tốc độ', 'Cấm còn lại', 'Nguy hiểm', 'Hiệu lệnh']
MODELS = {
 'YOLOv8s 640': ('yolo', ROOT/'experiments/Y1_v2_yolov8s_640-2/weights/best.pt', 640),
 'YOLOv8s 1280': ('yolo', Path(os.environ.get('YOLO1280_CHECKPOINT', str(ROOT/'checkpoints/yolov8s_1280_best.pt'))), 1280),
 'Faster R-CNN': ('frcnn', ROOT/'experiments/F1_fasterrcnn_v2/best.pt', 800),
}
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
class Detector:
 def __init__(self, name):
  self.kind, path, self.size = MODELS[name]
  if not path.is_file(): raise FileNotFoundError(f'Chưa có checkpoint: {path}')
  if self.kind == 'yolo':
   from ultralytics import YOLO
   self.model = YOLO(str(path))
   if len(self.model.names) != 7: raise ValueError('Checkpoint YOLO phải có đúng 7 lớp.')
  else:
   from torchvision.models.detection import fasterrcnn_resnet50_fpn
   from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
   self.model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, box_score_thresh=.001, box_detections_per_img=100, min_size=800, max_size=1333)
   self.model.roi_heads.box_predictor = FastRCNNPredictor(self.model.roi_heads.box_predictor.cls_score.in_features, 8)
   ckpt = torch.load(path, map_location='cpu', weights_only=False)
   self.model.load_state_dict(ckpt['model']); del ckpt
   self.model.to(DEVICE).eval()
 def predict(self, frame, confidence, iou):
  if DEVICE == 'cuda': torch.cuda.synchronize()
  start = time.perf_counter()
  with torch.inference_mode():
   if self.kind == 'yolo':
    result = self.model.predict(frame, imgsz=self.size, conf=confidence, iou=iou, max_det=100, device=DEVICE, verbose=False)[0]
    arr = result.boxes.data.cpu().numpy()
    rows = [(int(c),float(s),*[float(v) for v in (x1,y1,x2,y2)]) for x1,y1,x2,y2,s,c in arr]
   else:
    from torchvision.transforms.functional import to_tensor
    self.model.roi_heads.nms_thresh = iou
    tensor = to_tensor(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).to(DEVICE)
    result = self.model([tensor])[0]
    boxes=result['boxes'].cpu().numpy(); scores=result['scores'].cpu().numpy(); labels=result['labels'].cpu().numpy()
    rows=[(int(c)-1,float(s),*[float(v) for v in box]) for box,s,c in zip(boxes,scores,labels) if s>=confidence and 1<=c<=7]
  if DEVICE == 'cuda': torch.cuda.synchronize()
  return rows, time.perf_counter()-start
 def close(self):
  del self.model; gc.collect()
  if DEVICE == 'cuda': torch.cuda.empty_cache()

def draw(frame, rows):
 im=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)); d=ImageDraw.Draw(im)
 try: font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',max(16,im.width//75))
 except OSError: font=ImageFont.load_default()
 for c,s,x1,y1,x2,y2 in rows:
  d.rectangle((x1,y1,x2,y2),outline='#00e5a8',width=max(2,im.width//500))
  label=f'{NAMES[c]} {s:.2f}'; box=d.textbbox((x1,y1),label,font=font); h=box[3]-box[1]+6; y=max(0,y1-h)
  d.rectangle((x1,y,x1+box[2]-box[0]+8,y+h),fill='#003b35'); d.text((x1+4,y),label,font=font,fill='white')
 return cv2.cvtColor(np.array(im),cv2.COLOR_RGB2BGR)

def ffmpeg_path():
 path=os.environ.get('FFMPEG_PATH') or shutil.which('ffmpeg')
 if path: return path
 try:
  import imageio_ffmpeg
  return imageio_ffmpeg.get_ffmpeg_exe()
 except ImportError: return None

def run(job, path, is_video, selected, conf, iou, outdir):
 results=[]
 for name in selected:
  if job['cancel']: break
  job.update(message=f'Đang tải {name}', model=name)
  model=Detector(name)
  try:
   cap=cv2.VideoCapture(str(path)) if is_video else None
   if is_video:
    if not cap.isOpened(): raise ValueError('Không đọc được video hoặc codec đầu vào.')
    fps=cap.get(cv2.CAP_PROP_FPS); total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps<=0 or w<=0 or h<=0: raise ValueError('Video thiếu FPS hoặc kích thước hợp lệ.')
    ff=ffmpeg_path()
    if not ff: raise RuntimeError('Không tìm thấy FFmpeg. Cài FFmpeg hoặc gói imageio-ffmpeg để xuất H.264 MP4.')
   else:
    raw=np.fromfile(str(path),dtype=np.uint8); frame=cv2.imdecode(raw,cv2.IMREAD_COLOR)
    if frame is None: raise ValueError('Không đọc được ảnh.')
    total=1; fps=1
   # One untimed warmup on the same input, then reopen video for a fair frame sequence.
   if is_video:
    ok,first=cap.read()
    if not ok: raise ValueError('Video không có frame đọc được.')
   else: first=frame
   model.predict(first,conf,iou)
   if is_video: cap.release(); cap=cv2.VideoCapture(str(path))
   index=selected.index(name); prefix=f'model_{index}'
   proc=None
   if is_video:
    # yuv420p requires even dimensions; yuv444p preserves odd sizes but browser support varies.
    pix='yuv420p' if w%2==0 and h%2==0 else 'yuv444p'
    proc=subprocess.Popen([ff,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w}x{h}','-r',str(fps),'-i','-','-an','-c:v','libx264','-pix_fmt',pix,'-movflags','+faststart',str(outdir/(prefix+'.mp4'))],stdin=subprocess.PIPE,stderr=subprocess.PIPE)
   start=time.perf_counter(); infer=0; count=0; n=0; confidence_sum=0; last_preview=0; details=[]
   try:
    with (outdir/(prefix+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
     writer=csv.writer(f); writer.writerow(['frame_index','timestamp_seconds','class','confidence','x1','y1','x2','y2'])
     while not job['cancel']:
      if is_video:
       ok,frame=cap.read()
       if not ok: break
      elif n: break
      rows,t=model.predict(frame,conf,iou); infer+=t; count+=len(rows)
      for c,s,*box in rows:
       writer.writerow([n,round(n/fps,6),NAMES[c],round(s,6),*[round(x,2) for x in box]])
       confidence_sum+=s
       if not is_video: details.append({'class':NAMES[c],'confidence':s,'box':box})
      annotated=draw(frame,rows)
      if is_video:
       proc.stdin.write(annotated.tobytes())
       if time.monotonic()-last_preview >= .75:
        small=annotated if annotated.shape[1]<=960 else cv2.resize(annotated,(960,round(annotated.shape[0]*960/annotated.shape[1])))
        ok,jpeg=cv2.imencode('.jpg',small,[cv2.IMWRITE_JPEG_QUALITY,75])
        if ok:
         (outdir/'preview.tmp').write_bytes(jpeg.tobytes()); os.replace(outdir/'preview.tmp',outdir/'preview.jpg'); job['preview']=True
        last_preview=time.monotonic()
      else: cv2.imencode('.png',annotated)[1].tofile(str(outdir/(prefix+'.png')))
      n+=1; elapsed=time.perf_counter()-start
      job.update(frame=n,total=total,progress=min(1,n/total) if total else 0,actual_fps=n/elapsed,eta=(total-n)*elapsed/n if total else None,message=f'Đang xử lý {name}')
   finally:
    if cap: cap.release()
    if proc:
     proc.stdin.close(); err=proc.stderr.read().decode(errors='replace'); code=proc.wait()
     if code: raise RuntimeError(f'Lỗi mã hóa FFmpeg: {err[-500:]}')
   elapsed=time.perf_counter()-start
   results.append(dict(model=name,frames=n,detections=count,inference_seconds=round(infer,4),inference_fps=round(n/infer,2) if infer else 0,wall_seconds=round(elapsed,3),mean_confidence=confidence_sum/count if count else None,details=details,output=prefix+('.mp4' if is_video else '.png'),csv=prefix+'.csv',partial=job['cancel']))
   job['results']=results
  finally: model.close()
 job.update(state='cancelled' if job['cancel'] else 'done', message='Đã dừng an toàn' if job['cancel'] else 'Hoàn tất')
