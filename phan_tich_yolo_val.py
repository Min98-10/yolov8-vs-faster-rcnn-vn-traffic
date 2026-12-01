import json,pathlib,time,statistics,collections,random
import torch,numpy as np
from PIL import Image,ImageDraw
from ultralytics import YOLO
root=pathlib.Path('.'); out=root/'experiments/compare_yolo_640_1280_val'; base=root/'datasets/vn_signs_split_v2_reviewed'; d=json.loads((base/'annotations/val.json').read_text(encoding='utf8')); images={im['id']:im for im in d['images']}; paths=[base/'images/val'/im['file_name'] for im in sorted(d['images'],key=lambda x:x['id'])[:50]]; stats={}
for name,size,weight in [('yolo640',640,'experiments/Y1_v2_yolov8s_640-2/weights/best.pt'),('yolo1280',1280,'experiments/Y2_v2_yolov8s_1280/weights/best.pt')]:
 model=YOLO(weight)
 def run(p):
  with Image.open(p) as im: a=np.array(im.convert('RGB'))
  result=model.predict(a[:,:,::-1].copy(),imgsz=size,conf=.001,iou=.7,max_det=100,device=0,verbose=False)[0]; _=result.boxes.data.cpu()
 for p in paths[:10]: run(p)
 times=[]
 for p in paths:
  torch.cuda.synchronize(); start=time.perf_counter(); run(p); torch.cuda.synchronize(); times.append(time.perf_counter()-start)
 stats[name]={'mean_ms':statistics.mean(times)*1000,'median_ms':statistics.median(times)*1000,'fps':len(times)/sum(times),'images':len(times),'warmup':10}; print(name,stats[name],flush=True); del model; torch.cuda.empty_cache()
stats['method']='batch 1, 50 validation images, 10 warmup, disk decode through CPU output, no drawing or save, CUDA synchronize'; stats['gpu']=torch.cuda.get_device_name(0); (out/'speed.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
preds={}
for name in ('yolo640','yolo1280'):
 groups=collections.defaultdict(list)
 for p in json.loads((out/f'{name}_predictions.json').read_text(encoding='utf8')):
  if p['score']>=.25: groups[p['image_id']].append(p)
 preds[name]=groups
def iou(a,b):
 x,y,w,h=a; X,Y,W,H=b; z=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y)); return z/(w*h+W*H-z) if z else 0
candidates=[]
for a in d['annotations']:
 if a['bbox'][2]*a['bbox'][3]>=1024: continue
 hits={name:any(p['category_id']==a['category_id'] and iou(a['bbox'],p['bbox'])>=.5 for p in preds[name][a['image_id']]) for name in preds}
 if hits['yolo1280'] and not hits['yolo640']: candidates.append(a)
random.Random(42).shuffle(candidates); selected=[]; seen=set()
for a in candidates:
 if a['image_id'] not in seen: selected.append(a); seen.add(a['image_id'])
 if len(selected)==20: break
folder=out/'bien_nho_1280_phat_hien_them'; folder.mkdir(exist_ok=True); manifest=[]
for n,a in enumerate(selected,1):
 im=images[a['image_id']]; image=Image.open(base/'images/val'/im['file_name']).convert('RGB'); x,y,w,h=a['bbox']; pad=75; x0=max(0,int(x-pad)); y0=max(0,int(y-pad)); crop=image.crop((x0,y0,min(image.width,int(x+w+pad)),min(image.height,int(y+h+pad)))); draw=ImageDraw.Draw(crop); draw.rectangle((x-x0,y-y0,x+w-x0,y+h-y0),outline='red',width=2)
 p=max((p for p in preds['yolo1280'][a['image_id']] if p['category_id']==a['category_id']),key=lambda p:iou(a['bbox'],p['bbox'])); X,Y,W,H=p['bbox']; draw.rectangle((X-x0,Y-y0,X+W-x0,Y+H-y0),outline='lime',width=2); crop=crop.resize((crop.width*3,crop.height*3)); filename=f'{n:02}_{im["id"]}.jpg'; crop.save(folder/filename,quality=90); manifest.append({'image':im['file_name'],'annotation_id':a['id'],'category_id':a['category_id'],'crop':filename,'confidence':p['score'],'iou':iou(a['bbox'],p['bbox'])})
(folder/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8'); print('Examples',len(selected),'candidates',len(candidates),flush=True)
