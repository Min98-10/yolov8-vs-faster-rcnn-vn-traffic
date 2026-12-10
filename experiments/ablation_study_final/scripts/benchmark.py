"""Same GPU/FP32, batch 1, all test images, 3 alternating rounds, with sync."""
from pathlib import Path
import csv,json,platform,time,gc,os
import cv2,numpy as np,psutil,torch,ultralytics
from ultralytics import YOLO
from evaluation import ROOT,OUT,DATA,WEIGHTS
def cpu_name():
 try:
  import winreg
  with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:return winreg.QueryValueEx(key,'ProcessorNameString')[0]
 except OSError:return platform.processor()
def main():
 gt=json.loads((DATA/'annotations/test.json').read_text(encoding='utf8'));images=sorted(gt['images'],key=lambda x:x['id']);raw=[];gpu=torch.cuda.is_available()
 if not gpu:raise SystemExit('CUDA unavailable')
 env={'cpu':cpu_name(),'gpu':torch.cuda.get_device_name(0),'vram_bytes':torch.cuda.get_device_properties(0).total_memory,'ram_bytes':psutil.virtual_memory().total,'os':platform.platform(),'python':platform.python_version(),'torch':str(torch.__version__),'cuda':torch.version.cuda,'ultralytics':ultralytics.__version__,'batch':1,'precision':'FP32','warmup_per_model_per_round':30,'images_per_round':len(images),'rounds':3,'conf':.001,'nms_iou':.7,'max_det':100,'end_to_end':'cv2.imread + model.predict wall clock + CUDA synchronize; model load, visualization and output writes excluded','component_timing':'Ultralytics result.speed profiling in ms; GPU synchronized by profiler; wall clock includes API overhead','peak_memory':'PyTorch CUDA max allocated/reserved includes model and inference allocations; per round after model loaded'}
 (OUT/'benchmarks/benchmark_environment.json').write_text(json.dumps(env,indent=2),encoding='utf8');peaks={s:[] for s in [640,1280]};params={}
 for rep in range(3):
  for s in ([640,1280] if rep%2==0 else [1280,640]):
   m=YOLO(str(WEIGHTS[s]));params[s]=sum(p.numel() for p in m.model.parameters())
   first=cv2.imread(str(DATA/'images/test'/images[0]['file_name']));assert first is not None
   for _ in range(30):m.predict(first,imgsz=s,conf=.001,iou=.7,max_det=100,device=0,verbose=False)
   torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
   for i,im in enumerate(images,1):
    start=time.perf_counter();frame=cv2.imread(str(DATA/'images/test'/im['file_name']));
    if frame is None:raise RuntimeError('Cannot read '+im['file_name'])
    result=m.predict(frame,imgsz=s,conf=.001,iou=.7,max_det=100,device=0,verbose=False)[0];torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
    raw.append({'model':s,'round':rep+1,'image_id':im['id'],'preprocess_ms':result.speed['preprocess'],'inference_ms':result.speed['inference'],'postprocess_ms':result.speed['postprocess'],'end_to_end_ms':elapsed})
    if i%100==0:print('BENCH',s,'round',rep+1,i,'/',len(images),flush=True)
   peaks[s].append({'allocated':torch.cuda.max_memory_allocated(),'reserved':torch.cuda.max_memory_reserved()});del m;gc.collect();torch.cuda.empty_cache()
 with (OUT/'benchmarks/benchmark_raw.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
 summary=[]
 for s in [640,1280]:
  r=[x for x in raw if x['model']==s];o={'model':s,'N':len(r),'parameters':params[s],'checkpoint_bytes':WEIGHTS[s].stat().st_size,'peak_allocated_bytes':max(x['allocated'] for x in peaks[s]),'peak_reserved_bytes':max(x['reserved'] for x in peaks[s])}
  for key in ['preprocess_ms','inference_ms','postprocess_ms','end_to_end_ms']:
   v=np.array([x[key] for x in r]);o.update({f'{key}_mean':float(np.mean(v)),f'{key}_median':float(np.median(v)),f'{key}_p95':float(np.percentile(v,95)),f'{key}_std':float(np.std(v))})
  o['inference_fps']=1000/o['inference_ms_mean'];o['end_to_end_fps']=1000/o['end_to_end_ms_mean'];summary.append(o)
 with (OUT/'benchmarks/benchmark_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 print('BENCHMARK_SUMMARY',json.dumps(summary),flush=True)
if __name__=='__main__':main()
