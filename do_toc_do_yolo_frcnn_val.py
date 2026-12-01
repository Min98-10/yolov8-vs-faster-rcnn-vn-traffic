import json,time,statistics,pathlib
import numpy as np,torch
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from ultralytics import YOLO
from train_fasterrcnn import TrafficDataset
root=pathlib.Path(__file__).resolve().parent; out=root/'experiments/compare_yolo_frcnn_val'; data=TrafficDataset('val'); paths=[root/'datasets/vn_signs_split_v2_reviewed/images/val'/im['file_name'] for im in data.images[:50]]
if not torch.cuda.is_available(): raise SystemExit('CUDA required')
y=YOLO(str(root/'experiments/Y2_v2_yolov8s_1280/weights/best.pt')); c=torch.load(root/'experiments/F1_fasterrcnn_v2/best.pt',map_location='cpu',weights_only=False); f=fasterrcnn_resnet50_fpn(weights=None,weights_backbone=None,box_score_thresh=.001,box_detections_per_img=100,min_size=800,max_size=1333); f.roi_heads.box_predictor=FastRCNNPredictor(f.roi_heads.box_predictor.cls_score.in_features,8); f.load_state_dict(c['model']); f.to('cuda').eval(); del c

def run(name,path):
 with Image.open(path) as im: rgb=np.array(im.convert('RGB'))
 if name=='yolo':
  pred=y.predict(rgb[:,:,::-1].copy(),imgsz=1280,conf=.001,iou=.7,max_det=100,device=0,verbose=False)[0]; _=pred.boxes.data.cpu()
 else:
  tensor=TF.to_tensor(rgb).to('cuda')
  with torch.inference_mode(): pred=f([tensor])[0]; _=pred['boxes'].cpu(); _=pred['scores'].cpu()
results={}
for name in ('yolo','fasterrcnn'):
 for p in paths[:10]: run(name,p)
 times=[]
 for p in paths:
  torch.cuda.synchronize(); start=time.perf_counter(); run(name,p); torch.cuda.synchronize(); times.append(time.perf_counter()-start)
 results[name]={'mean_ms':statistics.mean(times)*1000,'median_ms':statistics.median(times)*1000,'fps':len(times)/sum(times),'images':len(paths),'warmup':10}
 print(name,results[name],flush=True)
results['method']='batch 1; disk decode, RGB conversion, preprocessing, GPU transfer, inference, NMS and output CPU transfer; CUDA synchronized; no drawing or save; same 50 validation images; GPU shared with desktop'; results['gpu']=torch.cuda.get_device_name(0)
(out/'toc_do.json').write_text(json.dumps(results,indent=2),encoding='utf8')
