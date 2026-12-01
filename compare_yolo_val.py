import json, pathlib
import torch
from ultralytics import YOLO
from train_fasterrcnn import TrafficDataset
ROOT=pathlib.Path(__file__).resolve().parent; OUT=ROOT/'experiments/compare_yolo_640_1280_val'; OUT.mkdir(parents=True,exist_ok=True)
data=TrafficDataset('val')
for name,size,weight in [('yolo640',640,'experiments/Y1_v2_yolov8s_640-2/weights/best.pt'),('yolo1280',1280,'experiments/Y2_v2_yolov8s_1280/weights/best.pt')]:
 model=YOLO(str(ROOT/weight)); pred=[]
 for i,im in enumerate(data.images,1):
  r=model.predict(source=str(ROOT/'datasets/vn_signs_split_v2_reviewed/images/val'/im['file_name']),imgsz=size,conf=.001,iou=.7,max_det=100,device=0,verbose=False)[0]
  for b,c,s in zip(r.boxes.xyxy.cpu().tolist(),r.boxes.cls.cpu().tolist(),r.boxes.conf.cpu().tolist()):
   x,y,X,Y=b
   if X>x and Y>y: pred.append({'image_id':im['id'],'category_id':int(c)+1,'bbox':[x,y,X-x,Y-y],'score':s})
  if i%100==0: print(name,i,'/',len(data),flush=True)
 (OUT/f'{name}_predictions.json').write_text(json.dumps(pred),encoding='utf8'); del model; torch.cuda.empty_cache()
if __name__=='__main__': pass
