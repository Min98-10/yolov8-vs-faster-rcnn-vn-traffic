"""Run validation v2 COCO AP including AP_small; no test set, no confidence 0.25 filter."""
import argparse,json
from pathlib import Path
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--weights',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--imgsz',type=int,default=1280);a=p.parse_args()
    ground=json.loads((a.data/'annotations/val.json').read_text(encoding='utf8'));gt=COCO();gt.dataset=ground;gt.dataset.setdefault('info',{});gt.createIndex();model=YOLO(str(a.weights));pred=[]
    for im in ground['images']:
        res=model.predict(source=str(a.data/'images/val'/im['file_name']),imgsz=a.imgsz,conf=.001,iou=.7,max_det=100,device=0,verbose=False)[0]
        for b,c,s in zip(res.boxes.xyxy.cpu().tolist(),res.boxes.cls.cpu().tolist(),res.boxes.conf.cpu().tolist()):
            x,y,X,Y=b
            if X>x and Y>y: pred.append({'image_id':im['id'],'category_id':int(c)+1,'bbox':[x,y,X-x,Y-y],'score':s})
    if not pred: raise SystemExit('No predictions')
    e=COCOeval(gt,gt.loadRes(pred),'bbox');e.evaluate();e.accumulate();e.summarize()
    names=['AP50_95','AP50','AP75','AP_small','AP_medium','AP_large','AR_1','AR_10','AR_100','AR_small','AR_medium','AR_large']
    a.out.mkdir(parents=True,exist_ok=True);(a.out/'coco_val_metrics.json').write_text(json.dumps({'weights':str(a.weights),'imgsz':a.imgsz,'confidence':.001,'nms_iou':.7,'max_det':100,'metrics':dict(zip(names,[float(v) if v>=0 else None for v in e.stats]))},indent=2),encoding='utf8')
    (a.out/'val_predictions.json').write_text(json.dumps(pred),encoding='utf8')
if __name__=='__main__': main()
