import json, time
from pathlib import Path
import torch
from ultralytics import YOLO
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from train_fasterrcnn import TrafficDataset, evaluate

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'experiments/comparison_v2_test'

def main():
    if OUT.exists(): raise SystemExit('Comparison directory exists; avoid overwriting previous evaluation.')
    OUT.mkdir(parents=True)
    data=TrafficDataset('test'); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    yolo=YOLO(str(ROOT/'experiments/Y1_v2_yolov8s_640-2/weights/best.pt'))
    detections=[]
    for i,im in enumerate(data.images,1):
        result=yolo.predict(source=str(ROOT/'datasets/vn_signs_split_v2_reviewed/images/test'/im['file_name']),imgsz=640,conf=.001,iou=.7,max_det=100,device=0 if device.type=='cuda' else 'cpu',verbose=False)[0]
        for box,cls,score in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.cls.cpu().tolist(),result.boxes.conf.cpu().tolist()):
            x1,y1,x2,y2=box
            if x2>x1 and y2>y1: detections.append({'image_id':im['id'],'category_id':int(cls)+1,'bbox':[x1,y1,x2-x1,y2-y1],'score':score})
        if i%50==0: print(f'YOLO predictions: {i}/{len(data)}',flush=True)
    (OUT/'yolo_predictions.json').write_text(json.dumps(detections),encoding='utf8')
    del yolo
    if device.type=='cuda': torch.cuda.empty_cache()
    ckpt=torch.load(ROOT/'experiments/F1_fasterrcnn_v2/best.pt',map_location='cpu',weights_only=False)
    model=fasterrcnn_resnet50_fpn(weights=None,weights_backbone=None,box_score_thresh=.001,box_detections_per_img=100,min_size=800,max_size=1333)
    model.roi_heads.box_predictor=FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features,8)
    model.load_state_dict(ckpt['model']); model.to(device)
    (OUT/'settings.json').write_text(json.dumps({'split':'test','images':len(data),'yolo':{'checkpoint':'Y1_v2_yolov8s_640-2/weights/best.pt','imgsz':640,'confidence':.001,'nms_iou':.7,'max_detections':100},'faster_rcnn':{'checkpoint':'F1_fasterrcnn_v2/best.pt','epoch':ckpt['epoch'],'min_size':800,'max_size':1333,'confidence':.001,'nms_iou':.5,'max_detections':100}},indent=2),encoding='utf8')
    print('Running Faster R-CNN test inference...',flush=True)
    evaluate(model,data,device,2,0,OUT/'fasterrcnn_predictions.json')
    print('Predictions completed',flush=True)
if __name__=='__main__': main()
