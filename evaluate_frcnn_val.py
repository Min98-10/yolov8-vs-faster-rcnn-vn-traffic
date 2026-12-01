import json,pathlib,torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from train_fasterrcnn import TrafficDataset,evaluate
r=pathlib.Path('.'); out=r/'experiments/compare_yolo_frcnn_val'; out.mkdir(parents=True,exist_ok=True)
ck=torch.load(r/'experiments/F1_fasterrcnn_v2/best.pt',map_location='cpu',weights_only=False); model=fasterrcnn_resnet50_fpn(weights=None,weights_backbone=None,box_score_thresh=.001,box_detections_per_img=100,min_size=800,max_size=1333); model.roi_heads.box_predictor=FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features,8); model.load_state_dict(ck['model']); model.cuda(); print('Best checkpoint epoch:',ck['epoch'],flush=True); evaluate(model,TrafficDataset('val'),torch.device('cuda'),2,0,out/'fasterrcnn_predictions.json')
