"""Evaluate COCO bbox predictions with pycocotools; use val for development."""
import argparse, json, math
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations',required=True,type=Path)
    parser.add_argument('--predictions',required=True,type=Path)
    parser.add_argument('--output',type=Path,default=Path('coco_metrics.json'))
    args=parser.parse_args()
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:
        raise SystemExit('Missing pycocotools. Install with: python -m pip install pycocotools')
    predictions=json.loads(args.predictions.read_text(encoding='utf-8'))
    if not isinstance(predictions,list) or not predictions:
        raise SystemExit('Predictions must be a nonempty COCO JSON list.')
    gt=COCO(); gt.dataset=json.loads(args.annotations.read_text(encoding='utf-8')); gt.dataset.setdefault('info', {}); gt.createIndex(); image_ids=set(gt.getImgIds()); category_ids=set(gt.getCatIds())
    for index,p in enumerate(predictions):
        box=p.get('bbox'); score=p.get('score')
        if p.get('image_id') not in image_ids or p.get('category_id') not in category_ids or not isinstance(box,list) or len(box)!=4 or any(not isinstance(v,(int,float)) or not math.isfinite(v) for v in box) or box[2]<=0 or box[3]<=0 or not isinstance(score,(int,float)) or not math.isfinite(score) or not 0<=score<=1:
            raise SystemExit(f'Invalid prediction at index {index}: {p}')
    result=gt.loadRes(predictions); evaluator=COCOeval(gt,result,'bbox'); evaluator.evaluate(); evaluator.accumulate(); evaluator.summarize()
    names=['AP50_95','AP50','AP75','AP_small','AP_medium','AP_large','AR_1','AR_10','AR_100','AR_small','AR_medium','AR_large']
    metrics={name:(float(value) if value>=0 else None) for name,value in zip(names,evaluator.stats)}
    # COCOeval precision axes are IoU, recall, category, area, max detections.
    all_area = evaluator.params.areaRngLbl.index('all')
    max_detections = evaluator.params.maxDets.index(100)
    precision = evaluator.eval['precision'][:, :, :, all_area, max_detections]
    per_class = {}
    for index, category_id in enumerate(evaluator.params.catIds):
        values = precision[:, :, index]
        valid = values[values >= 0]
        per_class[int(category_id)] = {
            'name': gt.cats[category_id]['name'],
            'AP50_95': float(valid.mean()) if valid.size else None,
        }
    payload={'annotations':str(args.annotations),'predictions':str(args.predictions),'metrics':metrics,'per_class':per_class,'iou_thresholds':'0.50:0.05:0.95','max_detections':[1,10,100]}
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(payload,indent=2),encoding='utf-8')
    print('Metrics saved:',args.output)
if __name__=='__main__': main()
