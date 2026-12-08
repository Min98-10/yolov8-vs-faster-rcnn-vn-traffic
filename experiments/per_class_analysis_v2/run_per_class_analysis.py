"""Compute validation-v2 per-class AP from existing COCO predictions.

Uses the same precision tensor extraction as phan_tich_theo_lop.py but points only
to validation v2 and additionally performs strict cross-checks. No inference.
Run from any directory: python experiments/per_class_analysis_v2/run_per_class_analysis.py
"""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import math
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
GT = ROOT / 'datasets/vn_signs_split_v2_reviewed/annotations/val.json'
MODELS = {
    'yolo640': ('experiments/compare_yolo_640_1280_val/yolo640_predictions.json', 'ket_qua_v2/yolo640_val_metrics.json'),
    'yolo1280': ('experiments/compare_yolo_640_1280_val/yolo1280_predictions.json', 'ket_qua_v2/yolo1280_val_metrics.json'),
    'fasterrcnn': ('experiments/compare_yolo_frcnn_val/fasterrcnn_predictions.json', 'ket_qua_v2/fasterrcnn_val_metrics.json'),
}
TOL = 1e-12

def read_json(path):
    if not path.is_file(): raise FileNotFoundError(f'Required input missing: {path}')
    return json.loads(path.read_text(encoding='utf-8-sig'))

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def mean_valid(values):
    valid=values[values > -1]
    return float(np.mean(valid)) if valid.size else None

def validate_ground_truth(data):
    images=data['images']; anns=data['annotations']; cats=data['categories']
    image_ids=[x['id'] for x in images]; ann_ids=[x['id'] for x in anns]; cat_ids=sorted(c['id'] for c in cats)
    if len(images)!=441 or len(anns)!=1017 or cat_ids!=list(range(1,8)):
        raise ValueError('Expected 441 images, 1017 annotations, category IDs 1–7.')
    if len(set(image_ids))!=len(images) or len(set(ann_ids))!=len(anns): raise ValueError('Duplicate image/annotation IDs')
    if any(a['image_id'] not in set(image_ids) or a['category_id'] not in cat_ids for a in anns): raise ValueError('Invalid GT references')
    counts=Counter(a['category_id'] for a in anns)
    if any(counts[c]==0 for c in cat_ids): raise ValueError('At least one class has no ground truth')
    return set(image_ids), cat_ids, counts

def validate_predictions(model,pred,ids,cats):
    if not isinstance(pred,list) or not pred: raise ValueError(f'{model}: prediction list missing/empty')
    for i,p in enumerate(pred):
        b=p.get('bbox'); score=p.get('score')
        if p.get('image_id') not in ids or p.get('category_id') not in cats or not isinstance(b,list) or len(b)!=4 or any(not isinstance(x,(int,float)) or not math.isfinite(x) for x in b) or b[2]<=0 or b[3]<=0 or not isinstance(score,(int,float)) or not math.isfinite(score) or not 0<=score<=1:
            raise ValueError(f'{model}: invalid prediction index {i}: {p}')
    return {'predictions':len(pred),'image_ids_with_predictions':len({p['image_id'] for p in pred}),'images_with_no_predictions':len(ids-{p['image_id'] for p in pred}),'lowest_score':min(p['score'] for p in pred),'confidence_filter_applied':False}

def evaluate(data,pred,cats,ids):
    # Same precision tensor calculation as phan_tich_theo_lop.py; val inputs only.
    gt=COCO(); gt.dataset=dict(data); gt.dataset.setdefault('info',{}); gt.createIndex()
    ev=COCOeval(gt,gt.loadRes(pred),'bbox')
    ev.params.imgIds=sorted(ids); ev.params.catIds=sorted(cats)
    ev.evaluate(); ev.accumulate(); ev.summarize()
    assert np.allclose(ev.params.iouThrs,np.linspace(.5,.95,10),atol=1e-12)
    assert np.allclose(ev.params.recThrs,np.linspace(0,1,101),atol=1e-12)
    assert ev.params.maxDets==[1,10,100]
    area=ev.params.areaRngLbl.index('all'); maxdet=ev.params.maxDets.index(100)
    p=ev.eval['precision']; iou50=int(np.flatnonzero(np.isclose(ev.params.iouThrs,.5))[0])
    per={}
    for i,c in enumerate(ev.params.catIds):
        per[c]={'AP50':mean_valid(p[iou50,:,i,area,maxdet]),'AP50_95':mean_valid(p[:,:,i,area,maxdet])}
    overall={'AP50':float(ev.stats[1]),'AP50_95':float(ev.stats[0])}
    return per,overall

def save_csv(path,rows,metric):
    keys=['category_id','class_name','ground_truth_count','yolo640','yolo1280','fasterrcnn','delta_1280_minus_640','delta_1280_minus_fasterrcnn']
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rows:
            a=r['models']; w.writerow({'category_id':r['id'],'class_name':r['name'],'ground_truth_count':r['ground_truth_count'],'yolo640':a['yolo640'][metric],'yolo1280':a['yolo1280'][metric],'fasterrcnn':a['fasterrcnn'][metric],'delta_1280_minus_640':a['yolo1280'][metric]-a['yolo640'][metric],'delta_1280_minus_fasterrcnn':a['yolo1280'][metric]-a['fasterrcnn'][metric]})

def plot_bars(path,rows,metric,models,title):
    x=np.arange(len(rows)); width=.8/len(models); colors={'yolo640':'#4c78a8','yolo1280':'#f58518','fasterrcnn':'#54a24b'}; labels={'yolo640':'YOLOv8s 640','yolo1280':'YOLOv8s 1280','fasterrcnn':'Faster R-CNN'}
    fig,ax=plt.subplots(figsize=(12,5.8))
    for i,m in enumerate(models): ax.bar(x+(i-(len(models)-1)/2)*width,[r['models'][m][metric]*100 for r in rows],width,label=labels[m],color=colors[m])
    ax.set_xticks(x,[r['name'] for r in rows],rotation=25,ha='right'); ax.set_ylabel('AP (%)'); ax.set_ylim(0,100); ax.set_title(title); ax.grid(axis='y',alpha=.25); ax.legend(); fig.tight_layout();fig.savefig(path,dpi=160);plt.close(fig)

def main():
    data=read_json(GT); ids,cats,counts=validate_ground_truth(data); catnames={c['id']:c['name'] for c in data['categories']}
    rows=[{'id':c,'name':catnames[c],'ground_truth_count':counts[c],'models':{}} for c in cats]
    checks={}; raw_overall={}; input_meta={'ground_truth':{'path':str(GT.relative_to(ROOT)),'sha256':sha256(GT),'images':len(ids),'annotations':len(data['annotations'])}}
    for model,(predpath,oldpath) in MODELS.items():
        p=ROOT/predpath; old=ROOT/oldpath; predictions=read_json(p); metadata=validate_predictions(model,predictions,ids,cats); per,overall=evaluate(data,predictions,cats,ids); reference=read_json(old)['metrics']; raw_overall[model]=overall
        for row in rows: row['models'][model]=per[row['id']]
        checks[model]={}
        for metric in ('AP50','AP50_95'):
            class_mean=float(np.mean([per[c][metric] for c in cats])); target=float(reference[metric]); evvalue=overall[metric]
            checks[model][metric]={'per_class_mean':class_mean,'cocoeval_overall':evvalue,'saved_reference':target,'mean_minus_reference':class_mean-target,'overall_minus_reference':evvalue-target,'within_tolerance':abs(class_mean-target)<=TOL and abs(evvalue-target)<=TOL}
        input_meta[model]={'predictions_path':predpath,'prediction_sha256':sha256(p),'reference_path':oldpath,'reference_sha256':sha256(old),**metadata}
    output={'dataset':'validation v2','settings':{'confidence_filter':'none; all stored predictions used','iou_thresholds':[round(float(x),2) for x in np.linspace(.5,.95,10)],'recall_threshold_count':101,'area':'all','maxDet':100},'units':'AP values and deltas are fractions 0–1; deltas are absolute AP, not relative percentage','classes':rows,'overall':raw_overall,'inputs':input_meta,'limitations':['Stored prediction JSON cannot independently establish the weights or inference settings used.','Validation was used for model selection; results are not an independent test.','Training batch and inference input/NMS settings differ between models.']}
    validation={'tolerance_absolute':TOL,'dataset_counts':{'images':len(ids),'annotations':len(data['annotations']),'classes':len(cats)},'checks':checks,'all_passed':all(v['within_tolerance'] for model in checks.values() for v in model.values())}
    OUT.mkdir(parents=True,exist_ok=True); figs=OUT/'figures';figs.mkdir(exist_ok=True)
    for m in ('AP50','AP50_95'):save_csv(OUT/('ap50_per_class.csv' if m=='AP50' else 'ap50_95_per_class.csv'),rows,m)
    (OUT/'summary.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    (OUT/'validation_checks.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    plot_bars(figs/'ap50_per_class.png',rows,'AP50',list(MODELS),'AP50 theo lớp — validation v2')
    plot_bars(figs/'ap50_95_per_class.png',rows,'AP50_95',list(MODELS),'AP50:95 theo lớp — validation v2')
    plot_bars(figs/'yolo_resolution_comparison.png',rows,'AP50_95',['yolo640','yolo1280'],'YOLO 640 và 1280 — AP50:95')
    plot_bars(figs/'yolo_frcnn_comparison.png',rows,'AP50_95',['yolo1280','fasterrcnn'],'YOLO 1280 và Faster R-CNN — AP50:95')
    print('VALIDATION_CHECKS_ALL_PASSED:',validation['all_passed'])
    if not validation['all_passed']: print('WARNING: reference mismatch; inspect validation_checks.json',file=sys.stderr)
if __name__=='__main__': main()
