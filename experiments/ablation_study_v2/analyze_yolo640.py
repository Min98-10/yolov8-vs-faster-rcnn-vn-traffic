"""Analyze the already exported 640px batch-4 validation-v2 predictions."""
from pathlib import Path
import csv,hashlib,importlib.util,json,math,sys
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'experiments/ablation_study_v2/results/yolo640_coco_validation'
GT=ROOT/'datasets/vn_signs_split_v2_reviewed/annotations/val.json'
PRED=OUT/'val_predictions.json'
WEIGHTS=ROOT/'experiments/ablation_study_v2/logs/yolo640/weights/best.pt'
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 sys.dont_write_bytecode=True
 ea=load('original_error_analysis',ROOT/'experiments/error_analysis_v2/run_error_analysis.py')
 ap=load('original_per_class',ROOT/'experiments/per_class_analysis_v2/run_per_class_analysis.py')
 gt=json.loads(GT.read_text(encoding='utf8'));pred=json.loads(PRED.read_text(encoding='utf8'))
 ids,cats,gt_counts=ap.validate_ground_truth(gt);checks=ap.validate_predictions('yolo640_batch4',pred,ids,cats);ea.validate(gt,{'yolo640_batch4':pred})
 per,overall=ap.evaluate(gt,pred,cats,ids)
 counts,rows,matches,states,class_counts,_=ea.analyse(gt,pred)
 small={c:[a for a in gt['annotations'] if a['category_id']==c and a['bbox'][2]*a['bbox'][3]<1024] for c in cats}
 for c in cats: assert class_counts[str(c)]['GT']==gt_counts[c]
 assert len(states)==1017 and sum(len(v) for v in small.values())==826
 lookup={c['id']:c['name'] for c in gt['categories']}
 with (OUT/'per_class_metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
  fields=['class_id','class_name','GT','AP50','AP50_95','TP','FP','FN','precision_conf025','recall_conf025','small_GT','small_TP','small_FN','small_recall_conf025']
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
  for c in cats:
   d=class_counts[str(c)];tp=d.get('TP',0);fp=d.get('FP',0);fn=d.get('FN',0); sg=small[c]; st=sum(bool(states[a['id']]) for a in sg)
   w.writerow({'class_id':c,'class_name':lookup[c],'GT':gt_counts[c],**per[c],'TP':tp,'FP':fp,'FN':fn,'precision_conf025':tp/(tp+fp) if tp+fp else None,'recall_conf025':tp/(tp+fn) if tp+fn else None,'small_GT':len(sg),'small_TP':st,'small_FN':len(sg)-st,'small_recall_conf025':st/len(sg) if sg else None})
 tp=counts['TP'];fp=counts['FP'];fn=counts['FN'];small_tp=sum(bool(states[a['id']]) for v in small.values() for a in v)
 result={'scope':'validation v2, YOLO 640 batch 4, existing checkpoint; run provenance caveat: duplicate process at early epochs','source':{'ground_truth':str(GT.relative_to(ROOT)),'predictions':str(PRED.relative_to(ROOT)),'weights':str(WEIGHTS.relative_to(ROOT)),'gt_sha256':sha(GT),'prediction_sha256':sha(PRED),'weights_sha256':sha(WEIGHTS)},'inference':{'imgsz':640,'confidence':.001,'nms_iou':.7,'max_det':100},'coco':overall,'fixed_threshold':{'confidence':.25,'iou':.5,**counts,'precision':tp/(tp+fp),'recall':tp/(tp+fn),'f1':2*tp/(2*tp+fp+fn),'small_GT':826,'small_TP':small_tp,'small_FN':826-small_tp,'small_recall':small_tp/826},'checks':checks}
 (OUT/'analysis_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
 print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
