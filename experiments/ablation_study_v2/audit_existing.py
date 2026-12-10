"""Audit v2 and pre-existing evidence; never edits source runs or dataset."""
import csv, hashlib, json, math, os, platform, shutil
from pathlib import Path
import torch, ultralytics, yaml
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent/'results'
DATA=ROOT/'datasets/vn_signs_split_v2_reviewed'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 splits={}; streets={}; categories=None
 for split in ('train','val','test'):
  p=DATA/'annotations'/f'{split}.json'; j=json.loads(p.read_text(encoding='utf-8'))
  ims={i['id']:i for i in j['images']}; cats={c['id']:c['name'] for c in j['categories']}
  assert len(ims)==len(j['images']) and len(cats)==7
  if categories is None: categories=cats
  assert cats==categories
  assert all((DATA/'images'/split/i['file_name']).is_file() for i in ims.values())
  ids=set(); bad=[]
  for a in j['annotations']:
   if a['id'] in ids: bad.append(a['id'])
   ids.add(a['id']); x,y,w,h=a['bbox']; im=ims.get(a['image_id']);
   if not im or a['category_id'] not in cats or not all(math.isfinite(z) for z in (x,y,w,h)) or w<=0 or h<=0 or x<0 or y<0 or x+w>im['width']+0.01 or y+h>im['height']+0.01: bad.append(a['id'])
  streets[split]={i.get('street_id') for i in ims.values()}; assert None not in streets[split]
  splits[split]={'images':len(ims),'annotations':len(j['annotations']),'small':sum(a['bbox'][2]*a['bbox'][3]<1024 for a in j['annotations']),'invalid_box_or_reference_count':len(bad),'sha256':sha(p)}
 assert [splits[s]['images'] for s in ('train','val','test')]==[3573,441,455]
 assert [splits[s]['annotations'] for s in ('train','val','test')]==[8521,1017,1211] and splits['val']['small']==826
 overlaps={a+'_'+b:len(streets[a]&streets[b]) for a,b in [('train','val'),('train','test'),('val','test')]}
 runs={}; fields=['model','data','imgsz','batch','epochs','seed','patience','optimizer','lr0','lrf','momentum','weight_decay','nbs','workers','fliplr','hsv_h','hsv_s','hsv_v','translate','scale','mosaic','close_mosaic','amp','resume']
 for key,name in [('640','Y1_v2_yolov8s_640-2'),('1280','Y2_v2_yolov8s_1280')]:
  p=ROOT/'experiments'/name; cfg=yaml.safe_load((p/'args.yaml').read_text(encoding='utf-8')); rows=list(csv.DictReader((p/'results.csv').open(encoding='utf-8-sig'))); cp=p/'weights/best.pt'
  runs[key]={'args':{k:cfg.get(k) for k in fields},'rows':len(rows),'first_epoch':rows[0]['epoch'],'last_epoch':rows[-1]['epoch'],'last_logged_elapsed_seconds':rows[-1]['time'],'best_checkpoint':str(cp.relative_to(ROOT)),'best_sha256':sha(cp),'best_bytes':cp.stat().st_size,'source_metrics':json.loads((ROOT/f'ket_qua_v2/yolo{key}_val_metrics.json').read_text(encoding='utf-8'))['metrics']}
 weights=ROOT/'yolov8s.pt'
 result={'status':'existing_evidence_only_no_new_controlled_results','splits':splits,'street_intersections':overlaps,'categories':categories,'pretrained':{'path':str(weights.relative_to(ROOT)),'sha256':sha(weights)},'existing_runs':runs,'environment':{'python':platform.python_version(),'torch':torch.__version__,'cuda_build':torch.version.cuda,'cuda_available':torch.cuda.is_available(),'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,'ultralytics':ultralytics.__version__,'disk_free_bytes':shutil.disk_usage(ROOT).free},'caveats':['Saved args on both runs are from resume; they do not independently prove all initial training settings.','640 original batch 8, 1280 initial batch 8 and resumed batch 4; original 1280 console log documents OOM.','Existing metrics are validation v2; batch differs so resolution is not isolated.','A single seed does not establish variability.']}
 (OUT/'existing_audit.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
 with (OUT/'training_config_comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f); w.writerow(['field','640_saved_resume_args','1280_saved_resume_args']); w.writerows((k,runs['640']['args'][k],runs['1280']['args'][k]) for k in fields)
 print(json.dumps({'splits':splits,'street_intersections':overlaps,'invalid_annotations':{k:v['invalid_box_or_reference_count'] for k,v in splits.items()}},ensure_ascii=False,indent=2))
if __name__=='__main__': main()
