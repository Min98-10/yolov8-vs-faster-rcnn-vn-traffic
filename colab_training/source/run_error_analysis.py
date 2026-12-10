"""Validation v2 error analysis. Uses existing JSON predictions; does not run training/inference."""
from pathlib import Path
from collections import defaultdict, Counter
import csv, hashlib, json, math, random
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
DATA=ROOT/'datasets/vn_signs_split_v2_reviewed'
GT=DATA/'annotations/val.json'
INPUTS={'yolo1280':ROOT/'experiments/compare_yolo_640_1280_val/yolo1280_predictions.json', 'fasterrcnn':ROOT/'experiments/compare_yolo_frcnn_val/fasterrcnn_predictions.json'}
CONF=.25; IOU=.50; LOC_MIN=.10

def sha256(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def iou(a,b):
 x,y,w,h=a; X,Y,W,H=b
 inter=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y)); union=w*h+W*H-inter
 return inter/union if union>0 else 0.0

def validate(g, predictions):
 images=g['images']; anns=g['annotations']; categories={x['id'] for x in g['categories']}; ids={i['id'] for i in images}; annids={a['id'] for a in anns}
 if len(images)!=441 or len(ids)!=441 or len(anns)!=1017 or len(annids)!=1017: raise ValueError('Validation image/annotation counts or IDs differ from expected')
 if categories!=set(range(1,8)): raise ValueError('Unexpected category IDs')
 for im in images:
  if not (DATA/'images/val'/im['file_name']).is_file(): raise FileNotFoundError(im['file_name'])
 for a in anns:
  box=a['bbox']; im=next(i for i in images if i['id']==a['image_id'])
  if a['image_id'] not in ids or a['category_id'] not in categories or a.get('iscrowd',0)!=0 or len(box)!=4 or any(not isinstance(x,(int,float)) or not math.isfinite(x) for x in box) or box[2]<=0 or box[3]<=0 or box[0]<0 or box[1]<0 or box[0]+box[2]>im['width'] or box[1]+box[3]>im['height']: raise ValueError(f'Invalid GT {a}')
 for model,ps in predictions.items():
  if not isinstance(ps,list): raise ValueError(f'{model}: predictions must be a list')
  for i,p in enumerate(ps):
   b=p.get('bbox'); score=p.get('score')
   if p.get('image_id') not in ids or p.get('category_id') not in categories or not isinstance(b,list) or len(b)!=4 or any(not isinstance(x,(float,int)) or not math.isfinite(x) for x in b) or b[2]<=0 or b[3]<=0 or not isinstance(score,(int,float)) or not math.isfinite(score) or not 0<=score<=1: raise ValueError(f'{model}: invalid prediction {i}')

def analyse(g,ps):
 bygt=defaultdict(list); bypred=defaultdict(list)
 for ann in g['annotations']:bygt[ann['image_id']].append(ann)
 for idx,p in enumerate(ps):
  if p['score']>=CONF: bypred[p['image_id']].append(dict(p,prediction_index=idx))
 rows=[]; matches={}; states={}; counts=Counter(); category_counts=defaultdict(Counter)
 for im in g['images']:
  iid=im['id']; gt=sorted(bygt[iid],key=lambda x:x['id']); preds=sorted(bypred[iid],key=lambda x:(-x['score'],x['prediction_index']))
  # Standard score-ordered per-class TP: one GT can be claimed only once.
  used=set(); pred_status={}; associations={}
  for p in preds:
   candidates=[(iou(p['bbox'],a['bbox']),a) for a in gt if a['id'] not in used and a['category_id']==p['category_id']]
   candidates.sort(key=lambda x:(-x[0],x[1]['id']))
   if candidates and candidates[0][0]>=IOU:
    overlap,a=candidates[0]; used.add(a['id']); pred_status[p['prediction_index']]='TP'; associations[p['prediction_index']]=(a,overlap); matches[a['id']]=p
  remaining_gt={a['id']:a for a in gt if a['id'] not in used}; wrong_used=set(); loc_used=set()
  # Explain FPs in deterministic order: wrong class (one-to-one unmatched GT),
  # duplicate of a TP, localization to remaining unmatched GT, background, other.
  for p in preds:
   pi=p['prediction_index']
   if pi in pred_status: continue
   wrong=sorted(((iou(p['bbox'],a['bbox']),a) for a in remaining_gt.values() if a['id'] not in wrong_used and a['id'] not in loc_used and a['category_id']!=p['category_id']),key=lambda x:(-x[0],x[1]['id']))
   dup=sorted(((iou(p['bbox'],a['bbox']),a) for a in gt if a['id'] in used and a['category_id']==p['category_id']),key=lambda x:(-x[0],x[1]['id']))
   loc=sorted(((iou(p['bbox'],a['bbox']),a) for a in remaining_gt.values() if a['id'] not in wrong_used and a['id'] not in loc_used and a['category_id']==p['category_id']),key=lambda x:(-x[0],x[1]['id']))
   if wrong and wrong[0][0]>=IOU:
    overlap,a=wrong[0]; wrong_used.add(a['id']); status='wrong_class'
   elif dup and dup[0][0]>=IOU:
    overlap,a=dup[0]; status='duplicate'
   elif loc and LOC_MIN<=loc[0][0]<IOU:
    overlap,a=loc[0]; loc_used.add(a['id']); status='localization'
   else:
    best=max((iou(p['bbox'],a['bbox']) for a in gt),default=0); status='background' if best<LOC_MIN else 'other_unmatched'; overlap=best; a=None
   pred_status[pi]=status; associations[pi]=(a,overlap)
  for p in preds:
   status=pred_status[p['prediction_index']]; ann,ov=associations[p['prediction_index']]; counts['predictions']+=1; category_counts[p['category_id']]['predictions']+=1
   if status=='TP': counts['TP']+=1; category_counts[p['category_id']]['TP']+=1
   else: counts['FP']+=1; counts[status]+=1; category_counts[p['category_id']]['FP']+=1
   rows.append({'record_type':'prediction','image_id':iid,'file_name':im['file_name'],'prediction_index':p['prediction_index'],'prediction_category_id':p['category_id'],'prediction_score':round(p['score'],6),'prediction_bbox_xywh':json.dumps(p['bbox']),'outcome':'TP' if status=='TP' else 'FP','error_type':'' if status=='TP' else status,'gt_id':ann['id'] if ann else '', 'gt_category_id':ann['category_id'] if ann else '', 'gt_bbox_xywh':json.dumps(ann['bbox']) if ann else '', 'iou':round(ov,6)})
  for a in gt:
   detected=a['id'] in used; area=a['bbox'][2]*a['bbox'][3]; counts['GT']+=1; category_counts[a['category_id']]['GT']+=1
   if not detected:
    counts['FN']+=1; category_counts[a['category_id']]['FN']+=1
    if area<1024:counts['small_FN']+=1
   states[a['id']]=detected
   rows.append({'record_type':'ground_truth','image_id':iid,'file_name':im['file_name'],'prediction_index':matches[a['id']]['prediction_index'] if detected else '', 'prediction_category_id':matches[a['id']]['category_id'] if detected else '', 'prediction_score':round(matches[a['id']]['score'],6) if detected else '', 'prediction_bbox_xywh':json.dumps(matches[a['id']]['bbox']) if detected else '', 'outcome':'matched_GT' if detected else 'FN', 'error_type':'small_missed' if not detected and area<1024 else ('missed' if not detected else ''),'gt_id':a['id'],'gt_category_id':a['category_id'],'gt_bbox_xywh':json.dumps(a['bbox']),'iou':round(iou(matches[a['id']]['bbox'],a['bbox']),6) if detected else '', 'gt_area':area,'is_small':area<1024})
  assert len(used)==sum(x=='TP' for x in pred_status.values())
 assert counts['GT']==counts['TP']+counts['FN']==len(g['annotations'])
 assert counts['predictions']==counts['TP']+counts['FP']
 assert counts['FP']==sum(counts[x] for x in ('wrong_class','duplicate','localization','background','other_unmatched'))
 return dict(counts), rows,matches,states,{str(k):dict(v) for k,v in sorted(category_counts.items())},bypred

def write_csv(path,rows,fields):
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)

def render_examples(g,small,by_model,out,per_group=6):
 folder=out/'figures';folder.mkdir(exist_ok=True); images={i['id']:i for i in g['images']}; cats={c['id']:c['name'] for c in g['categories']}; annotations=defaultdict(list)
 for a in g['annotations']:annotations[a['image_id']].append(a)
 fonts=['C:/Windows/Fonts/arial.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']; fp=next((x for x in fonts if Path(x).exists()),None); font=ImageFont.truetype(fp,16) if fp else ImageFont.load_default()
 groups=('both','only_yolo1280','only_fasterrcnn','neither'); chosen=[]; seen=set(); rng=random.Random(42)
 for group in groups:
  candidates=[x for x in small if x['group']==group];rng.shuffle(candidates); take=0
  for item in candidates:
   if item['image_id'] in seen:continue
   chosen.append(item);seen.add(item['image_id']);take+=1
   if take>=per_group:break
 manifest=[]
 for j,item in enumerate(chosen,1):
  im=images[item['image_id']]; a=next(a for a in annotations[im['id']] if a['id']==item['gt_id']); x,y,w,h=a['bbox']; margin=max(85,4*max(w,h));
  with Image.open(DATA/'images/val'/im['file_name']) as orig:
   orig=orig.convert('RGB'); x0=max(0,int(x-margin));y0=max(0,int(y-margin));x1=min(orig.width,int(x+w+margin));y1=min(orig.height,int(y+h+margin)); crop=orig.crop((x0,y0,x1,y1))
  scale=min(3,420/max(crop.size)); size=(max(1,round(crop.width*scale)),max(1,round(crop.height*scale))); panels=[]
  for title,model in [('GROUND TRUTH',None),('YOLOv8s 1280','yolo1280'),('Faster R-CNN','fasterrcnn')]:
   panel=crop.copy();d=ImageDraw.Draw(panel)
   box=lambda b:(b[0]-x0,b[1]-y0,b[0]+b[2]-x0,b[1]+b[3]-y0)
   # Highlight same GT reference in every pane (yellow); red prediction boxes, cyan GT boxes.
   d.rectangle(box(a['bbox']),outline='yellow',width=3)
   candidates=annotations[im['id']] if model is None else by_model[model][im['id']]
   for obj in candidates:
    bx=obj['bbox']; X,Y,W,H=bx
    if X+W<x0 or X>x1 or Y+H<y0 or Y>y1:continue
    d.rectangle(box(bx),outline='cyan' if model is None else 'red',width=2)
   panel=panel.resize(size,Image.Resampling.NEAREST); canvas=Image.new('RGB',(size[0],size[1]+48),'white');canvas.paste(panel,(0,48));d=ImageDraw.Draw(canvas);d.text((4,3),title,fill='black',font=font);d.text((4,24),'GT yellow; '+('GT cyan' if model is None else 'pred red; conf >= .25'),fill='black',font=font);panels.append(canvas)
  sheet=Image.new('RGB',(size[0]*3,size[1]+80),'white')
  for i,panel in enumerate(panels):sheet.paste(panel,(size[0]*i,32))
  d=ImageDraw.Draw(sheet); d.text((5,5),f"{im['file_name']} | GT id {a['id']} | class {a['category_id']} | {item['group']}",fill='black',font=font)
  name=f"{j:02d}_{item['group']}_img{im['id']}_gt{a['id']}.jpg";sheet.save(folder/name,quality=90)
  manifest.append({'file':name,'image_id':im['id'],'file_name':im['file_name'],'gt_id':a['id'],'category_id':a['category_id'],'category_name':cats[a['category_id']],'comparison_group':item['group'],'crop_xyxy':[x0,y0,x1,y1],'note':'GT yellow; all GT cyan or predictions red. Detail class/score in error_review.csv.'})
 (folder/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
 return manifest

def main():
 g=json.loads(GT.read_text(encoding='utf8')); pred={k:json.loads(p.read_text(encoding='utf8')) for k,p in INPUTS.items()};validate(g,pred)
 allrows=[]; results={}; matches={}; statuses={}; grouped={}
 for model in INPUTS:
  counts,rows,match,state,per_class,by_pred=analyse(g,pred[model]); results[model]={'counts':{key:counts.get(key,0) for key in ['GT','predictions','TP','FP','FN','wrong_class','localization','duplicate','background','other_unmatched','small_FN']},'per_class':per_class,'input_predictions':len(pred[model]),'images_with_any_input_prediction':len({p['image_id'] for p in pred[model]}),'images_with_no_input_predictions':sorted({x['id'] for x in g['images']}-{p['image_id'] for p in pred[model]})}; matches[model]=match;statuses[model]=state;grouped[model]=by_pred
  for row in rows:row['model']=model
  allrows.extend(rows)
 images={i['id']:i for i in g['images']}; small=[]
 for a in sorted(g['annotations'],key=lambda x:(x['image_id'],x['id'])):
  area=a['bbox'][2]*a['bbox'][3]
  if area>=1024:continue
  y=statuses['yolo1280'][a['id']]; f=statuses['fasterrcnn'][a['id']]; group='both' if y and f else 'only_yolo1280' if y else 'only_fasterrcnn' if f else 'neither'
  small.append({'image_id':a['image_id'],'file_name':images[a['image_id']]['file_name'],'gt_id':a['id'],'category_id':a['category_id'],'bbox_xywh':json.dumps(a['bbox']),'area_px2':area,'yolo1280_tp':int(y),'fasterrcnn_tp':int(f),'group':group,'yolo_prediction_index':matches['yolo1280'][a['id']]['prediction_index'] if y else '', 'fasterrcnn_prediction_index':matches['fasterrcnn'][a['id']]['prediction_index'] if f else ''})
 totals=Counter(x['group'] for x in small)
 assert sum(totals.values())==len(small)
 assert results['yolo1280']['counts']['small_FN']==totals['only_fasterrcnn']+totals['neither']
 assert results['fasterrcnn']['counts']['small_FN']==totals['only_yolo1280']+totals['neither']
 fields=['model','record_type','image_id','file_name','prediction_index','prediction_category_id','prediction_score','prediction_bbox_xywh','outcome','error_type','gt_id','gt_category_id','gt_bbox_xywh','iou','gt_area','is_small']
 write_csv(OUT/'error_review.csv',allrows,fields)
 write_csv(OUT/'small_sign_comparison.csv',small,['image_id','file_name','gt_id','category_id','bbox_xywh','area_px2','yolo1280_tp','fasterrcnn_tp','group','yolo_prediction_index','fasterrcnn_prediction_index'])
 manifest=render_examples(g,small,grouped,OUT)
 report={'dataset':{'ground_truth':str(GT.relative_to(ROOT)),'images_dir':str((DATA/'images/val').relative_to(ROOT)),'images':len(g['images']),'annotations':len(g['annotations']),'small_gt':len(small),'categories':g['categories']},'parameters':{'confidence_min_inclusive':CONF,'tp_iou_min_inclusive':IOU,'localization_candidate_iou_min_inclusive':LOC_MIN,'small_bbox_area_strictly_less_than_px2':1024,'matching':'per image, score descending; match same class to highest-IoU unmatched GT; tie lower GT ID; one-to-one','fp_classification_order':['wrong_class','duplicate','localization','background','other_unmatched']},'definitions':{'TP':'prediction same class and IoU >= 0.50 with unmatched GT','FP':'any prediction not TP','FN':'GT not matched by a TP; includes GT with wrong-class or localization candidate','wrong_class':'unmatched prediction overlaps one previously unclaimed FN GT of different class at IoU >= 0.50, one-to-one between wrong-class predictions and FN GT','duplicate':'unmatched prediction of same class overlaps a TP-matched GT at IoU >= 0.50','localization':'unmatched prediction same class overlaps an unclaimed FN GT with 0.10 <= IoU < 0.50, one-to-one among localization candidates','background':'unmatched prediction whose maximum IoU to any GT is < 0.10','other_unmatched':'remaining FP overlapping GT but not meeting exclusive category rules (including ambiguous overlaps)','small_FN':'small GT without correct one-to-one TP; subset of FN','limitations':'Error categories are rule-based diagnostic approximations, not proof of semantic cause. Wrong-class and localization FPs are also associated with an FN; no simple addition of errors and FN. Missing prediction image IDs are treated as zero detections. JSON structure cannot establish provenance/checkpoint integrity. Validation, not independent test.'},'inputs':{str(p.relative_to(ROOT)):{'sha256':sha256(p),'bytes':p.stat().st_size} for p in [GT,*INPUTS.values()]},'models':results,'small_sign_comparison':{'total_gt':len(small),'groups':{k:totals.get(k,0) for k in ('both','only_yolo1280','only_fasterrcnn','neither')}},'figures':{'count':len(manifest),'selection':'up to 6 distinct images per group, deterministic seed 42; not random representative sample','legend':'yellow = target GT, cyan = all GT in GT pane, red = predictions >=0.25; refer to CSV for class/score'},'checks':{'TP_plus_FN_equals_GT':True,'TP_plus_FP_equals_thresholded_predictions':True,'FP_categories_sum_to_FP':True,'small_groups_sum_to_small_GT':True,'small_FN_crosscheck':True}}
 (OUT/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
 print(json.dumps({'models':{m:results[m]['counts'] for m in results},'small':report['small_sign_comparison'],'figures':len(manifest)},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
