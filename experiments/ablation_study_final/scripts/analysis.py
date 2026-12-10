"""COCO AP, original fixed-threshold matcher and paired small-object analysis."""
from pathlib import Path
from collections import Counter
import csv,json,math,sys
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from error_analysis import analyse,original
from pairwise import group as pair_group
ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).resolve().parents[1]
def write(name,rows):
 if not rows:return
 with (OUT/'metrics'/name).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def js(name,obj):(OUT/'metrics'/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
def bars(name,labels,series,title,ylabel):
 fig,ax=plt.subplots(figsize=(12,6));x=np.arange(len(labels));width=.8/len(series)
 for i,(label,vals) in enumerate(series.items()):ax.bar(x+(i-(len(series)-1)/2)*width,[np.nan if v is None else v for v in vals],width,label=label)
 ax.set_xticks(x,labels,rotation=25,ha='right');ax.set_title(title);ax.set_ylabel(ylabel);ax.legend();ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(OUT/'figures'/name,dpi=300);plt.close(fig)
def main():
 gt=json.loads((ROOT/'datasets/vn_signs_split_v2_reviewed/annotations/test.json').read_text(encoding='utf8')); cats=sorted(gt['categories'],key=lambda x:x['id']);ids=[c['id'] for c in cats];names={c['id']:c['name'] for c in cats};anns=gt['annotations'];imgmap={x['id']:x for x in gt['images']}
 assert len(gt['images'])==455 and len(anns)==1211 and sum(a['bbox'][2]*a['bbox'][3]<1024 for a in anns)==980
 preds={s:json.loads((OUT/'predictions'/f'yolo{s}.json').read_text(encoding='utf8')) for s in [640,1280]};results={};per={};estates={};matching={};details={};byclass={}
 for s in [640,1280]:
  g=COCO();g.dataset=dict(gt);g.dataset.setdefault('info',{});g.createIndex();ev=COCOeval(g,g.loadRes(preds[s]),'bbox');ev.evaluate();ev.accumulate();ev.summarize();t=ev.eval['precision']; per[s]={}
  def mean(v):
   v=v[v>-1];return float(v.mean()) if len(v) else None
  for i,c in enumerate(ids):per[s][c]={'AP50':mean(t[0,:,i,0,2]),'AP75':mean(t[5,:,i,0,2]),'AP5095':mean(t[:,:,i,0,2]),'AP_small':mean(t[:,:,i,1,2]),'AP_medium':mean(t[:,:,i,2,2]),'AP_large':mean(t[:,:,i,3,2])}
  totals,rows,matches,states,classes,_=analyse(gt,preds[s]);tp=totals.get('TP',0);fp=totals.get('FP',0);fn=totals.get('FN',0)
  assert tp+fn==len(anns) and tp+fp==totals['predictions']
  assert sum(v.get('TP',0) for v in classes.values())==tp and sum(v.get('FP',0) for v in classes.values())==fp and sum(v.get('FN',0) for v in classes.values())==fn
  small=[a for a in anns if a['bbox'][2]*a['bbox'][3]<1024];st=sum(states[a['id']] for a in small)
  results[s]={'AP50':float(ev.stats[1]),'AP75':float(ev.stats[2]),'AP5095':float(ev.stats[0]),'AP_small':float(ev.stats[3]),'AP_medium':float(ev.stats[4]),'AP_large':float(ev.stats[5]),'TP':tp,'FP':fp,'FN':fn,'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/(tp+fn) if tp+fn else None,'F1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,'small_GT':len(small),'small_TP':st,'small_FN':len(small)-st,'small_recall':st/len(small),'small_miss_rate':1-st/len(small)}
  estates[s]=states;matching[s]=matches;details[s]=rows;byclass[s]=classes
  print('RESULT',s,json.dumps(results[s]),flush=True)
 rows=[]
 for c in ids:
  row={'Class ID':c,'Class Name':names[c],'GT Count':sum(a['category_id']==c for a in anns),'Small GT Count':sum(a['category_id']==c and a['bbox'][2]*a['bbox'][3]<1024 for a in anns)}
  for s in [640,1280]:row[f'Predictions_conf025_{s}']=sum(p['category_id']==c and p['score']>=.25 for p in preds[s])
  for metric in ['AP50','AP75','AP5095','AP_small','AP_medium','AP_large']:
   for s in [640,1280]:row[f'{metric}_{s}']=per[s][c][metric]
   a,b=per[640][c][metric],per[1280][c][metric];row[f'Delta_{metric}_pp']=(b-a)*100 if a is not None and b is not None else None
  rows.append(row)
 write('per_class_ap.csv',rows);js('per_class_ap.json',rows)
 write('error_analysis_summary.csv',[{'model':s,**results[s]} for s in results])
 errorrows=[];size_rows=[];fp_rows=[];fnrows=[]
 for s in [640,1280]:
  for c in ids:
   v=byclass[s].get(str(c),{});tp=v.get('TP',0);fp=v.get('FP',0);fn=v.get('FN',0);errorrows.append({'model':s,'class_id':c,'class_name':names[c],'GT':v.get('GT',0),'TP':tp,'FP':fp,'FN':fn,'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/(tp+fn) if tp+fn else None,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None})
  for lo,hi,tag in [(0,1024,'small'),(1024,9216,'medium'),(9216,float('inf'),'large')]:
   aa=[a for a in anns if lo<=a['bbox'][2]*a['bbox'][3]<hi];tp=sum(estates[s][a['id']] for a in aa);size_rows.append({'model':s,'size':tag,'GT':len(aa),'TP':tp,'FN':len(aa)-tp,'recall':tp/len(aa) if aa else None,'miss_rate':(len(aa)-tp)/len(aa) if aa else None})
  for key in ['wrong_class','localization','duplicate','background','other_unmatched']:fp_rows.append({'model':s,'category':key,'FP':sum(r['record_type']=='prediction' and r['error_type']==key for r in details[s])})
  fnrows.extend({'model':s,**r} for r in details[s] if r['record_type']=='ground_truth' and r['outcome']=='FN')
 write('error_analysis_per_class.csv',errorrows);write('error_analysis_by_size.csv',size_rows);write('error_analysis_small_objects.csv',[r for r in size_rows if r['size']=='small']);write('fp_error_categories.csv',fp_rows)
 # FN row fields follow matcher schema, including GT bbox and small indicator.
 write('fn_error_details.csv',fnrows);js('error_analysis_details.json',{str(s):details[s] for s in details})
 pair=[]
 for a in anns:
  x,y,w,h=a['bbox'];area=w*h
  if area>=1024:continue
  v={s:bool(estates[s][a['id']]) for s in [640,1280]};group=pair_group(v[640],v[1280])
  r={'image_id':a['image_id'],'file_name':imgmap[a['image_id']]['file_name'],'street_id':imgmap[a['image_id']].get('street_id'),'gt_id':a['id'],'class_id':a['category_id'],'class_name':names[a['category_id']],'bbox_xywh':json.dumps(a['bbox']),'area':area,'width':w,'height':h,'group':group}
  for s in [640,1280]:
   p=matching[s].get(a['id']);r[f'detected_{s}']=v[s];r[f'confidence_{s}']=p['score'] if p else None;r[f'iou_{s}']=original.iou(p['bbox'],a['bbox']) if p else None
  pair.append(r)
 groups=Counter(r['group'] for r in pair);A,B,C,D=[groups.get(x,0) for x in 'ABCD'];N=len(pair);assert A+B+C+D==N and A+B==results[640]['small_TP'] and A+C==results[1280]['small_TP']
 pval=min(1.,2*sum(math.comb(B+C,k) for k in range(min(B,C)+1))/(2**(B+C))) if B+C else 1.
 rng=np.random.default_rng(42);imageids=sorted({r['image_id'] for r in pair});contrib={i:[r for r in pair if r['image_id']==i] for i in imageids};boot=[]
 for _ in range(2000):
  sample=rng.choice(imageids,size=len(imageids),replace=True);den=sum(len(contrib[i]) for i in sample);num=sum(sum((r['group']=='C')-(r['group']=='B') for r in contrib[i]) for i in sample);boot.append(num/den)
 summary={'N':N,'A':A,'B':B,'C':C,'D':D,'net_C_minus_B':C-B,'recall_delta_pp':100*(C-B)/N,'mcnemar_exact_p':pval,'bootstrap_image_delta_pp_95_ci':[float(x*100) for x in np.percentile(boot,[2.5,97.5])],'bootstrap_image_samples':2000,'bootstrap_seed':42,'statistical_limit':'Object-level McNemar assumes independence; multiple signs share images and streets. Image bootstrap accounts for image clustering only.'}
 write('small_objects_pairwise.csv',pair);write('small_objects_pairwise_summary.csv',[summary]);js('small_objects_pairwise_summary.json',summary);js('small_objects_statistical_test.json',summary)
 by=[]
 for c in ids:
  count=Counter(r['group'] for r in pair if r['class_id']==c);by.append({'class_id':c,'class_name':names[c],'N':sum(count.values()),**{k:count.get(k,0) for k in 'ABCD'}})
 write('small_objects_pairwise_per_class.csv',by)
 for metric,filename in [('AP50','per_class_ap50_comparison.png'),('AP75','per_class_ap75_comparison.png'),('AP5095','per_class_map_comparison.png'),('AP_small','per_class_ap_small_comparison.png')]:bars(filename,[names[c] for c in ids],{str(s):[per[s][c][metric] for c in ids] for s in [640,1280]},metric,'AP (0–1)')
 bars('per_class_delta_ap.png',[names[c] for c in ids],{'1280 − 640':[r['Delta_AP5095_pp'] for r in rows]},'Chênh lệch AP50:95 theo lớp','Điểm phần trăm')
 bars('class_distribution.png',[names[c] for c in ids],{'GT':[r['GT Count'] for r in rows],'GT nhỏ':[r['Small GT Count'] for r in rows]},'Phân bố nhãn test','Số box')
 bars('tp_fp_fn_comparison.png',['TP','FP','FN'],{str(s):[results[s][k] for k in ['TP','FP','FN']] for s in [640,1280]},'TP, FP và FN','Số lượng')
 bars('precision_recall_f1_comparison.png',['Precision','Recall','F1'],{str(s):[results[s][k] for k in ['precision','recall','F1']] for s in [640,1280]},'Chỉ số ngưỡng cố định','Tỷ lệ')
 bars('small_object_missed_comparison.png',['Đúng','Bỏ sót'],{str(s):[results[s]['small_TP'],results[s]['small_FN']] for s in [640,1280]},'Biển nhỏ','Số box')
 bars('fp_error_categories_comparison.png',['Nhầm lớp','Sai vị trí','Trùng','Nền','Khác'],{str(s):[r['FP'] for r in fp_rows if r['model']==s] for s in [640,1280]},'Các loại FP','Số prediction')
 bars('recall_by_size_comparison.png',['Nhỏ','Vừa','Lớn'],{str(s):[r['recall'] for r in size_rows if r['model']==s] for s in [640,1280]},'Recall theo kích thước','Recall')
 bars('small_objects_overlap.png',list('ABCD'),{'Số GT':[A,B,C,D]},'Nhóm phát hiện biển nhỏ','Số box')
 bars('small_objects_pairwise_comparison.png',list('ABCD'),{'Số GT':[A,B,C,D]},'A: cả hai; B: chỉ 640; C: chỉ 1280; D: không mô hình nào','Số box')
 bars('small_objects_pairwise_per_class.png',[x['class_name'] for x in by],{k:[x[k] for x in by] for k in 'ABCD'},'Phân nhóm biển nhỏ theo lớp','Số box')
 bounds=[0,64,256,512,1024];lab=['<64','64–255','256–511','512–1023'];series={}
 for s in [640,1280]:series[str(s)]=[sum(r[f'detected_{s}'] for r in pair if lo<=r['area']<hi)/sum(lo<=r['area']<hi for r in pair) if any(lo<=r['area']<hi for r in pair) else None for lo,hi in zip(bounds,bounds[1:])]
 bars('recall_by_object_area.png',lab,series,'Recall theo diện tích box gốc','Recall')
 js('validation_checks.json',{'gt_count':len(anns),'small_count':N,'tp_fn_and_tp_fp_and_class_totals':True,'pair_groups_sum':A+B+C+D==N,'pair_recall_match':True,'thresholds':{'confidence':.25,'matching_iou':.5,'nms_iou':.7},'small_definition':'original bbox area < 1024; COCO evaluator includes both area endpoints per pycocotools','test_previously_examined':True})
 js('summary_metrics.json',{'overall':results,'pair':summary})
 print('PAIR',json.dumps(summary),flush=True)
if __name__=='__main__':main()
