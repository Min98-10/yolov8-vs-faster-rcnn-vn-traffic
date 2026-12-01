import json,pathlib
from collections import defaultdict
root=pathlib.Path('.'); src=root/'datasets/vn_signs_split_v1'; dst=root/'datasets/vn_signs_split_v2_reviewed'; groups=json.loads((root/'bao_cao_eda/anh_trung_khac_nhan.json').read_text(encoding='utf8')); decisions=json.loads((dst/'decisions.json').read_text(encoding='utf8')); datasets={s:json.loads((src/'annotations'/f'{s}.json').read_text(encoding='utf8')) for s in ('train','val','test')}; v2={s:json.loads((dst/'annotations'/f'{s}.json').read_text(encoding='utf8')) for s in datasets}
def iou(a,b):
 x,y,w,h=a; X,Y,W,H=b; inter=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y)); return inter/(w*h+W*H-inter) if inter else 0
issues=[]
for n,(group,decision) in enumerate(zip(groups,decisions),1):
 s=group[0]['split']; retained=decision['keep']; chosen=[a for a in v2[s]['annotations'] if a['image_id']==retained['image_id']]
 for im in group:
  for ann in (a for a in datasets[s]['annotations'] if a['image_id']==im['image_id']):
   ranked=sorted(((iou(ann['bbox'],b['bbox']),b) for b in chosen),key=lambda x:x[0],reverse=True)
   best,b=(ranked[0] if ranked else (0,None))
   if best<.3 or (best>=.3 and ann['category_id']!=b['category_id']):
    issues.append({'group':n,'file':im['file'],'annotation_id':ann['id'],'category':ann['category_id'],'bbox':ann['bbox'],'best_iou':round(best,3),'chosen_category':b['category_id'] if b else None,'kind':'unmatched' if best<.3 else 'class_conflict'})
(root/'bao_cao_eda/kiem_tra_coverage_v2.json').write_text(json.dumps(issues,ensure_ascii=False,indent=2),encoding='utf8')
for issue in issues: print(issue)
print('total issues',len(issues))
