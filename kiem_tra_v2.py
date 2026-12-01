"""Validate v2 image/split/annotation and YOLO-to-COCO consistency."""
import json, math
from collections import Counter,defaultdict
from pathlib import Path
from PIL import Image
ROOT=Path(__file__).resolve().parent; P=ROOT/'datasets/vn_signs_split_v2_reviewed'; seen_img=set(); seen_streets=set(); problems=[]; summary={}
for split in ('train','val','test'):
 data=json.loads((P/'annotations'/f'{split}.json').read_text(encoding='utf-8')); imgs={im['id']:im for im in data['images']}; streets={im['street_id'] for im in data['images']}
 if seen_img & imgs.keys(): problems.append(f'{split}: image IDs overlap')
 if seen_streets & streets: problems.append(f'{split}: street IDs overlap')
 seen_img.update(imgs); seen_streets.update(streets); grouped=defaultdict(list)
 for a in data['annotations']:
  if a['image_id'] not in imgs: problems.append(f'{split}: missing image for annotation {a["id"]}'); continue
  grouped[a['image_id']].append(a)
 for im in data['images']:
  path=P/'images'/split/im['file_name']; label=P/'labels'/split/(Path(im['file_name']).stem+'.txt')
  if not path.is_file() or not label.is_file(): problems.append(f'{split}: missing {im["file_name"]} or label'); continue
  with Image.open(path) as image:
   if image.size!=(im['width'],im['height']): problems.append(f'{split}: dimensions mismatch {im["file_name"]}')
  lines=label.read_text(encoding='utf8').splitlines(); anns=grouped[im['id']]
  if len(lines)!=len(anns): problems.append(f'{split}: box count mismatch {im["file_name"]}'); continue
  for a,line in zip(anns,lines):
   vals=list(map(float,line.split())); x,y,w,h=a['bbox']; expected=[a['category_id']-1,(x+w/2)/im['width'],(y+h/2)/im['height'],w/im['width'],h/im['height']]
   if len(vals)!=5 or any(not math.isfinite(x) for x in vals) or any(abs(x-y)>1e-7 for x,y in zip(vals,expected)): problems.append(f'{split}: YOLO/COCO mismatch {im["file_name"]}, annotation {a["id"]}')
   if w<=0 or h<=0 or x<0 or y<0 or x+w>im['width'] or y+h>im['height']: problems.append(f'{split}: invalid bbox {a["id"]}')
 summary[split]={'images':len(imgs),'annotations':len(data['annotations']),'streets':len(streets),'classes':dict(sorted(Counter(a['category_id'] for a in data['annotations']).items()))}
result={'summary':summary,'errors':problems,'limitations':'Checks consistency and dimensions, not semantic correctness or missing labels.'}; out=ROOT/'bao_cao_eda/kiem_tra_v2_tai_lap.json'; out.parent.mkdir(exist_ok=True); out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8'); print('Errors:',len(problems)); print('Report:',out)
if problems: raise SystemExit(1)
