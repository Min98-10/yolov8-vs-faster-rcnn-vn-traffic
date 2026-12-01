import json,pathlib,numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
p=pathlib.Path('datasets/vn_signs_split_v2_reviewed/annotations/test.json'); out=pathlib.Path('experiments/comparison_v2_test'); data=json.loads(p.read_text(encoding='utf8')); gt=COCO(); gt.dataset=data; gt.dataset.setdefault('info',{}); gt.createIndex(); counts={c['id']:sum(a['category_id']==c['id'] for a in data['annotations']) for c in data['categories']}; rows={}
for model in ('yolo','fasterrcnn'):
 pred=json.loads((out/f'{model}_predictions.json').read_text(encoding='utf8')); e=COCOeval(gt,gt.loadRes(pred),'bbox'); e.evaluate(); e.accumulate(); precision=e.eval['precision']; values={}
 for i,c in enumerate(e.params.catIds):
  x=precision[:,:,i,0,2]; x=x[x>-1]; y=precision[0,:,i,0,2]; y=y[y>-1]; values[c]={'ap50_95':float(x.mean()) if len(x) else None,'ap50':float(y.mean()) if len(y) else None}
 rows[model]=values
lines=['# AP theo lớp trên tập test v2','', '| ID | Lớp | Số box | YOLO AP50 | YOLO AP50:95 | Faster R-CNN AP50 | Faster R-CNN AP50:95 |','|---|---|---:|---:|---:|---:|---:|']
for c in data['categories']:
 i=c['id']; a=rows['yolo'][i]; b=rows['fasterrcnn'][i]; lines.append(f"| {i} | {c['name']} | {counts[i]} | {a['ap50']:.1%} | {a['ap50_95']:.1%} | {b['ap50']:.1%} | {b['ap50_95']:.1%} |")
lines+=['','COCOeval trên cùng test.json. YOLO imgsz 640, NMS 0,7; Faster R-CNN min_size 800/max_size 1333, NMS 0,5. Tập test đã có một số ảnh được xem trong khi rà soát nhãn.']
(out/'ap_theo_lop.md').write_text('\n'.join(lines)+'\n',encoding='utf8'); print('Per-class report written')
