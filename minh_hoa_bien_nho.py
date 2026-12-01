import json,pathlib,collections,random
from PIL import Image,ImageDraw
root=pathlib.Path('.'); d=json.loads((root/'datasets/vn_signs_split_v2_reviewed/annotations/test.json').read_text(encoding='utf8')); base=root/'experiments/comparison_v2_test'; out=base/'minh_hoa_bien_nho'; out.mkdir(exist_ok=True); images={x['id']:x for x in d['images']}; preds={}
for model in ('yolo','fasterrcnn'):
 groups=collections.defaultdict(list)
 for p in json.loads((base/f'{model}_predictions.json').read_text(encoding='utf8')):
  if p['score']>=.25: groups[p['image_id']].append(p)
 preds[model]=groups
def iou(a,b):
 x,y,w,h=a; X,Y,W,H=b; v=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y)); return v/(w*h+W*H-v) if v else 0
candidates=collections.defaultdict(list)
for a in d['annotations']:
 if a['bbox'][2]*a['bbox'][3]>=1024: continue
 hits={m:any(p['category_id']==a['category_id'] and iou(a['bbox'],p['bbox'])>=.5 for p in preds[m][a['image_id']]) for m in preds}; key=('yes' if hits['yolo'] else 'no')+'_'+('yes' if hits['fasterrcnn'] else 'no'); candidates[key].append((a,hits))
rng=random.Random(42); selected=[]; seen=set()
for key in ('yes_yes','no_yes','yes_no','no_no'):
 pool=candidates[key]; rng.shuffle(pool)
 for a,hits in pool:
  if a['image_id'] not in seen: selected.append((a,hits,key)); seen.add(a['image_id'])
  if sum(k==key for _,_,k in selected)>=7: break
manifest=[]
for idx,(a,hits,key) in enumerate(selected,1):
 im=images[a['image_id']]; img=Image.open(root/'datasets/vn_signs_split_v2_reviewed/images/test'/im['file_name']).convert('RGB'); x,y,w,h=a['bbox']; pad=75; crop=img.crop((max(0,int(x-pad)),max(0,int(y-pad)),min(img.width,int(x+w+pad)),min(img.height,int(y+h+pad)))); sx=max(0,int(x-pad)); sy=max(0,int(y-pad)); draw=ImageDraw.Draw(crop); draw.rectangle((x-sx,y-sy,x+w-sx,y+h-sy),outline='red',width=2); crop=crop.resize((crop.width*3,crop.height*3)); fn=f'{idx:02}_{key}_{im["id"]}.jpg'; crop.save(out/fn,quality=90); manifest.append({'file':fn,'source':im['file_name'],'image_id':im['id'],'annotation_id':a['id'],'category_id':a['category_id'],'yolo_match':hits['yolo'],'fasterrcnn_match':hits['fasterrcnn'],'bbox':a['bbox']})
(out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8'); print('Examples:',len(manifest)); print('Selected:',dict(collections.Counter(k for _,_,k in selected)))
