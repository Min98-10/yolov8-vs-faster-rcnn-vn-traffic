import json, pathlib, cv2, numpy as np
from PIL import Image,ImageDraw,ImageOps
root=pathlib.Path(__file__).resolve().parent; data=root/'datasets/vn_signs_split_v1'; out=root/'bao_cao_eda'; groups=json.loads((out/'anh_trung_khac_nhan.json').read_text(encoding='utf-8')); anns={s:json.loads((data/'annotations'/f'{s}.json').read_text(encoding='utf-8')) for s in ('train','val','test')}
review=out/'nhom_anh_trung'; review.mkdir(exist_ok=True)
for n,g in enumerate(groups,1):
 tiles=[]
 for item in g:
  img=Image.open(data/'images'/item['split']/item['file']).convert('RGB'); a=[x for x in anns[item['split']]['annotations'] if x['image_id']==item['image_id']]; draw=ImageDraw.Draw(img)
  for box in a:
   x,y,w,h=box['bbox']; draw.rectangle((x,y,x+w,y+h),outline='red',width=3); draw.text((x,max(0,y-15)),str(box['category_id']),fill='yellow',stroke_width=1,stroke_fill='black')
  x1=min(b['bbox'][0] for b in a); y1=min(b['bbox'][1] for b in a); x2=max(b['bbox'][0]+b['bbox'][2] for b in a); y2=max(b['bbox'][1]+b['bbox'][3] for b in a); margin=45
  crop=img.crop((max(0,x1-margin),max(0,y1-margin),min(img.width,x2+margin),min(img.height,y2+margin))); crop.thumbnail((850,400)); tile=Image.new('RGB',(880,440),'white'); tile.paste(crop,((880-crop.width)//2,30)); ImageDraw.Draw(tile).text((8,5),f"{item['split']} / {item['file']} | red box; label = category ID",fill='black'); tiles.append(tile)
 sheet=Image.new('RGB',(880,440*len(tiles)),'white')
 for i,t in enumerate(tiles): sheet.paste(t,(0,i*440))
 sheet.save(review/f'nhom_{n:02}.jpg',quality=90)
print('Review sheets:',len(groups))
rows=[]
for split,d in anns.items():
 for im in d['images']:
  img=cv2.imread(str(data/'images'/split/im['file_name']),cv2.IMREAD_GRAYSCALE)
  if img is None: raise RuntimeError(im['file_name'])
  v=cv2.dct(cv2.resize(img,(32,32)).astype(np.float32))[:8,:8].flatten(); bits=(v[1:]>np.median(v[1:])); rows.append((split,im['file_name'],im['id'],bits))
np.savez_compressed(out/'phash_cache.npz',bits=np.array([r[3] for r in rows]),metadata=np.array([[r[0],r[1],str(r[2])] for r in rows]))
print('Hashes:',len(rows))
