import json, random
from pathlib import Path
from PIL import Image, ImageDraw
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'datasets/vn_signs_split_v2_reviewed'
OUT=ROOT/'kiem_tra_split_v2'
NAMES=['cam_nguoc_chieu','cam_dung_do','cam_re','gioi_han_toc_do','cam_con_lai','nguy_hiem','hieu_lenh']
rng=random.Random(42); OUT.mkdir(exist_ok=True); manifest=[]
for split,n in [('train',35),('val',15)]:
    d=json.loads((DATA/'annotations'/f'{split}.json').read_text(encoding='utf-8')); by={im['id']:[] for im in d['images']}
    for a in d['annotations']: by[a['image_id']].append(a)
    pool=d['images'][:]; rng.shuffle(pool); chosen=[]
    # Ensure every class appears, then favor small objects before random sampling.
    for c in range(1,8):
        item=next((im for im in pool if im not in chosen and any(a['category_id']==c for a in by[im['id']])),None)
        if item: chosen.append(item)
    for im in pool:
        if len(chosen)>=min(n//2,n): break
        if im not in chosen and any(a['bbox'][2]*a['bbox'][3]<1024 for a in by[im['id']]): chosen.append(im)
    for im in pool:
        if len(chosen)>=n: break
        if im not in chosen: chosen.append(im)
    folder=OUT/split; folder.mkdir(exist_ok=True)
    for im in chosen:
        with Image.open(DATA/'images'/split/im['file_name']) as src: img=src.convert('RGB')
        draw=ImageDraw.Draw(img)
        for a in by[im['id']]:
            x,y,w,h=a['bbox']; draw.rectangle((x,y,x+w,y+h),outline='red',width=3); draw.text((x,max(0,y-13)),NAMES[a['category_id']-1],fill='yellow',stroke_width=1,stroke_fill='black')
        dest=folder/(Path(im['file_name']).stem+'.jpg'); img.save(dest,quality=90)
        manifest.append({'split':split,'image_id':im['id'],'source':im['file_name'],'output':str(dest.relative_to(ROOT))})
(OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print('Created',len(manifest),'images in',OUT)

