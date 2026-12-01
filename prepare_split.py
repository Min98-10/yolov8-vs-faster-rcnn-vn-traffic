import collections, copy, json, math, os, random, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'data/raw/traffic_train'
OUT = ROOT / 'datasets/vn_signs_split_v1'
SEED = 42
NAMES = ['cam_nguoc_chieu','cam_dung_do','cam_re','gioi_han_toc_do','cam_con_lai','nguy_hiem','hieu_lenh']

def main():
    if OUT.exists():
        raise SystemExit(f'Output already exists: {OUT}; choose a new output path to avoid mixing splits.')
    data = json.loads((RAW / 'train_traffic_sign_dataset.json').read_text(encoding='utf-8'))
    images = {x['id']: x for x in data['images']}
    if len(images) != len(data['images']): raise ValueError('Duplicate image IDs')
    categories = sorted(c['id'] for c in data['categories'])
    if categories != list(range(1,8)): raise ValueError(f'Unexpected category IDs: {categories}')
    if any(not (RAW/'images'/im['file_name']).is_file() for im in images.values()): raise ValueError('Missing image')
    if len({Path(im['file_name']).stem for im in images.values()}) != len(images): raise ValueError('Duplicate filename stems')
    cleaned=[]; seen={}; removed=[]; per_image=collections.defaultdict(list)
    for ann in data['annotations']:
        im=images[ann['image_id']]; x,y,w,h=ann['bbox']; key=(ann['image_id'],ann['category_id'],x,y,w,h)
        if ann['category_id'] not in categories or w<=0 or h<=0 or x<0 or y<0 or x+w>im['width'] or y+h>im['height']:
            raise ValueError(f'Invalid annotation: {ann["id"]}; review before proceeding')
        if key in seen:
            removed.append({'removed_id':ann['id'],'kept_id':seen[key]}); continue
        seen[key]=ann['id']; cleaned.append(ann); per_image[ann['image_id']].append(ann)
    groups=collections.defaultdict(list)
    for im in images.values(): groups[im['street_id']].append(im)
    streets=sorted(groups); rng=random.Random(SEED)
    if len(streets)<3: raise ValueError('At least three streets required')
    stats={s:collections.Counter(a['category_id'] for im in groups[s] for a in per_image[im['id']]) for s in streets}
    total=collections.Counter(a['category_id'] for a in cleaned); n=len(images)
    def score(part):
        result=0
        for name,target in [('train',.8),('val',.1),('test',.1)]:
            ids=part[name]; c=sum((stats[s] for s in ids),collections.Counter()); count=sum(len(groups[s]) for s in ids)
            result += 4*((count/n-target)/target)**2
            result += sum(((c[k]/total[k]-target)/target)**2 for k in categories)/len(categories)
            result += sum(10 for k in categories if not c[k])
        return result
    best=None
    for _ in range(15000):
        order=streets[:]; rng.shuffle(order)
        # Group counts are approximate; optimize image and class proportions over candidate assignments.
        nv=max(1,round(len(order)*.1)); nt=max(1,round(len(order)*.1))
        part={'val':order[:nv], 'test':order[nv:nv+nt], 'train':order[nv+nt:]}
        value=score(part)
        if best is None or value<best[0]: best=(value,part)
    part=best[1]; assignments={s:k for k,ss in part.items() for s in ss}
    OUT.mkdir(parents=True)
    (OUT/'annotations').mkdir(); (OUT/'splits').mkdir()
    summary={'seed':SEED,'method':'15000 seeded random group candidates; optimize image and class proportions','removed_duplicate_boxes':len(removed),'splits':{}}
    (OUT/'duplicate_annotations.json').write_text(json.dumps(removed,indent=2),encoding='utf-8')
    for split in ('train','val','test'):
        ims=sorted((im for im in images.values() if assignments[im['street_id']]==split),key=lambda x:x['id']); ids={im['id'] for im in ims}
        aa=[a for a in cleaned if a['image_id'] in ids]
        subset={k:copy.deepcopy(v) for k,v in data.items() if k not in ('images','annotations')}; subset.update(images=ims,annotations=aa)
        (OUT/'annotations'/f'{split}.json').write_text(json.dumps(subset,ensure_ascii=False),encoding='utf-8')
        (OUT/'splits'/f'{split}.txt').write_text('\n'.join(im['file_name'] for im in ims)+'\n',encoding='utf-8')
        idir=OUT/'images'/split; ldir=OUT/'labels'/split; idir.mkdir(parents=True); ldir.mkdir(parents=True)
        for im in ims:
            source=RAW/'images'/im['file_name']; dest=idir/im['file_name']; dest.parent.mkdir(parents=True,exist_ok=True)
            try: os.link(source,dest)
            except OSError: shutil.copy2(source,dest)
            lines=[]
            for a in per_image[im['id']]:
                x,y,w,h=a['bbox']; W,H=im['width'],im['height']
                lines.append(f'{a["category_id"]-1} {(x+w/2)/W:.8f} {(y+h/2)/H:.8f} {w/W:.8f} {h/H:.8f}')
            (ldir/(Path(im['file_name']).stem+'.txt')).write_text('\n'.join(lines)+'\n' if lines else '',encoding='utf-8')
        c=collections.Counter(a['category_id'] for a in aa)
        summary['splits'][split]={'images':len(ims),'annotations':len(aa),'streets':sorted(part[split]),'class_counts':dict(sorted(c.items()))}
    yaml=f'path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n'+''.join(f'  {i}: {name}\n' for i,name in enumerate(NAMES))
    (OUT/'data.yaml').write_text(yaml,encoding='utf-8')
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=True,indent=2))
if __name__=='__main__': main()
