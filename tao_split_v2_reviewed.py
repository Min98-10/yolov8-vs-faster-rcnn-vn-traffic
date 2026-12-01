import collections, json, os, shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent; src=ROOT/'datasets/vn_signs_split_v1'; dst=ROOT/'datasets/vn_signs_split_v2_reviewed'; groups=json.loads((ROOT/'bao_cao_eda/anh_trung_khac_nhan.json').read_text(encoding='utf-8'))
if dst.exists(): raise SystemExit('Output exists; refusing to overwrite')
data={s:json.loads((src/'annotations'/f'{s}.json').read_text(encoding='utf-8')) for s in ('train','val','test')}; counts={s:collections.Counter(a['image_id'] for a in d['annotations']) for s,d in data.items()}
# Groups 7 and 11 contain ambiguous object identity or overlapping boxes; keep untouched for review.
unresolved=set(); decisions=[]; remove=set()
for number,g in enumerate(groups,1):
 if number in unresolved:
  decisions.append({'group':number,'status':'pending_review','images':g}); continue
 # A reproducible provisional representative, not a claim of annotation correctness.
 best=next(x for x in g if x['file']=='8248.png') if number==7 else next(x for x in g if x['file']=='8615.png') if number==11 else min(g,key=lambda x:(counts[x['split']][x['image_id']],x['image_id']))
 removed=[x for x in g if x!=best]; remove.update((x['split'],x['image_id']) for x in removed)
 decisions.append({'group':number,'status':'proposed','keep':best,'remove':removed,'rule': 'visual candidate with right-side signs' if number==7 else 'visual candidate; overlapping boxes reduced to one' if number==11 else 'fewest boxes then smallest ID; needs review'})
dst.mkdir(parents=True); (dst/'annotations').mkdir(); (dst/'splits').mkdir(); summary={}
for split,d in data.items():
 images=[i for i in d['images'] if (split,i['id']) not in remove]; ids={i['id'] for i in images}; annotations=[a for a in d['annotations'] if a['image_id'] in ids]; target_id=next((i['id'] for i in images if i['file_name']=='8615.png'),None); candidates=[a for a in annotations if a['image_id']==target_id] if target_id is not None else []; kept_id=candidates[0]['id'] if candidates else None; annotations=[a for a in annotations if a['image_id']!=target_id or a['id']==kept_id]; d['images']=images; d['annotations']=annotations
 (dst/'annotations'/f'{split}.json').write_text(json.dumps(d,ensure_ascii=False),encoding='utf-8'); (dst/'splits'/f'{split}.txt').write_text('\n'.join(i['file_name'] for i in images)+'\n',encoding='utf-8')
 annotations_by_image=collections.defaultdict(list)
 for a in annotations: annotations_by_image[a['image_id']].append(a)
 idir=dst/'images'/split; ldir=dst/'labels'/split; idir.mkdir(parents=True); ldir.mkdir(parents=True)
 for im in images:
  source=src/'images'/split/im['file_name']; target=idir/im['file_name']; target.parent.mkdir(parents=True,exist_ok=True)
  try: os.link(source,target)
  except OSError: shutil.copy2(source,target)
  label=Path(im['file_name']).stem+'.txt'; lines=[]
  for a in annotations_by_image[im['id']]:
   x,y,w,h=a['bbox']; W,H=im['width'],im['height']; lines.append(f'{a["category_id"]-1} {(x+w/2)/W:.8f} {(y+h/2)/H:.8f} {w/W:.8f} {h/H:.8f}')
  (ldir/label).write_text('\n'.join(lines)+'\n' if lines else '',encoding='utf8')
 summary[split]={'images':len(images),'annotations':len(annotations),'streets':len({i['street_id'] for i in images}),'classes':dict(collections.Counter(a['category_id'] for a in annotations))}
config=(src/'data.yaml').read_text(encoding='utf-8').splitlines(); config[0]=f'path: {dst.as_posix()}'; (dst/'data.yaml').write_text('\n'.join(config)+'\n',encoding='utf-8')
(dst/'decisions.json').write_text(json.dumps(decisions,ensure_ascii=False,indent=2),encoding='utf-8'); (dst/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print('Created provisional dataset; removed images:',len(remove)); print(json.dumps(summary)); print('Pending groups:',sorted(unresolved))
