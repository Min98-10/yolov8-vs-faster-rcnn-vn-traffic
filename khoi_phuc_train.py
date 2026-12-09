"""Restore train/validation YOLO labels from the saved v2 manifests."""
import argparse
import collections
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAMES = ['cam_nguoc_chieu', 'cam_dung_do', 'cam_re', 'gioi_han_toc_do', 'cam_con_lai', 'nguy_hiem', 'hieu_lenh']

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT/'datasets/vn_signs_split_v2_reviewed')
    args = parser.parse_args()
    if (args.output/'images/train').exists() or (args.output/'labels').exists() or (args.output/'data.yaml').exists():
        raise SystemExit('Training data or labels already exist; refusing to overwrite')
    raw = json.loads((args.raw/'train_traffic_sign_dataset.json').read_text(encoding='utf-8'))
    expected = json.loads((ROOT/'ket_qua_v2/split_v2_summary.json').read_text(encoding='utf-8'))
    for split in ('train', 'val'):
        names = (ROOT/f'ket_qua_v2/splits/{split}.txt').read_text(encoding='utf-8').splitlines()
        selected = set(names)
        images = sorted((im for im in raw['images'] if im['file_name'] in selected),key=lambda im:im['id'])
        if len(images) != len(names) or len(images) != expected[split]['images']: raise SystemExit(f'{split} image manifest mismatch')
        ids = {im['id'] for im in images}; seen=set(); grouped=collections.defaultdict(list)
        id_8615 = next((im['id'] for im in images if im['file_name']=='8615.png'),None)
        for ann in raw['annotations']:
            if ann['image_id'] not in ids: continue
            key=(ann['image_id'],ann['category_id'],*ann['bbox'])
            if key in seen: continue
            seen.add(key)
            if ann['image_id']==id_8615 and grouped[id_8615]: continue
            grouped[ann['image_id']].append(ann)
        annotations=[a for group in grouped.values() for a in group]
        counts=collections.Counter(str(a['category_id']) for a in annotations)
        if len(annotations)!=expected[split]['annotations'] or dict(counts)!=expected[split]['classes']:
            raise SystemExit(f'{split} annotations do not match the stored summary')
        labels=args.output/'labels'/split; labels.mkdir(parents=True)
        images_dir=args.output/'images'/split; images_dir.mkdir(parents=True,exist_ok=True)
        for im in images:
            source=args.raw/'images'/im['file_name']; dest=images_dir/im['file_name']
            if not source.is_file(): raise SystemExit(f'Missing image: {source}')
            if not dest.exists():
                dest.parent.mkdir(parents=True,exist_ok=True)
                try: os.link(source,dest)
                except OSError: shutil.copy2(source,dest)
            lines=[]
            for a in grouped[im['id']]:
                x,y,w,h=a['bbox']; W,H=im['width'],im['height']
                lines.append(f'{a["category_id"]-1} {(x+w/2)/W:.8f} {(y+h/2)/H:.8f} {w/W:.8f} {h/H:.8f}')
            (labels/(Path(im['file_name']).stem+'.txt')).write_text('\n'.join(lines)+'\n' if lines else '',encoding='utf-8')
        print(f'{split}: {len(images)} images, {len(annotations)} annotations; counts match',flush=True)
    yaml=f'path: {args.output.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n'+''.join(f'  {i}: {n}\n' for i,n in enumerate(NAMES))
    (args.output/'data.yaml').write_text(yaml,encoding='utf-8')

if __name__ == '__main__': main()
