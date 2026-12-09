"""Rebuild reviewed v2 validation from raw COCO data and saved split manifest."""
import argparse
import collections
import copy
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True, help='Folder containing images/ and train_traffic_sign_dataset.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'datasets/vn_signs_split_v2_reviewed')
    args = parser.parse_args()
    if args.output.exists(): raise SystemExit(f'Output exists: {args.output}')
    raw = json.loads((args.raw / 'train_traffic_sign_dataset.json').read_text(encoding='utf-8'))
    names = (ROOT / 'ket_qua_v2/splits/val.txt').read_text(encoding='utf-8').splitlines()
    selected = set(names)
    images = sorted((i for i in raw['images'] if i['file_name'] in selected), key=lambda i: i['id'])
    if len(images) != len(selected) or len(images) != len(names): raise SystemExit('Manifest does not match raw image names uniquely')
    ids = {i['id'] for i in images}
    seen = set(); annotations = []; first_8615 = None
    image_8615 = next((i['id'] for i in images if i['file_name'] == '8615.png'), None)
    for ann in raw['annotations']:
        if ann['image_id'] not in ids: continue
        key = (ann['image_id'], ann['category_id'], *ann['bbox'])
        if key in seen: continue
        seen.add(key)
        if ann['image_id'] == image_8615:
            if first_8615 is not None: continue
            first_8615 = ann['id']
        annotations.append(ann)
    expected = json.loads((ROOT/'ket_qua_v2/split_v2_summary.json').read_text(encoding='utf-8'))['val']
    counts = collections.Counter(str(a['category_id']) for a in annotations)
    if len(images) != expected['images'] or len(annotations) != expected['annotations'] or dict(counts) != expected['classes']:
        raise SystemExit(f'Counts do not match stored v2 summary: images={len(images)} annotations={len(annotations)} classes={dict(counts)}')
    missing = [i['file_name'] for i in images if not (args.raw/'images'/i['file_name']).is_file()]
    if missing: raise SystemExit(f'Missing {len(missing)} images; first: {missing[0]}')
    dataset = {k: copy.deepcopy(v) for k, v in raw.items() if k not in ('images', 'annotations')}
    dataset.update(images=images, annotations=annotations)
    idir = args.output/'images'/'val'; idir.mkdir(parents=True)
    (args.output/'annotations').mkdir()
    (args.output/'annotations'/'val.json').write_text(json.dumps(dataset,ensure_ascii=False),encoding='utf-8')
    for im in images:
        source = args.raw/'images'/im['file_name']; target = idir/im['file_name']
        target.parent.mkdir(parents=True, exist_ok=True)
        try: os.link(source, target)
        except OSError: shutil.copy2(source, target)
    print(f'Restored {len(images)} validation images and {len(annotations)} annotations; counts match stored summary.')
    print('Matching counts do not establish byte-for-byte identity with the original v2 dataset.')

if __name__ == '__main__': main()
