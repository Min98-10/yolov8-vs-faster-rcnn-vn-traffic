"""Compare full-image, tiled and merged YOLO inference on validation v2.

Every variant is built from the same raw detections of one checkpoint:
  full       whole image only
  tileN      N-pixel tiles only (same method as demo_the_anh.py)
  unionN     all full-image boxes + all tile boxes, then class-aware NMS
  by_sizeN   medium/large boxes from the full image, small boxes from tiles, then NMS
"Small" is the COCO definition (area < 32^2 pixels in the original image).
Test data is never used here.
"""
import argparse
import contextlib
import hashlib
import io
import json
import time
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pycocotools.cocoeval import COCOeval

from demo_the_anh import nms, predict, starts
from so_sanh_mat_can_bang import load_gt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'datasets/vn_signs_split_v2_reviewed'
SMALL = 32 ** 2
METRICS = (('mAP50:95', 0), ('mAP50', 1), ('AP nhỏ', 3), ('AP vừa', 4), ('AP lớn', 5))


def is_small(b):
    return (b[2] - b[0]) * (b[3] - b[1]) < SMALL


def label(name):
    for key, text in (('full', 'Ảnh nguyên'), ('tile', 'Chỉ tiling '), ('union', 'Gộp tất cả '), ('by_size', 'Gộp theo kích thước ')):
        if name.startswith(key):
            return text + name[len(key):]
    return name


def mean_ap(ev, area):
    p = ev.eval['precision'][:, :, :, area, -1]
    per_class = [v[v > -1].mean() for v in np.moveaxis(p, 2, 0) if (v > -1).any()]
    return np.mean(per_class) * 100


def bootstrap(evaluators, rounds, seed):
    """Paired image bootstrap of (variant - full) for overall and small AP."""
    grids = {}
    for name, ev in evaluators.items():
        p = ev.params
        grid = np.empty(len(ev.evalImgs), dtype=object)
        grid[:] = ev.evalImgs
        grids[name] = grid.reshape(len(p.catIds), len(p.areaRng), len(p.imgIds))[:, :2]  # areas: all, small
        for q in (p, ev._paramsEval):
            q.areaRng, q.areaRngLbl = q.areaRng[:2], q.areaRngLbl[:2]
    rng = np.random.default_rng(seed)
    n = len(evaluators['full'].params.imgIds)
    deltas = {name: [] for name in evaluators if name != 'full'}
    for _ in range(rounds):
        pick = rng.integers(0, n, n)
        score = {}
        for name, ev in evaluators.items():
            ev.evalImgs = grids[name][:, :, pick].reshape(-1).tolist()
            ev.accumulate()
            score[name] = np.array([mean_ap(ev, 0), mean_ap(ev, 1)])
        for name in deltas:
            deltas[name].append(score[name] - score['full'])
    return {name: np.percentile(np.array(d), [2.5, 97.5], axis=0).T.tolist() for name, d in deltas.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--weights', type=Path, default=ROOT / 'experiments/Y2_v2_yolov8s_1280/weights/best.pt')
    parser.add_argument('--tiles', type=int, nargs='+', default=[640, 960])
    parser.add_argument('--overlap', type=float, default=.2)
    parser.add_argument('--device', default='0')
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--limit', type=int, default=0, help='Use only the first N images (smoke test)')
    parser.add_argument('--bootstrap', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--predictions', type=Path, default=ROOT / 'experiments/tiling_yolo1280', help='New directory for raw predictions')
    parser.add_argument('--output', type=Path, default=ROOT / 'ket_qua_v2/tiling_yolo1280')
    args = parser.parse_args()
    if args.predictions.exists():
        parser.error(f'{args.predictions} already exists; choose a new directory')

    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO
    model = YOLO(str(args.weights))
    with contextlib.redirect_stdout(io.StringIO()):
        gt = load_gt(DATA / 'annotations/val.json')
    names = {c['id']: c['name'] for c in gt.dataset['categories']}
    plain = lambda s: unicodedata.normalize('NFD', s.lower().replace('đ', 'd')).encode('ascii', 'ignore').decode().replace('_', ' ').replace(' va ', ' ')
    if {k + 1: plain(v) for k, v in model.names.items()} != {k: plain(v) for k, v in names.items()}:
        raise SystemExit(f'Class order differs: {model.names} vs {names}')
    images = gt.dataset['images'][:args.limit or None]
    cfg = lambda tile: SimpleNamespace(tile=tile, overlap=args.overlap, imgsz=1280, conf=.001, iou=.7, max_det=100, device=args.device)
    read = lambda im: cv2.imread(str(DATA / 'images/val' / im['file_name']))

    for im in images[:args.warmup]:
        frame = read(im)
        for tile in (0, *args.tiles):
            predict(model, frame, cfg(tile))

    results, seconds = {}, {}
    def add(name, im, boxes, t):
        seconds.setdefault(name, []).append(t)
        results.setdefault(name, []).extend(
            dict(image_id=im['id'], category_id=b[5] + 1, bbox=[b[0], b[1], b[2] - b[0], b[3] - b[1]], score=b[4]) for b in boxes)

    for i, im in enumerate(images, 1):
        frame = read(im)
        t = time.perf_counter()
        full = predict(model, frame, cfg(0))
        t_full = time.perf_counter() - t
        add('full', im, full, t_full)
        for tile in args.tiles:
            t = time.perf_counter()
            tiled = predict(model, frame, cfg(tile))
            t_tile = time.perf_counter() - t
            add(f'tile{tile}', im, tiled, t_tile)
            t = time.perf_counter()
            boxes = nms(full + tiled, .7, 100)
            add(f'union{tile}', im, boxes, t_full + t_tile + time.perf_counter() - t)
            t = time.perf_counter()
            boxes = nms([b for b in full if not is_small(b)] + [b for b in tiled if is_small(b)], .7, 100)
            add(f'by_size{tile}', im, boxes, t_full + t_tile + time.perf_counter() - t)
        if i % 50 == 0:
            print(f'{i}/{len(images)} images', flush=True)

    args.predictions.mkdir(parents=True)
    for name, rows in results.items():
        (args.predictions / f'{name}.json').write_text(json.dumps(rows), encoding='utf-8')

    evaluators, table = {}, {}
    with contextlib.redirect_stdout(io.StringIO()):
        for name, rows in results.items():
            ev = COCOeval(gt, gt.loadRes(rows), 'bbox')
            ev.params.imgIds = sorted(im['id'] for im in images)
            ev.evaluate(); ev.accumulate(); ev.summarize()
            evaluators[name] = ev
            table[name] = {m: float(ev.stats[k] * 100) for m, k in METRICS}
            table[name]['ms'] = float(np.mean(seconds[name]) * 1000)
        ci = bootstrap(evaluators, args.bootstrap, args.seed)
    for name, (overall, small) in ci.items():
        table[name]['delta_mAP_ci95'], table[name]['delta_small_ci95'] = overall, small

    args.output.mkdir(parents=True, exist_ok=True)
    width, height = images[0]['width'], images[0]['height']
    settings = dict(weights=str(args.weights.relative_to(ROOT)) if args.weights.is_relative_to(ROOT) else str(args.weights),
                    sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(), images=len(images), imgsz=1280, conf=.001, nms_iou=.7,
                    max_det=100, overlap=args.overlap, warmup=args.warmup, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                    ultralytics=ultralytics.__version__, bootstrap=args.bootstrap, seed=args.seed,
                    tiles_per_image={t: len(starts(width, t, args.overlap)) * len(starts(height, t, args.overlap)) for t in args.tiles},
                    timing='Mean per image after reading, includes NMS and merging, batch 1, after warm-up')
    (args.output / 'ket_qua.json').write_text(json.dumps(dict(settings=settings, results=table), indent=2, ensure_ascii=False), encoding='utf-8')

    num = lambda v, sign='': f'{v:{sign}.2f}'.replace('.', ',')
    span = lambda v: f"[{num(v[0], '+')}; {num(v[1], '+')}]"
    heads = [m for m, _ in METRICS]
    lines = ['| Cách chạy | ' + ' | '.join(heads) + ' | ms/ảnh |', '|---' + '|---:' * (len(heads) + 1) + '|']
    lines += [f'| {label(n)} | ' + ' | '.join(num(r[h]) for h in heads) + f" | {num(r['ms'])} |" for n, r in table.items()]
    lines += ['', '| So với ảnh nguyên | Δ mAP50:95 | Khoảng 95% | Δ AP nhỏ | Khoảng 95% |', '|---|---:|---:|---:|---:|']
    base = table['full']
    for n, r in table.items():
        if n != 'full':
            lines.append(f"| {label(n)} | {num(r['mAP50:95'] - base['mAP50:95'], '+')} | {span(r['delta_mAP_ci95'])} | {num(r['AP nhỏ'] - base['AP nhỏ'], '+')} | {span(r['delta_small_ci95'])} |")
    text = '\n'.join(lines)
    (args.output / 'bang_so_sanh.md').write_text(
        f'# Ảnh nguyên, tiling và gộp trên YOLOv8s 1280\n\n{len(images)} ảnh validation v2. Khoảng 95%: bootstrap theo ảnh ({args.bootstrap} lượt), '
        'chưa tính phụ thuộc theo tuyến đường.\n\n' + text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
