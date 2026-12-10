"""Run a matched YOLOv8s resolution pair, or bounded smoke tests; never silently reduce batch."""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
DATA = ROOT / 'datasets/vn_signs_split_v2_reviewed/data.yaml'
WEIGHTS = ROOT / 'yolov8s.pt'

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--resume', choices=['640', '1280'])
    p.add_argument('--size', type=int, choices=[640, 1280])
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--workers', type=int, default=4, help='DataLoader workers; use 0 if system RAM is insufficient')
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable; CPU training disabled.')
    if not DATA.exists() or not WEIGHTS.exists():
        raise SystemExit(f'Missing dataset or pretrained weights: {DATA}, {WEIGHTS}')
    if args.batch < 1:
        raise SystemExit('Batch must be positive.')
    sizes = [int(args.resume)] if args.resume else ([args.size] if args.size else [640, 1280])
    for size in sizes:
        label = ('smoke_' if args.smoke else 'yolo') + str(size)
        folder = OUT / 'logs' / label
        checkpoint = folder / 'weights' / 'last.pt'
        if args.resume and not checkpoint.exists():
            raise SystemExit(f'Missing resume checkpoint: {checkpoint}')
        if not args.resume and folder.exists():
            raise SystemExit(f'Refusing to overwrite existing run: {folder}')
        model = YOLO(str(checkpoint if args.resume else WEIGHTS))
        def enforce_batch(trainer):
            if trainer.batch_size != args.batch:
                raise RuntimeError(f'Batch changed from {args.batch} to {trainer.batch_size}; aborting rather than continuing unmatched.')
        model.add_callback('on_train_batch_start', enforce_batch)
        t = time.time()
        if args.resume:
            model.train(resume=True, device=0, workers=args.workers)
        else:
            model.train(data=str(DATA), imgsz=size, epochs=1 if args.smoke else 100,
                        fraction=0.01 if args.smoke else 1.0, batch=args.batch, seed=42,
                        device=0, workers=args.workers, patience=20, fliplr=0.0,
                        optimizer='AdamW', lr0=0.000909, momentum=0.9,
                        weight_decay=0.0005, nbs=64, deterministic=True, amp=True,
                        save_period=-1 if args.smoke else 5, project=str(OUT/'logs'),
                        name=label, exist_ok=False)
        (folder / 'wall_time.json').write_text(json.dumps({'seconds': time.time()-t, 'smoke':args.smoke}, indent=2), encoding='utf-8')
        if model.trainer.batch_size != args.batch:
            raise RuntimeError('Batch changed; invalid run.')

if __name__ == '__main__':
    main()
