"""YOLO validation comparison with optional tiling, or annotated video demo."""
import argparse
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path


def starts(length, tile, overlap):
    if length <= tile:
        return [0]
    step = max(1, round(tile * (1 - overlap)))
    values = list(range(0, length - tile + 1, step))
    if values[-1] != length - tile:
        values.append(length - tile)
    return values


def nms(boxes, threshold, limit):
    """Class-aware NMS for rows [x1,y1,x2,y2,score,class]."""
    boxes = sorted(boxes, key=lambda b: b[4], reverse=True)
    kept = []
    while boxes and len(kept) < limit:
        best = boxes.pop(0)
        kept.append(best)
        remaining = []
        for b in boxes:
            if b[5] != best[5]:
                remaining.append(b)
                continue
            inter = max(0, min(best[2], b[2]) - max(best[0], b[0])) * max(0, min(best[3], b[3]) - max(best[1], b[1]))
            union = (best[2] - best[0]) * (best[3] - best[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
            if not union or inter / union <= threshold:
                remaining.append(b)
        boxes = remaining
    return kept


def predict(model, frame, args):
    height, width = frame.shape[:2]
    regions = [(0, 0, width, height)]
    if args.tile:
        regions = [(x, y, min(x + args.tile, width), min(y + args.tile, height))
                   for y in starts(height, args.tile, args.overlap)
                   for x in starts(width, args.tile, args.overlap)]
    boxes = []
    for x, y, x2, y2 in regions:
        result = model.predict(frame[y:y2, x:x2], imgsz=args.imgsz, conf=args.conf,
                               iou=args.iou, max_det=args.max_det, device=args.device, verbose=False)[0]
        for a, b, c, d, score, cls in result.boxes.data.cpu().tolist():
            a, c = max(0, min(x2 - x, a)) + x, max(0, min(x2 - x, c)) + x
            b, d = max(0, min(y2 - y, b)) + y, max(0, min(y2 - y, d)) + y
            if c > a and d > b:
                boxes.append([a, b, c, d, score, int(cls)])
    return nms(boxes, args.iou, args.max_det) if args.tile else boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New output directory; never overwritten')
    parser.add_argument('--device', default='cpu', help='cpu or GPU index, e.g. 0')
    parser.add_argument('--imgsz', type=int, default=1280)
    parser.add_argument('--conf', type=float, default=0.001)
    parser.add_argument('--iou', type=float, default=0.7)
    parser.add_argument('--max-det', type=int, default=100)
    parser.add_argument('--tile', type=int, default=0, help='Tile side in pixels; 0 means full frame')
    parser.add_argument('--overlap', type=float, default=0.2)
    sub = parser.add_subparsers(dest='mode', required=True)
    val = sub.add_parser('val')
    val.add_argument('--annotations', type=Path, required=True)
    val.add_argument('--images', type=Path, required=True)
    video = sub.add_parser('video')
    video.add_argument('--source', type=Path, required=True)
    video.add_argument('--max-frames', type=int, default=0, help='Stop after this many frames; 0 means full video')
    args = parser.parse_args()
    if not args.weights.is_file(): parser.error(f'Checkpoint not found: {args.weights}')
    if args.output.exists(): parser.error('Output already exists; select a new directory')
    if args.imgsz <= 0 or args.tile < 0 or args.max_det <= 0 or not 0 <= args.overlap < 1 or not 0 <= args.conf <= 1 or not 0 <= args.iou <= 1:
        parser.error('Invalid size, threshold, overlap or max-det')
    if args.mode == 'val' and (not args.annotations.is_file() or not args.images.is_dir()): parser.error('Missing annotations or image directory')
    if args.mode == 'video' and not args.source.is_file(): parser.error('Video not found')
    if args.mode == 'video' and args.max_frames < 0: parser.error('max-frames must be nonnegative')
    try:
        import cv2
        import torch
        import ultralytics
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(f'Missing dependency: {exc}. See README.md.')
    model = YOLO(str(args.weights))
    args.output.mkdir(parents=True)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings.update(python=platform.python_version(), torch=torch.__version__, ultralytics=ultralytics.__version__, opencv=cv2.__version__, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                    checkpoint_sha256=hashlib.file_digest(args.weights.open('rb'), 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(args.weights.read_bytes()).hexdigest())
    (args.output / 'settings.json').write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding='utf-8')
    times = []
    if args.mode == 'val':
        dataset = json.loads(args.annotations.read_text(encoding='utf-8'))
        categories = {c['id'] for c in dataset['categories']}
        if categories != set(range(1, len(model.names) + 1)):
            raise SystemExit('COCO category IDs must correspond to YOLO class IDs + 1; verify mapping.')
        predictions = []
        for index, image in enumerate(dataset['images'], 1):
            path = args.images / image['file_name']
            frame = cv2.imread(str(path))
            if frame is None: raise SystemExit(f'Cannot read image: {path}')
            start = time.perf_counter()
            boxes = predict(model, frame, args)
            times.append(time.perf_counter() - start)
            for x1, y1, x2, y2, score, cls in boxes:
                predictions.append(dict(image_id=image['id'], category_id=cls + 1, bbox=[x1, y1, x2-x1, y2-y1], score=score))
            if index % 50 == 0: print(f'{index}/{len(dataset["images"])} images', flush=True)
        (args.output / 'predictions.json').write_text(json.dumps(predictions), encoding='utf-8')
    else:
        cap = cv2.VideoCapture(str(args.source))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not cap.isOpened() or fps <= 0 or width <= 0 or height <= 0: raise SystemExit('Cannot open video or read video properties')
        writer = cv2.VideoWriter(str(args.output / 'demo.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
        if not writer.isOpened(): raise SystemExit('Cannot create output video')
        try:
            while True:
                ok, frame = cap.read()
                if not ok: break
                start = time.perf_counter()
                boxes = predict(model, frame, args)
                for x1, y1, x2, y2, score, cls in boxes:
                    p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
                    cv2.rectangle(frame, p1, p2, (0, 255, 0), 2)
                    cv2.putText(frame, f'{model.names[cls]} {score:.2f}', (p1[0], max(15, p1[1]-5)), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 1)
                writer.write(frame)
                times.append(time.perf_counter() - start)
                if args.max_frames and len(times) >= args.max_frames: break
        finally:
            cap.release()
            writer.release()
    if not times: raise SystemExit('No images or frames processed')
    metrics = dict(items=len(times), mean_ms=statistics.mean(times)*1000, fps=len(times)/sum(times), timing='Per item: prediction and CPU output; video also includes drawing and encoding. Excludes image/video reading and warmup; first item included.')
    (args.output / 'timing.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
