"""Detect traffic signs in a local image and return boxes, labels and scores."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / "demo/checkpoints/yolov8s_1280.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Local dashcam image")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--output", type=Path, help="Optional annotated image path")
    args = parser.parse_args()
    for path in (args.image, args.weights):
        if not path.is_file():
            parser.error(f"File not found: {path}. Run demo/tai_trong_so.py to download the default weights.")
    if args.imgsz < 1 or not 0 <= args.conf <= 1:
        parser.error("--imgsz must be positive and --conf must be between 0 and 1")
    if args.output and args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    from ultralytics import YOLO

    result = YOLO(str(args.weights.resolve())).predict(
        str(args.image.resolve()), device=args.device, imgsz=args.imgsz,
        conf=args.conf, verbose=False,
    )[0]
    detections = [
        {"bbox_xyxy": box, "label": result.names[int(category)], "confidence": score}
        for box, category, score in zip(
            result.boxes.xyxy.cpu().tolist(),
            result.boxes.cls.cpu().tolist(),
            result.boxes.conf.cpu().tolist(),
        )
    ]
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.save(filename=str(args.output))
    print(json.dumps(detections, indent=2))


if __name__ == "__main__":
    main()
