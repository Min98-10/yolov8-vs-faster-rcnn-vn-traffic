"""Train YOLOv8s 1280-pixel experiment on the shared v2 split."""
import argparse
from pathlib import Path
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--weights', default='yolov8s.pt', help='COCO-pretrained YOLOv8s weights')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--device', default='0')
    args = p.parse_args()
    if args.device != 'cpu' and not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable. Install CUDA PyTorch or specify --device cpu.')
    YOLO(args.weights).train(data=str(ROOT/'datasets/vn_signs_split_v2_reviewed/data.yaml'), imgsz=1280,
        epochs=args.epochs, batch=args.batch, seed=42, device=args.device, workers=4,
        patience=20, fliplr=0.0, project=str(ROOT/'experiments'), name='Y2_v2_yolov8s_1280',
        exist_ok=False)

if __name__ == '__main__':
    main()
