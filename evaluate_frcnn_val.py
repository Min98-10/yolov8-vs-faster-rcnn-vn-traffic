"""Export validation predictions from a Faster R-CNN checkpoint (default: baseline F1)."""
import argparse
from pathlib import Path

import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from train_fasterrcnn import ROOT, TrafficDataset, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'experiments/F1_fasterrcnn_v2/best.pt')
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'experiments/compare_yolo_frcnn_val/fasterrcnn_predictions.json')
    parser.add_argument('--limit-val', type=int, help='Only for smoke testing')
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f'Output exists: {args.output}; choose a new --output')
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Same inference settings as train_fasterrcnn.py: seven sign classes plus background.
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, box_score_thresh=.001,
                                    box_detections_per_img=100, min_size=800, max_size=1333)
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, 8)
    model.load_state_dict(checkpoint['model'])
    model.cuda()
    print('Checkpoint epoch:', checkpoint['epoch'], flush=True)
    evaluate(model, TrafficDataset('val', args.limit_val), torch.device('cuda'), 2, 0, args.output)


if __name__ == '__main__':
    main()
