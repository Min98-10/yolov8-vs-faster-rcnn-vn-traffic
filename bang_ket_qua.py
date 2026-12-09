"""Rebuild the main validation table from archived COCOeval metrics."""

import json
from pathlib import Path


def main():
    directory = Path(__file__).resolve().parent / "ket_qua_v2"
    columns = ("AP50", "AP50_95", "AP_small", "AP_medium", "AP_large")
    print("| Model | AP50 (%) | AP50:95 (%) | AP small (%) | AP medium (%) | AP large (%) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for model, key in (
        ("YOLOv8s 640", "yolo640"),
        ("YOLOv8s 1280", "yolo1280"),
        ("Faster R-CNN", "fasterrcnn"),
    ):
        source = directory / f"{key}_val_metrics.json"
        metrics = json.loads(source.read_text(encoding="utf-8"))["metrics"]
        values = " | ".join(f"{metrics[column] * 100:.2f}" for column in columns)
        print(f"| {model} | {values} |")


if __name__ == "__main__":
    main()
