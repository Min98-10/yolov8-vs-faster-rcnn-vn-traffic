import argparse

from ultralytics import YOLO

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="0", help="GPU index or cpu")
    args = parser.parse_args()
    model = YOLO("yolov8s.pt")
    model.train(
        data="datasets/vn_signs/data.yaml",
        epochs=100,
        imgsz=1280,
        batch=8,
        device=args.device,
        workers=4,
        patience=20,
        fliplr=0.0,
        name="yolov8s_1280",
    )
