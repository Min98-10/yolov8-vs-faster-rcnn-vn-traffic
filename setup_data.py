"""Install dependencies, download ZA Traffic 2020, and prepare YOLO data."""

import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
TRAIN = RAW / "traffic_train"
ANNOTATIONS = "train_traffic_sign_dataset.json"


def run(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def dataset_ready():
    annotation = TRAIN / ANNOTATIONS
    if not annotation.is_file():
        return False
    with annotation.open(encoding="utf-8") as stream:
        images = json.load(stream).get("images", [])
    return bool(images) and all(
        (TRAIN / "images" / item["file_name"]).is_file() for item in images
    )


def main():
    if sys.version_info < (3, 10):
        raise RuntimeError("Can Python 3.10 tro len.")
    os.chdir(ROOT)
    print("1/4: Cai thu vien...", flush=True)
    run("-m", "pip", "install", "kagglehub>=0.4.3", "ultralytics", "tqdm", "pillow")

    print("2/4: Kiem tra va tai du lieu Kaggle...", flush=True)
    if not dataset_ready():
        import kagglehub

        RAW.mkdir(parents=True, exist_ok=True)
        downloaded = Path(kagglehub.dataset_download(
            "phhasian0710/za-traffic-2020", output_dir=str(RAW)
        )).resolve()
        # Locate the training folder even if the archive has a wrapper folder.
        candidates = [
            p.parent for p in downloaded.rglob(ANNOTATIONS)
            if (p.parent / "images").is_dir()
        ]
        if not dataset_ready():
            if len(candidates) != 1:
                raise RuntimeError(
                    f"Khong xac dinh duoc thu muc train. Kiem tra {downloaded}"
                )
            source = candidates[0].resolve()
            TRAIN.mkdir(parents=True, exist_ok=True)
            for name in ("images", ANNOTATIONS):
                src = (source / name).resolve()
                dst = (TRAIN / name).resolve()
                if src == dst:
                    continue
                if not src.is_relative_to(RAW.resolve()) or not dst.is_relative_to(RAW.resolve()):
                    raise RuntimeError("Duong dan du lieu nam ngoai data/raw.")
                if dst.exists():
                    raise RuntimeError(f"Da co {dst}; khong ghi de. Hay kiem tra du lieu.")
                src.rename(dst)
        if not dataset_ready():
            raise RuntimeError("Du lieu thieu anh hoac nhan; chua the chuyen sang YOLO.")
    else:
        print("Da co du anh va nhan, bo qua tai lai.", flush=True)

    print("3/4: Chuyen nhan COCO sang YOLO...", flush=True)
    run("convert_to_yolo.py")
    print("4/4: Tao 5 anh kiem tra nhan...", flush=True)
    run("check_labels.py")
    print("Hoan tat! Xem anh trong check/.")
    print("Khi muon huan luyen: python train_yolov8.py")


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        print(f"\nDung cai dat: {error}", file=sys.stderr)
        sys.exit(1)
