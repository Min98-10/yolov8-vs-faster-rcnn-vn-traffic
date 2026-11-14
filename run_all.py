"""Prepare the dataset and train YOLO using the current Python environment."""

import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent


def main():
    os.chdir(ROOT)
    print("Buoc 1/2: Cai thu vien va chuan bi du lieu...", flush=True)
    subprocess.run([sys.executable, "setup_data.py"], check=True)

    import torch

    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"Buoc 2/2: Huan luyen tren {device}...", flush=True)
    if device == "cpu":
        print("Khong tim thay CUDA; huan luyen bang CPU co the rat cham.", flush=True)
    subprocess.run([sys.executable, "train_yolov8.py", "--device", device], check=True)
    print("Hoan tat! Xem duong dan ket qua huan luyen o tren.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        print(f"Quy trinh dung vi lenh that bai (ma {error.returncode}).", file=sys.stderr)
        sys.exit(error.returncode or 1)
    except KeyboardInterrupt:
        print("\nDa dung quy trinh.", file=sys.stderr)
        sys.exit(130)
