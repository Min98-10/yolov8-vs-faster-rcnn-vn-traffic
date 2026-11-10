import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from tqdm import tqdm

RAW = Path("data/raw/traffic_train")
OUT = Path("datasets/vn_signs")
VAL_RATIO = 0.2
SEED = 42

NAMES = [
    "cam_nguoc_chieu", "cam_dung_do", "cam_re", "gioi_han_toc_do",
    "cam_con_lai", "nguy_hiem", "hieu_lenh",
]

with open(RAW / "train_traffic_sign_dataset.json", encoding="utf-8") as f:
    coco = json.load(f)

images = {im["id"]: im for im in coco["images"]}
anns = defaultdict(list)
for a in coco["annotations"]:
    anns[a["image_id"]].append(a)

# Chia train/val theo street_id de tranh ro ri du lieu
streets = sorted({im["street_id"] for im in images.values()})
random.Random(SEED).shuffle(streets)
n_val = int(len(streets) * VAL_RATIO)
val_streets = set(streets[:n_val])

# Tao thu muc
for split in ("train", "val"):
    (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

cls_count = {"train": Counter(), "val": Counter()}
size_count = {"train": Counter(), "val": Counter()}
n_img = Counter()
missing = 0

for im_id, im in tqdm(images.items(), desc="Converting"):
    split = "val" if im["street_id"] in val_streets else "train"
    src = RAW / "images" / im["file_name"]
    if not src.exists():
        missing += 1
        continue

    W, H = im["width"], im["height"]
    lines = []
    for a in anns.get(im_id, []):
        x, y, w, h = a["bbox"]
        # Cat box ra ngoai anh
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(W, x + w), min(H, y + h)
        bw, bh = x2 - x1, y2 - y1
        if bw <= 0 or bh <= 0:
            continue
        cls = a["category_id"] - 1  # COCO bat dau tu 1, YOLO tu 0
        xc, yc = (x1 + bw / 2) / W, (y1 + bh / 2) / H
        lines.append(f"{cls} {xc:.6f} {yc:.6f} {bw / W:.6f} {bh / H:.6f}")

        cls_count[split][NAMES[cls]] += 1
        area = bw * bh
        size = "small" if area < 32**2 else "medium" if area < 96**2 else "large"
        size_count[split][size] += 1

    stem = Path(im["file_name"]).stem
    shutil.copy2(src, OUT / "images" / split / im["file_name"])
    (OUT / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
    n_img[split] += 1

# Ghi data.yaml
yaml = f"path: {OUT.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n"
for i, n in enumerate(NAMES):
    yaml += f"  {i}: {n}\n"
(OUT / "data.yaml").write_text(yaml)

print("\nSo anh:", dict(n_img), "| anh bi thieu:", missing)
for split in ("train", "val"):
    print(f"\n[{split}] so box theo lop:", dict(cls_count[split]))
    print(f"[{split}] so box theo kich thuoc:", dict(size_count[split]))