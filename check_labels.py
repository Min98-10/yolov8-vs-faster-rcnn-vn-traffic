import random
from pathlib import Path
from PIL import Image, ImageDraw

OUT = Path("datasets/vn_signs")
NAMES = ["cam_nguoc_chieu", "cam_dung_do", "cam_re", "gioi_han_toc_do",
         "cam_con_lai", "nguy_hiem", "hieu_lenh"]

imgs = list((OUT / "images" / "train").iterdir())
random.seed(0)
Path("check").mkdir(exist_ok=True)

for p in random.sample(imgs, 5):
    im = Image.open(p).convert("RGB")
    W, H = im.size
    d = ImageDraw.Draw(im)
    lab = OUT / "labels" / "train" / (p.stem + ".txt")
    for line in lab.read_text().splitlines():
        if not line.strip():
            continue
        c, xc, yc, w, h = line.split()
        c = int(c)
        xc, yc, w, h = float(xc), float(yc), float(w), float(h)
        x1, y1 = (xc - w / 2) * W, (yc - h / 2) * H
        x2, y2 = (xc + w / 2) * W, (yc + h / 2) * H
        d.rectangle([x1, y1, x2, y2], outline="red", width=2)
        d.text((x1, max(0, y1 - 12)), NAMES[c], fill="yellow")
    im.save(f"check/{p.stem}.png")
print("Xong, mo thu muc check/ de xem")