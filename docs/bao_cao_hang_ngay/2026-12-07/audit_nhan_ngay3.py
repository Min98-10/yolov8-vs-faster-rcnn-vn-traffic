"""Make contact sheets for a manual ground-truth audit of small v2 validation signs.

This script does not run a detector. It selects four small annotations per class
from the v2 validation split (areas 150 to under 1024 px²) and renders each full
image plus an enlarged crop.
Preview files default to the OS temporary directory and are not project data.
"""
import argparse
import csv
import json
import tempfile
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[3]
CLASS_NAMES = {
    1: "cam_nguoc_chieu",
    2: "cam_dung_do",
    3: "cam_re",
    4: "gioi_han_toc_do",
    5: "cam_con_lai",
    6: "nguy_hiem",
    7: "hieu_lenh",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(tempfile.gettempdir()) / "hoang_anh_ngay3_preview",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    coco = json.loads(
        (ROOT / "data/raw/traffic_train/train_traffic_sign_dataset.json").read_text(
            encoding="utf-8"
        )
    )
    val_names = set(
        (ROOT / "ket_qua_v2/splits/val.txt").read_text(encoding="utf-8").splitlines()
    )
    images = {item["id"]: item for item in coco["images"]}
    anns_by_class = defaultdict(list)
    for ann in coco["annotations"]:
        item = images[ann["image_id"]]
        x, y, w, h = ann["bbox"]
        area = w * h
        if item["file_name"] in val_names and 150 <= area < 32 * 32:
            anns_by_class[ann["category_id"]].append((area, ann))

    selected = []
    used_images = set()
    for category in range(1, 8):
        candidates = sorted(anns_by_class[category], key=lambda pair: (pair[0], pair[1]["id"]))
        chosen = []
        for fraction in (0.1, 0.4, 0.7, 0.95):
            target_idx = min(len(candidates) - 1, round(fraction * (len(candidates) - 1)))
            ordered = sorted(
                candidates,
                key=lambda pair: (abs(pair[0] - candidates[target_idx][0]), pair[0], pair[1]["id"]),
            )
            for area, ann in ordered:
                if ann["image_id"] not in used_images and all(ann["image_id"] != item[1]["image_id"] for item in chosen):
                    chosen.append((area, ann))
                    used_images.add(ann["image_id"])
                    break
        if len(chosen) < 4:
            raise RuntimeError(f"Only {len(chosen)} distinct small validation images for class {category}")
        selected.extend((category, area, ann) for area, ann in chosen)

    rows = []
    panel_w, panel_h = 760, 230
    sheet_cols, sheet_rows = 2, 4
    for batch_start in range(0, len(selected), sheet_cols * sheet_rows):
        batch = selected[batch_start : batch_start + sheet_cols * sheet_rows]
        sheet = Image.new("RGB", (sheet_cols * panel_w, sheet_rows * panel_h), "white")
        draw_sheet = ImageDraw.Draw(sheet)
        for local_idx, (category, area, ann) in enumerate(batch):
            image_info = images[ann["image_id"]]
            path = ROOT / "data/raw/traffic_train/images" / image_info["file_name"]
            full = Image.open(path).convert("RGB")
            x, y, w, h = ann["bbox"]
            other_anns = [a for a in coco["annotations"] if a["image_id"] == ann["image_id"]]

            thumb = full.copy()
            thumb.thumbnail((420, 176))
            full_draw = ImageDraw.Draw(thumb)
            sx, sy = thumb.width / full.width, thumb.height / full.height
            for other in other_anns:
                ox, oy, ow, oh = other["bbox"]
                color = "yellow" if other["id"] == ann["id"] else "lime"
                full_draw.rectangle(
                    (ox * sx, oy * sy, (ox + ow) * sx, (oy + oh) * sy),
                    outline=color,
                    width=2,
                )

            pad_x, pad_y = max(14, int(w * 3)), max(14, int(h * 3))
            left, top = max(0, int(x - pad_x)), max(0, int(y - pad_y))
            right, bottom = min(full.width, int(x + w + pad_x)), min(full.height, int(y + h + pad_y))
            crop = full.crop((left, top, right, bottom))
            scale = min(300 / crop.width, 176 / crop.height)
            crop = crop.resize(
                (max(1, int(crop.width * scale)), max(1, int(crop.height * scale))),
                Image.Resampling.NEAREST,
            )
            crop_draw = ImageDraw.Draw(crop)
            csx, csy = crop.width / (right - left), crop.height / (bottom - top)
            crop_draw.rectangle(
                ((x - left) * csx, (y - top) * csy, (x + w - left) * csx, (y + h - top) * csy),
                outline="yellow",
                width=3,
            )

            col, row = local_idx % sheet_cols, local_idx // sheet_cols
            px, py = col * panel_w, row * panel_h
            draw_sheet.text(
                (px + 8, py + 5),
                f"{image_info['file_name']} | GT {category}: {CLASS_NAMES[category]} | box {w:.0f}x{h:.0f}px | area {area:.0f}",
                fill="black",
            )
            sheet.paste(thumb, (px + 8, py + 28))
            sheet.paste(crop, (px + 440, py + 28))
            rows.append(
                {
                    "file_name": image_info["file_name"],
                    "image_id": ann["image_id"],
                    "annotation_id": ann["id"],
                    "split": "val",
                    "category_id": category,
                    "class_name": CLASS_NAMES[category],
                    "bbox_xywh": json.dumps(ann["bbox"]),
                    "bbox_area_px": area,
                    "other_boxes_in_image": len(other_anns) - 1,
                    "prediction": "not available; no v2 checkpoint/predictions in this checkout",
                }
            )
        sheet.save(args.output / f"contact_{batch_start // (sheet_cols * sheet_rows) + 1:02}.jpg", quality=100)

    with (args.output / "candidate_manifest.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Selected {len(rows)} validation examples from 7 classes")
    print(f"Preview and manifest: {args.output}")


if __name__ == "__main__":
    main()
