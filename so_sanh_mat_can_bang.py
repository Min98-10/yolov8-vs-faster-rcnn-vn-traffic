"""Compare Faster R-CNN baseline (F1) with class-aware sampling (F2) on validation v2.

Reads COCO predictions only, so no GPU is needed. Writes a JSON, a CSV, a Markdown
table and three figures. Test data is never used here.
"""
import argparse
import contextlib
import csv
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'datasets/vn_signs_split_v2_reviewed/annotations'
STUDY = ROOT / 'experiments/imbalance_study_v2'
RARE_COUNT = 3  # the three classes with the fewest training boxes

BLUE, ORANGE = '#2a78d6', '#eb6834'
INK, MUTED, GRID = '#1f1f1e', '#5f5e5a', '#e4e3df'


def load_gt(path):
    gt = COCO()
    gt.dataset = json.loads(path.read_text(encoding='utf-8'))
    gt.dataset.setdefault('info', {})
    gt.createIndex()
    return gt


def run_coco(gt, predictions_path):
    predictions = json.loads(predictions_path.read_text(encoding='utf-8'))
    evaluator = COCOeval(gt, gt.loadRes(predictions), 'bbox')
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return evaluator


def class_ap(evaluator, area='all', iou50=False):
    """AP per class (AP50:95, or AP50); NaN when the class has no ground truth in this area."""
    area_index = evaluator.params.areaRngLbl.index(area)
    precision = evaluator.eval['precision'][:1 if iou50 else None, :, :, area_index, -1]
    result = []
    for k in range(precision.shape[2]):
        values = precision[:, :, k]
        values = values[values > -1]
        result.append(values.mean() if values.size else np.nan)
    return np.array(result)


def bootstrap(evaluators, rounds, seed, rare, common):
    """Paired image bootstrap: both models are scored on the same resampled images.

    Returns 95% intervals of the delta for mAP, mAP50, small, medium, large, rare, common, then each class.
    A class without ground truth in a resample is skipped for both models in that round.
    """
    n_img = len(evaluators[0].params.imgIds)
    n_cat = len(evaluators[0].params.catIds)
    matches = []
    for ev in evaluators:
        grid = np.empty(len(ev.evalImgs), dtype=object)
        grid[:] = ev.evalImgs
        matches.append(grid.reshape(n_cat, len(ev.params.areaRng), n_img))
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(rounds):
        pick = rng.integers(0, n_img, n_img)
        scores = []
        for ev, grid in zip(evaluators, matches):
            ev.evalImgs = grid[:, :, pick].reshape(-1).tolist()
            ev.accumulate()
            scores.append([class_ap(ev), class_ap(ev, iou50=True)] + [class_ap(ev, a) for a in ('small', 'medium', 'large')])
        d, *others = np.array(scores[1]) - np.array(scores[0])
        deltas.append([np.nanmean(d), *(np.nanmean(o) for o in others), np.nanmean(d[rare]), np.nanmean(d[common]), *d])
    return np.nanpercentile(np.array(deltas) * 100, [2.5, 97.5], axis=0).T


def expected_boxes(train):
    """Training boxes per class seen in one epoch: original, and expected under --balance-train."""
    per_image = {im['id']: {} for im in train['images']}
    for a in train['annotations']:
        counts = per_image[a['image_id']]
        counts[a['category_id']] = counts.get(a['category_id'], 0) + 1
    images = {}
    for counts in per_image.values():
        for c in counts:
            images[c] = images.get(c, 0) + 1
    weight = {i: max((1 / images[c] for c in counts), default=1 / len(per_image)) for i, counts in per_image.items()}
    scale = len(per_image) / sum(weight.values())
    original, balanced = dict.fromkeys(images, 0), dict.fromkeys(images, 0.)
    for i, counts in per_image.items():
        for c, n in counts.items():
            original[c] += n
            balanced[c] += n * weight[i] * scale
    return original, balanced, images


def style(ax, grid_axis):
    ax.spines[['top', 'right', 'left', 'bottom']].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=MUTED)


def plot_classes(rows, path):
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    y = np.arange(len(rows))
    height = .34
    for key, label, color, offset in (('baseline', 'Baseline', BLUE, -.19), ('balanced', 'Cân bằng lớp', ORANGE, .19)):
        values = [r[key] for r in rows]
        ax.barh(y + offset, values, height, color=color, label=label)
        for yy, value in zip(y + offset, values):
            ax.text(value + .6, yy, f'{value:.1f}'.replace('.', ','), va='center', fontsize=10, color=INK)
    ax.set_yticks(y, [f"{r['name']} ({r['train_boxes']:,} hộp)".replace(',', '.') for r in rows], color=INK, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlim(0, max(max(r['baseline'], r['balanced']) for r in rows) * 1.12)
    ax.set_xlabel('AP50:95 trên validation (%)', color=MUTED, fontsize=11)
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1), ncols=2, frameon=False, fontsize=11)
    style(ax, 'x')
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_distribution(rows, path):
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    y = np.arange(len(rows))
    for key, label, color, offset in (('train_boxes', 'Lấy mẫu thường', BLUE, -.19), ('balanced_boxes', 'Lấy mẫu cân bằng (kỳ vọng)', ORANGE, .19)):
        values = [r[key] for r in rows]
        ax.barh(y + offset, values, .34, color=color, label=label)
        for yy, value in zip(y + offset, values):
            ax.text(value + 25, yy, f'{value:,.0f}'.replace(',', '.'), va='center', fontsize=10, color=INK)
    ax.set_yticks(y, [r['name'] for r in rows], color=INK, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlim(0, max(max(r['train_boxes'], r['balanced_boxes']) for r in rows) * 1.12)
    ax.set_xlabel('Số hộp trong một epoch', color=MUTED, fontsize=11)
    ax.xaxis.set_major_formatter(lambda v, _: f'{v:,.0f}'.replace(',', '.'))
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1), ncols=2, frameon=False, fontsize=11)
    style(ax, 'x')
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def plot_epochs(baseline, balanced, path):
    # Loss and AP have different scales, so they get separate panels.
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    panels = (('val_ap50_95', 100, 'AP50:95 trên validation (%)'), ('train_loss', 1, 'Loss trung bình trên train'))
    for ax, (key, scale, title) in zip(axes, panels):
        for log, label, color in ((baseline, 'Baseline', BLUE), (balanced, 'Cân bằng lớp', ORANGE)):
            ax.plot([e['epoch'] for e in log], [e[key] * scale for e in log], color=color, linewidth=2, label=label)
        ax.set_title(title, loc='left', color=INK, fontsize=10)
        ax.set_xlabel('Epoch', color=MUTED)
        ax.set_xticks([1, 5, 10, 15, 20])
        style(ax, 'y')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower left', bbox_to_anchor=(.05, 1), ncols=2, frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def read_log(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=STUDY / 'f1_predictions.json')
    parser.add_argument('--balanced', type=Path, default=STUDY / 'f2_predictions.json')
    parser.add_argument('--baseline-log', type=Path, default=ROOT / 'ket_qua_v2/fasterrcnn_metrics.jsonl')
    parser.add_argument('--balanced-log', type=Path, default=ROOT / 'experiments/F2_fasterrcnn_balanced/metrics.jsonl')
    parser.add_argument('--output', type=Path, default=ROOT / 'ket_qua_v2/mat_can_bang')
    parser.add_argument('--bootstrap', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    train = json.loads((DATA / 'train.json').read_text(encoding='utf-8'))
    boxes, balanced_boxes, class_images = expected_boxes(train)

    with contextlib.redirect_stdout(io.StringIO()):  # pycocotools prints a lot
        gt = load_gt(DATA / 'val.json')
        evaluators = [run_coco(gt, p) for p in (args.baseline, args.balanced)]
        cat_ids = evaluators[0].params.catIds
        order = sorted(range(len(cat_ids)), key=lambda k: boxes[cat_ids[k]])
        rare, common = order[:RARE_COUNT], order[RARE_COUNT:]
        ap = [class_ap(ev) * 100 for ev in evaluators]
        small = [class_ap(ev, 'small') * 100 for ev in evaluators]
        stats = [ev.stats.copy() * 100 for ev in evaluators]
        interval = bootstrap(evaluators, args.bootstrap, args.seed, rare, common)

    overall = []
    for name, index in (('mAP50:95', 0), ('mAP50', 1), ('AP nhỏ', 3), ('AP vừa', 4), ('AP lớn', 5)):
        overall.append({'name': name, 'baseline': stats[0][index], 'balanced': stats[1][index]})
    for row, ci in zip(overall, interval):
        row['ci95'] = ci.tolist()
    for name, group, ci in ((f'Trung bình {RARE_COUNT} lớp ít hộp nhất', rare, interval[5]),
                            ('Trung bình các lớp còn lại', common, interval[6])):
        overall.append({'name': name, 'baseline': ap[0][group].mean(), 'balanced': ap[1][group].mean(), 'ci95': ci.tolist()})
    classes = [{'name': gt.cats[cat_ids[k]]['name'], 'train_boxes': boxes[cat_ids[k]],
                'train_images': class_images[cat_ids[k]], 'balanced_boxes': balanced_boxes[cat_ids[k]],
                'val_boxes': len(gt.getAnnIds(catIds=[cat_ids[k]])),
                'baseline': ap[0][k], 'balanced': ap[1][k], 'ci95': interval[7 + k].tolist(),
                'small_baseline': small[0][k], 'small_balanced': small[1][k]} for k in order]
    for row in overall + classes:
        row['delta'] = row['balanced'] - row['baseline']
        for key, value in row.items():
            if isinstance(value, np.floating):
                row[key] = float(value)

    args.output.mkdir(parents=True, exist_ok=True)
    payload = {'split': 'validation v2', 'unit': 'percent', 'bootstrap_rounds': args.bootstrap, 'seed': args.seed,
               'ci_note': 'Paired image bootstrap of the delta; ignores street clustering and between-run variance.',
               'overall': overall, 'per_class': classes}
    (args.output / 'so_sanh.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
    with (args.output / 'ap_tung_lop.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(classes[0]))
        writer.writeheader()
        writer.writerows(classes)

    num = lambda v, sign='': f'{v:{sign}.2f}'.replace('.', ',')
    ci = lambda r: f"[{num(r['ci95'][0], '+')}; {num(r['ci95'][1], '+')}]" if 'ci95' in r else '–'
    lines = ['| Chỉ số (%) | Baseline | Cân bằng | Chênh lệch (điểm) | Khoảng 95% |', '|---|---:|---:|---:|---:|']
    lines += [f"| {r['name']} | {num(r['baseline'])} | {num(r['balanced'])} | {num(r['delta'], '+')} | {ci(r)} |" for r in overall]
    lines += ['', '| Lớp | Hộp train | Hộp val | Baseline | Cân bằng | Chênh lệch (điểm) | Khoảng 95% |', '|---|---:|---:|---:|---:|---:|---:|']
    lines += [f"| {r['name']} | {r['train_boxes']} | {r['val_boxes']} | {num(r['baseline'])} | {num(r['balanced'])} | {num(r['delta'], '+')} | {ci(r)} |" for r in classes]
    table = '\n'.join(lines)
    (args.output / 'bang_so_sanh.md').write_text(
        '# So sánh lấy mẫu cân bằng lớp\n\nFaster R-CNN, 441 ảnh validation v2. AP từng lớp là AP50:95. Khoảng 95% lấy từ '
        f'bootstrap theo ảnh ({args.bootstrap} lượt), chưa tính phụ thuộc theo tuyến đường và dao động giữa các lần huấn luyện.\n\n'
        + table + '\n', encoding='utf-8')

    plot_distribution(classes, args.output / 'phan_bo_lop.png')
    plot_classes(classes, args.output / 'ap_tung_lop.png')
    plot_epochs(read_log(args.baseline_log), read_log(args.balanced_log), args.output / 'theo_epoch.png')
    print(table)


if __name__ == '__main__':
    main()
