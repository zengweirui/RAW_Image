#!/usr/bin/env python
"""
暗光 JPG 域增益小扫（v_adapt 对称口径）

背景: 暗光参数组"提亮1档"是从管线RAW输出调出的；本次对比基底是相机JPG
（相机已提亮过），再提亮2×可能过曝/放大噪声导致 v_adapt 暗光退步。
本实验在 JPG 域重扫暗光增益，找最优值。

用法: python scripts/dark_jpg_gain_sweep.py --n 40 --model data/best_adapt.pt
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
torch.backends.cudnn.enabled = False

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / 'src'))
sys.path.insert(0, str(project_root / 'scripts'))

from aodraw_benchmark import build_class_map, compute_ap50

GAINS = [1.0, 1.2, 1.4, 1.6, 2.0]  # 1.0=原图, 2.0=现参数(提亮1档)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=40)
    parser.add_argument('--ann', default=str(project_root.parent /
                                             'AODRaw/annotations/test_annotations_downsample_scale3_bbox_min_size32.json'))
    parser.add_argument('--img-dir', default=str(project_root.parent /
                                                 'AODRaw_downsampled_srgb/AODRaw/images_downsampled_srgb'))
    parser.add_argument('--model', default=str(project_root / 'data/best_adapt.pt'))
    args = parser.parse_args()

    ann = json.load(open(args.ann, encoding='utf-8'))
    from ultralytics import YOLO
    model = YOLO(args.model)
    class_map = build_class_map(ann['categories'], model.names)

    gts_by_img = defaultdict(list)
    for a in ann['annotations']:
        gts_by_img[a['image_id']].append(a)

    dark = [img for img in ann['images']
            if 'low_light' in img.get('tag', [])
            and any(a['category_id'] in class_map for a in gts_by_img[img['id']])][:args.n]
    print(f'暗光样本: {len(dark)} 张, 模型: {args.model}')

    img_dir = Path(args.img_dir)
    images = []
    gts_all = defaultdict(list)
    for img in dark:
        stem = Path(img['file_name']).stem
        im = cv2.imread(str(img_dir / f'{stem}.JPG'))
        if im is None:
            continue
        images.append((stem, im))
        for a in gts_by_img[img['id']]:
            cid = class_map.get(a['category_id'])
            if cid is None:
                continue
            bb = a['bbox']
            gts_all[cid].append((bb[0], bb[1], bb[0] + bb[2], bb[1] + bb[3]))
    print(f'可用图像: {len(images)} 张')

    results = {}
    for g in GAINS:
        dets = defaultdict(list)
        for stem, im in images:
            im_g = np.clip(im.astype(np.float32) * g, 0, 255).astype(np.uint8)
            r = model.predict(im_g, conf=0.05, verbose=False)[0]
            if r.boxes is not None and len(r.boxes):
                for bb, sc, c in zip(r.boxes.xyxy.cpu().numpy(),
                                     r.boxes.conf.cpu().numpy(),
                                     r.boxes.cls.cpu().numpy().astype(int)):
                    dets[c].append((float(sc), *bb.tolist()))
        aps = [compute_ap50(dets.get(c, []), gt) for c, gt in gts_all.items() if gt]
        results[str(g)] = float(np.mean(aps)) if aps else 0.0
        print(f'  gain={g:.1f}: mAP50 = {results[str(g)]:.3f}')

    base = results['1.0']
    best_g = max(GAINS, key=lambda g: results[str(g)])
    print(f'\n结论: 原图={base:.3f} | 最优 gain={best_g:.1f} (mAP50={results[str(best_g)]:.3f}, Δ{results[str(best_g)]-base:+.3f})')
    print(f'      现参数 gain=2.0: {results["2.0"]:.3f} (Δ{results["2.0"]-base:+.3f})')

    out_dir = project_root / 'data/output/benchmark'
    json.dump(results, open(out_dir / 'dark_jpg_gain_sweep.json', 'w', encoding='utf-8'),
              indent=2, ensure_ascii=False)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(figsize=(7, 5))
    gs = [str(g) for g in GAINS]
    vals = [results[g] for g in gs]
    colors = ['#2ca02c' if g == str(best_g) else '#1f77b4' for g in gs]
    bars = ax.bar(gs, vals, color=colors)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.003, f'{v:.3f}', ha='center')
    ax.set_xlabel('增益 gain'); ax.set_ylabel('mAP50')
    ax.set_title('暗光 JPG 域增益扫描 (v_adapt 模型)')
    fig.tight_layout()
    fig.savefig(out_dir / 'dark_jpg_gain_sweep.png', dpi=120)
    plt.close(fig)
    print(f'图表: {out_dir}/dark_jpg_gain_sweep.png')


if __name__ == '__main__':
    main()
