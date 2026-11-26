#!/usr/bin/env python
"""
五方统一对比评测（公平对比规范第三节第 3 步）

五列:
  1. 传统      = 相机直出 JPG（厂商 ISP）
  2. 自研      = 场景自适应 RAW 管线输出（adaptive_raw32）
  3. AODRaw官方 = 官方 Cascade R-CNN 参考列（数字取自不变性验证，COCO AP 62 类口径，注明不可直接互比）
  4. TA-ISP    = 学习型·任务导向 ISP（对齐后输出，1280x720）
  5. 同域学习型 = ISPNet（同域训练轻量学习型 ISP，ispnet32）

裁判: best_v2.pt（裁判对称原则），conf 0.05，33 类口径，全分辨标注按 1280/720 缩放
指标: mAP50、Precision、PSNR/SSIM（参考=相机JPG）、IQ 四件套
输出: five_way_comparison.csv + 每条件五列拼接图（带 v2 检测框）

用法（本地 adaptiveisp）:
  python scripts/five_way_compare.py --taisp-dir <TA-ISP输出目录>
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

from aodraw_benchmark import build_class_map, compute_ap50, iq_metrics, psnr_ssim

W, H = 1280, 720
METHODS = ['传统', '自研', 'AODRaw官方', 'TA-ISP', '同域学习型']

# 官方检测器 32 张基准子集的 COCO AP（62 类口径，来自不变性验证 inv_jpg.log）
OFFICIAL_AP = {'晴天': 0.350, '暗光': 0.418, '雨天': 0.533, '雾天': 0.430}
OFFICIAL_AP_ALL = 0.355


def cond_of(tags):
    if 'rain' in tags:
        return '雨天'
    if 'fog' in tags:
        return '雾天'
    if 'low_light' in tags:
        return '暗光'
    return '晴天'


def load_resize(path):
    im = cv2.imread(str(path))
    return cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--taisp-dir', required=True, help='TA-ISP 对齐输出目录（1280x720 PNG）')
    parser.add_argument('--weights', default=str(project_root / 'data/best_v2.pt'))
    parser.add_argument('--ann', default=str(project_root.parent /
                                             'AODRaw/annotations/test_annotations.json'))
    parser.add_argument('--arw-dir', default=str(project_root / 'data/input/aodraw_bench/AODRaw/images'))
    parser.add_argument('--jpg-dir', default=str(project_root.parent /
                                                 'AODRaw_downsampled_srgb/AODRaw/images_downsampled_srgb'))
    parser.add_argument('--adaptive-dir', default=str(project_root / 'data/output/adaptive_raw32'))
    parser.add_argument('--ispnet-dir', default=str(project_root / 'data/output/ispnet32'))
    parser.add_argument('--conf', type=float, default=0.05)
    args = parser.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.weights)

    ann = json.load(open(args.ann, encoding='utf-8'))
    class_map = build_class_map(ann['categories'], model.names)

    gts_by_img = defaultdict(list)
    for a in ann['annotations']:
        gts_by_img[a['image_id']].append(a)
    img_meta = {i['id']: i for i in ann['images']}

    stems = sorted(p.stem for p in Path(args.arw_dir).glob('*.ARW'))
    stem_cond = {}
    for img in ann['images']:
        s = Path(img['file_name']).stem
        if s in stems:
            stem_cond[s] = cond_of(img.get('tag', []))
    print(f'基准图: {len(stems)} 张  ' +
          ' '.join(f'{c}={sum(1 for v in stem_cond.values() if v==c)}' for c in ('晴天', '暗光', '雾天', '雨天')))

    # 每方法每条件的检测结果与指标
    dets = {m: {c: defaultdict(list) for c in ('晴天', '暗光', '雾天', '雨天')} for m in METHODS}
    gts_all = {c: defaultdict(list) for c in ('晴天', '暗光', '雾天', '雨天')}
    iq = {m: {c: defaultdict(list) for c in ('晴天', '暗光', '雾天', '雨天')} for m in METHODS}
    psnr_ssim_val = {m: {c: [] for c in ('晴天', '暗光', '雾天', '雨天')} for m in METHODS}
    first_img = {}  # 每条件第一张图（拼接图用）

    for s in stems:
        cond = stem_cond[s]
        first_img.setdefault(cond, s)

        jpg = load_resize(Path(args.jpg_dir) / f'{s}.JPG')
        variants = {
            '传统': jpg,
            '自研': load_resize(Path(args.adaptive_dir) / f'{s}.png'),
            'TA-ISP': load_resize(Path(args.taisp_dir) / f'{s}.png'),
            '同域学习型': load_resize(Path(args.ispnet_dir) / f'{s}.png'),
        }

        for m, im in variants.items():
            for k, v in iq_metrics(im).items():
                iq[m][cond][k].append(v)
            if m != '传统':
                ps, ss = psnr_ssim(im, jpg)
                psnr_ssim_val[m][cond].append((ps, ss))
            r = model.predict(im, conf=args.conf, verbose=False)[0]
            if r.boxes is not None and len(r.boxes):
                for bb, sc, c in zip(r.boxes.xyxy.cpu().numpy(),
                                     r.boxes.conf.cpu().numpy(),
                                     r.boxes.cls.cpu().numpy().astype(int)):
                    dets[m][cond][c].append((float(sc), *bb.tolist()))

        # GT（全分辨标注 → 1280x720 缩放）
        img_id = [i['id'] for i in ann['images'] if Path(i['file_name']).stem == s][0]
        meta = img_meta[img_id]
        sx, sy = W / meta['width'], H / meta['height']
        for a in gts_by_img[img_id]:
            cid = class_map.get(a['category_id'])
            if cid is None:
                continue
            bb = a['bbox']
            gts_all[cond][cid].append((bb[0] * sx, bb[1] * sy,
                                       (bb[0] + bb[2]) * sx, (bb[1] + bb[3]) * sy))

    # ---- CSV ----
    out = project_root / 'data/output/benchmark'
    out.mkdir(parents=True, exist_ok=True)
    import csv
    with open(out / 'five_way_comparison.csv', 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['条件', '方法', 'mAP50', 'Precision', 'PSNR', 'SSIM',
                    '亮度', '对比度', '清晰度', '噪声', 'AP_COCO_62类口径'])
        print('\n==== 五方对比结果 ====')
        for cond in ('晴天', '暗光', '雾天', '雨天'):
            for m in METHODS:
                if m == 'AODRaw官方':
                    ap = OFFICIAL_AP[cond]
                    w.writerow([cond, m, '', '', '', '', '', '', '', '', f'{ap:.3f}'])
                    print(f'  {cond:4s} {m:10s}: AP(COCO62)={ap:.3f}')
                    continue
                aps = [compute_ap50(dets[m][cond].get(c, []), g)
                       for c, g in gts_all[cond].items() if g]
                ap50 = float(np.mean(aps)) if aps else 0.0
                tp = fp = 0
                from aodraw_benchmark import box_iou
                for c, dl in dets[m][cond].items():
                    gt = gts_all[cond].get(c, [])
                    used = [False] * len(gt)
                    for d in sorted(dl, key=lambda x: -x[0]):
                        best, bj = 0.0, -1
                        for j, g in enumerate(gt):
                            if used[j]:
                                continue
                            v = box_iou(d[1:], g)
                            if v > best:
                                best, bj = v, j
                        if best >= 0.5 and bj >= 0:
                            tp += 1
                            used[bj] = True
                        else:
                            fp += 1
                prec = tp / max(tp + fp, 1)
                pss = psnr_ssim_val[m][cond]
                ps = float(np.mean([x[0] for x in pss])) if pss else float('nan')
                ss = float(np.mean([x[1] for x in pss])) if pss else float('nan')
                iqm = {k: float(np.mean(v)) for k, v in iq[m][cond].items()}
                w.writerow([cond, m, f'{ap50:.3f}', f'{prec:.3f}', f'{ps:.2f}', f'{ss:.3f}',
                            f'{iqm["brightness"]:.1f}', f'{iqm["contrast"]:.1f}',
                            f'{iqm["sharpness"]:.0f}', f'{iqm["noise"]:.2f}', ''])
                print(f'  {cond:4s} {m:10s}: mAP50={ap50:.3f}  P={prec:.3f}  PSNR={ps:.1f}  SSIM={ss:.3f}')
        w.writerow(['全部', 'AODRaw官方', '', '', '', '', '', '', '', '', f'{OFFICIAL_AP_ALL:.3f}'])
    print(f'\nCSV 已保存: {out}/five_way_comparison.csv')

    # ---- 每条件五列拼接图 ----
    from aodraw_benchmark import box_iou
    for cond in ('晴天', '暗光', '雾天', '雨天'):
        s = first_img[cond]
        cols = []
        for m in METHODS:
            if m == 'AODRaw官方':
                im = load_resize(Path(args.jpg_dir) / f'{s}.JPG')
                label = f'{m}\n参考: AP={OFFICIAL_AP[cond]:.3f} (COCO 62类, 官方检测器)'
                cols.append((im, label))
                continue
            path = { '传统': Path(args.jpg_dir) / f'{s}.JPG',
                     '自研': Path(args.adaptive_dir) / f'{s}.png',
                     'TA-ISP': Path(args.taisp_dir) / f'{s}.png',
                     '同域学习型': Path(args.ispnet_dir) / f'{s}.png' }[m]
            im = load_resize(path)
            # 画 v2 检测框
            r = model.predict(im, conf=args.conf, verbose=False)[0]
            if r.boxes is not None and len(r.boxes):
                for bb, sc, c in zip(r.boxes.xyxy.cpu().numpy(),
                                     r.boxes.conf.cpu().numpy(),
                                     r.boxes.cls.cpu().numpy().astype(int)):
                    x1, y1, x2, y2 = [int(v) for v in bb]
                    cv2.rectangle(im, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(im, f'{r.names.get(int(c), int(c))} {sc:.2f}',
                                (x1, max(y1 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            label = m
            cols.append((im, label))
        # 拼接: 每列 384x216 + 顶部标签条
        cw, ch, lh = 384, 216, 60
        canvas = np.full((lh + ch, cw * 5, 3), 30, np.uint8)
        for i, (im, label) in enumerate(cols):
            im = cv2.resize(im, (cw, ch))
            canvas[lh:lh + ch, i * cw:(i + 1) * cw] = im
            lines = label.split('\n')
            for j, ln in enumerate(lines):
                cv2.putText(canvas, ln, (i * cw + 10, 28 + j * 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(canvas, f'条件: {cond}  样本: {s}  裁判: best_v2.pt (33类 mAP50)',
                    (10, lh + ch - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        cv2.imwrite(str(out / f'five_way_grid_{cond}.png'), canvas)
        print(f'  拼接图: {out}/five_way_grid_{cond}.png')


if __name__ == '__main__':
    main()
