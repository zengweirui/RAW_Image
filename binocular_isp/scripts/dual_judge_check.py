#!/usr/bin/env python
"""
双口径复核: 预训练 yolov8n.pt 作为第二裁判（对所有输出均跨域）
交叉验证"传统固定参数 vs 场景自适应"的结论方向

- 输入: 与 make_demo_video.py 完全相同的候选池与处理逻辑
  （传统 = TRAD 固定参数；自适应 = 判别 + 两级增益）
- 裁判: yolov8n.pt（COCO 预训练，跨域）
- 输出: 分条件 mAP50（双方）→ data/output/benchmark/dual_judge_check.json

用法（本地）:
  python scripts/dual_judge_check.py --n 30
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
from isp_pipeline.adaptive_params import classify_scene, PARAMS

# 与传统训练数据一致的固定参数
TRAD = dict(gain=2.0 ** 0.3, contrast=1.1, sharpen=0.5)

COND_TAGS = {'晴天': ('normal_light',), '暗光': ('low_light',), '雾天': ('fog',), '雨天': ('rain',)}


def apply_params(img, p):
    im = img.astype(np.float32) * p['gain']
    if p.get('contrast', 1.0) != 1.0:
        gray = im.mean(axis=(0, 1), keepdims=True)
        im = (im - gray) * p['contrast'] + gray
    if p.get('sharpen', 0) > 0:
        blurred = cv2.GaussianBlur(im, (0, 0), 1.0)
        im = im + p['sharpen'] * (im - blurred)
    return np.clip(im, 0, 255).astype(np.uint8)


def adaptive_params(img):
    """与 make_demo_video.py 现阶段处理完全一致（含两级增益）"""
    scene = classify_scene(img)
    p = dict(PARAMS[scene])
    if scene == 'lowlight':
        gray_mean = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
        gain = 2.0 if gray_mean < 45 else 1.2
    else:
        gain = 2.0 ** p.get('exposure_bias', 0.0)
    return dict(p, gain=gain, sharpen=p.get('sharpen_strength', 0.0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n', type=int, default=30, help='每条件图像数')
    parser.add_argument('--base-dir', default=str(project_root.parent /
                                                 'AODRaw_downsampled_srgb/AODRaw/images_downsampled_srgb'))
    parser.add_argument('--ann', default=str(project_root.parent /
                                             'AODRaw/annotations/test_annotations.json'))
    parser.add_argument('--ann-down', default=str(project_root.parent /
                                                  'AODRaw/annotations/test_annotations_downsample_scale3_bbox_min_size32.json'))
    parser.add_argument('--conf', type=float, default=0.05)
    args = parser.parse_args()

    from ultralytics import YOLO
    model = YOLO(str(project_root / 'data/models/yolov8n.pt'))

    ann = json.load(open(args.ann, encoding='utf-8'))
    ann_down = json.load(open(args.ann_down, encoding='utf-8'))
    class_map = build_class_map(ann_down['categories'], model.names)

    gts_by_img = defaultdict(list)
    for a in ann_down['annotations']:
        gts_by_img[a['image_id']].append(a)
    stem2img = {i['id']: Path(i['file_name']).stem for i in ann_down['images']}

    base_dir = Path(args.base_dir)

    # 候选池: 每条件取标注顺序前 N 张（多标签图归入先匹配条件）
    stem_cond = {}
    pool = []
    for cond in ('晴天', '暗光', '雾天', '雨天'):
        cnt = 0
        for img in ann['images']:
            s = Path(img['file_name']).stem
            if s in stem_cond or not (base_dir / f'{s}.JPG').exists():
                continue
            t = tuple(sorted(img.get('tag', [])))
            if any(x in t for x in COND_TAGS[cond]):
                stem_cond[s] = cond
                pool.append(s)
                cnt += 1
                if cnt >= args.n:
                    break
    print(f'候选池: {len(pool)} 张  ' +
          ' '.join(f'{c}={sum(1 for v in stem_cond.values() if v==c)}' for c in COND_TAGS))

    def gt_of(s):
        img_id = [k for k, v in stem2img.items() if v == s][0]
        out = []
        for a in gts_by_img[img_id]:
            cid = class_map.get(a['category_id'])
            if cid is None:
                continue
            bb = a['bbox']
            out.append((cid, (bb[0], bb[1], bb[0] + bb[2], bb[1] + bb[3])))
        return out

    results = {}
    dets = {c: {'trad': defaultdict(list), 'adapt': defaultdict(list)} for c in COND_TAGS}
    gts_all = {c: defaultdict(list) for c in COND_TAGS}
    for s in pool:
        base = cv2.imread(str(base_dir / f'{s}.JPG'))
        if base is None:
            continue
        cond = stem_cond[s]
        variants = {
            'trad': apply_params(base, TRAD),
            'adapt': apply_params(base, adaptive_params(base)),
        }
        for side, v in variants.items():
            r = model.predict(v, conf=args.conf, verbose=False)[0]
            if r.boxes is not None and len(r.boxes):
                for bb, sc, c in zip(r.boxes.xyxy.cpu().numpy(),
                                     r.boxes.conf.cpu().numpy(),
                                     r.boxes.cls.cpu().numpy().astype(int)):
                    dets[cond][side][c].append((float(sc), *bb.tolist()))
        for cid, g in gt_of(s):
            gts_all[cond][cid].append(g)

    for cond in COND_TAGS:
        ap = {}
        for side in ('trad', 'adapt'):
            aps = [compute_ap50(dets[cond][side].get(c, []), g)
                   for c, g in gts_all[cond].items() if g]
            ap[side] = float(np.mean(aps)) if aps else 0.0
        results[cond] = ap
        d = ap['adapt'] - ap['trad']
        print(f'  {cond}: 传统={ap["trad"]:.3f}  自适应={ap["adapt"]:.3f}  差={d:+.3f}')

    out = project_root / 'data/output/exp06b_symmetric/dual_judge_check.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({'judge': 'yolov8n.pt (COCO pretrained, cross-domain)', 'n': args.n,
               'results': results}, open(out, 'w', encoding='utf-8'),
              indent=2, ensure_ascii=False)
    print(f'\n已保存: {out}')


if __name__ == '__main__':
    main()
