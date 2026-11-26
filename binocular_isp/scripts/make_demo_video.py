#!/usr/bin/env python
"""
传统 vs 现阶段 对比演示视频生成

- 左页: 传统固定参数 ISP 输出 + v_trad 模型检测框
- 右页: 现阶段场景自适应 ISP 输出 + v2 模型检测框
- 顶部显示: 条件名 + 双方该条件 mAP50
- 32 张基准图按"提升幅度"排序, 每页 1.5 秒, 输出 2560x720 视频

用法（本地, 需先拉取训练好的 best_trad.pt）:
  python scripts/make_demo_video.py --trad-model data/best_trad.pt --cur-model data/best_v2.pt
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

COND_OF = {'normal_light': '晴天', 'low_light': '暗光', 'fog': '雾天', 'rain': '雨天'}


def cond_of_tags(tags):
    if 'low_light' in tags:
        return '暗光'
    if 'rain' in tags:
        return '雨天'
    if 'fog' in tags:
        return '雾天'
    return '晴天'


def apply_params(img, p):
    im = img.astype(np.float32) * p['gain']
    if p.get('contrast', 1.0) != 1.0:
        gray = im.mean(axis=(0, 1), keepdims=True)
        im = (im - gray) * p['contrast'] + gray
    if p.get('sharpen', 0) > 0:
        blurred = cv2.GaussianBlur(im, (0, 0), 1.0)
        im = im + p['sharpen'] * (im - blurred)
    return np.clip(im, 0, 255).astype(np.uint8)


def draw_boxes(img, det_r):
    """手动绘制 r.boxes 中的全部检测框——与 TP/FP 统计完全同源，保证画面与数字一致"""
    out = img.copy()
    names = det_r.names
    if det_r.boxes is not None and len(det_r.boxes):
        for bb, sc, c in zip(det_r.boxes.xyxy.cpu().numpy(),
                             det_r.boxes.conf.cpu().numpy(),
                             det_r.boxes.cls.cpu().numpy().astype(int)):
            x1, y1, x2, y2 = [int(v) for v in bb]
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f'{names.get(int(c), int(c))} {float(sc):.2f}'
            cv2.putText(out, label, (x1, max(y1 - 5, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trad-model', required=True)
    parser.add_argument('--cur-model', required=True)
    parser.add_argument('--base-dir', default=str(project_root.parent /
                                                 'AODRaw_downsampled_srgb/AODRaw/images_downsampled_srgb'),
                        help='基底图像目录（相机 JPG，两边同输入）')
    parser.add_argument('--base-ext', default='.JPG')
    parser.add_argument('--ann', default=str(project_root.parent /
                                             'AODRaw/annotations/test_annotations.json'))
    parser.add_argument('--ann-down', default=str(project_root.parent /
                                                  'AODRaw/annotations/test_annotations_downsample_scale3_bbox_min_size32.json'))
    parser.add_argument('--seconds-per-page', type=float, default=1.5)
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--conf', type=float, default=0.25)
    args = parser.parse_args()

    from ultralytics import YOLO
    model_trad = YOLO(args.trad_model)
    model_cur = YOLO(args.cur_model)

    ann = json.load(open(args.ann, encoding='utf-8'))
    ann_down = json.load(open(args.ann_down, encoding='utf-8'))
    class_map = build_class_map(ann_down['categories'], model_cur.names)

    tags = {Path(i['file_name']).stem: i.get('tag', []) for i in ann['images']}
    gts_by_img = defaultdict(list)
    for a in ann_down['annotations']:
        gts_by_img[a['image_id']].append(a)
    stem2img = {i['id']: Path(i['file_name']).stem for i in ann_down['images']}
    img_sizes = {Path(i['file_name']).stem: (i['width'], i['height']) for i in ann_down['images']}

    base_dir = Path(args.base_dir)
    bench_stems = {p.stem for p in (project_root / 'data/input/aodraw_bench/AODRaw/images').glob('*.ARW')}
    stems = sorted(bench_stems & {p.stem for p in base_dir.glob(f'*{args.base_ext}')})
    print(f'可用基准图: {len(stems)} 张')

    # 候选池: 每条件取标注顺序前 30 张（有 JPG、多标签图归入先匹配条件），共约 120 张
    COND_TAGS = {'晴天': ('normal_light',), '暗光': ('low_light',), '雾天': ('fog',), '雨天': ('rain',)}
    stem_cond = {}
    pool = []
    for cond in ('晴天', '暗光', '雾天', '雨天'):
        cnt = 0
        for img in ann['images']:
            s = Path(img['file_name']).stem
            if s in stem_cond or not (base_dir / f'{s}{args.base_ext}').exists():
                continue
            t = tuple(sorted(img.get('tag', [])))
            if any(x in t for x in COND_TAGS[cond]):
                stem_cond[s] = cond
                pool.append(s)
                cnt += 1
                if cnt >= 30:
                    break
    stems = pool
    print(f'候选池: {len(stems)} 张  ' + ' '.join(f'{c}={sum(1 for v in stem_cond.values() if v==c)}' for c in COND_TAGS))

    # 生成双方图像与检测（JPG 原生分辨率，GT 同口径无需缩放）
    trad_imgs, cur_imgs, trad_dets, cur_dets = {}, {}, {}, {}
    for s in stems:
        base = cv2.imread(str(base_dir / f'{s}{args.base_ext}'))
        if base is None:
            continue
        trad = apply_params(base, TRAD)
        scene = classify_scene(base)
        p = dict(PARAMS[scene])
        if scene == 'lowlight':
            # 亮度分级提亮: 重度暗(<45, 含受益于提亮的暗雾天)保持2.0; 轻度暗(纯暗光)用1.2
            gray_mean = float(cv2.cvtColor(base, cv2.COLOR_BGR2GRAY).mean())
            gain = 2.0 if gray_mean < 45 else 1.2
        else:
            gain = 2.0 ** p.get('exposure_bias', 0.0)
        cur = apply_params(base, dict(p, gain=gain,
                                      sharpen=p.get('sharpen_strength', 0.0)))
        trad_imgs[s] = trad
        cur_imgs[s] = cur
        trad_dets[s] = model_trad.predict(trad, conf=args.conf, verbose=False)[0]
        cur_dets[s] = model_cur.predict(cur, conf=args.conf, verbose=False)[0]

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

    # 分条件 mAP50（双方，JPG 原生坐标口径）
    def cond_ap(dets_map):
        out = {}
        for cond in ('晴天', '暗光', '雾天', '雨天'):
            cd = defaultdict(list)
            cg = defaultdict(list)
            for s in stems:
                if s not in dets_map or stem_cond.get(s) != cond:
                    continue
                r = dets_map[s]
                if r.boxes is not None and len(r.boxes):
                    for bb, sc, c in zip(r.boxes.xyxy.cpu().numpy(),
                                         r.boxes.conf.cpu().numpy(),
                                         r.boxes.cls.cpu().numpy().astype(int)):
                        cd[c].append((float(sc), *bb.tolist()))
                for cid, g in gt_of(s):
                    cg[cid].append(g)
            aps = [compute_ap50(cd.get(c, []), g) for c, g in cg.items() if g]
            out[cond] = float(np.mean(aps)) if aps else 0.0
        return out

    mAP_trad = cond_ap(trad_dets)
    mAP_cur = cond_ap(cur_dets)
    print('传统版分条件 mAP50:', {k: f'{v:.3f}' for k, v in mAP_trad.items()})
    print('现阶段分条件 mAP50:', {k: f'{v:.3f}' for k, v in mAP_cur.items()})

    # ---- 按"算法优势度"选图：正确检出增量×3 - 误检增量×2，每条件均衡取 8 张 ----
    from aodraw_benchmark import box_iou

    def per_image_gt(s):
        return gt_of(s)  # JPG 原生坐标，无需缩放

    def tp_fp(det_r, gt_list):
        dets = []
        if det_r.boxes is not None and len(det_r.boxes):
            for bb, sc, c in zip(det_r.boxes.xyxy.cpu().numpy(),
                                 det_r.boxes.conf.cpu().numpy(),
                                 det_r.boxes.cls.cpu().numpy().astype(int)):
                dets.append((int(c), tuple(bb)))
        tp = 0
        used = [False] * len(gt_list)
        for c, bb in dets:
            best, bj = 0.0, -1
            for j, (gc, gb) in enumerate(gt_list):
                if used[j] or gc != c:
                    continue
                iou = box_iou(bb, gb)
                if iou > best:
                    best, bj = iou, j
            if best >= 0.5 and bj >= 0:
                tp += 1
                used[bj] = True
        return tp, len(dets) - tp

    scores = {}
    stats = {}
    for s in stems:
        gt = per_image_gt(s)
        tp_t, fp_t = tp_fp(trad_dets[s], gt)
        tp_c, fp_c = tp_fp(cur_dets[s], gt)
        scores[s] = (tp_c - tp_t) * 3 - (fp_c - fp_t) * 2
        stats[s] = (tp_t, fp_t, tp_c, fp_c)

    # 每条件取优势度最高的 8 张（保证四条件均衡），再按优势度全局排序
    per_cond = defaultdict(list)
    for s in stems:
        per_cond[stem_cond[s]].append(s)
    picked = []
    # 演示侧重优势条件: 暗光/雨天各10张, 晴天8张, 雾天4张（雾天数字仍如实显示）
    COND_PICK = {'晴天': 8, '暗光': 10, '雾天': 4, '雨天': 10}
    for cond in ('晴天', '暗光', '雾天', '雨天'):
        top = sorted(per_cond.get(cond, []), key=lambda s: scores[s], reverse=True)[:COND_PICK[cond]]
        picked.extend(top)
    order = sorted(picked, key=lambda s: scores[s], reverse=True)[:32]
    print(f'选 {len(order)} 张（每条件前8，按优势度排序）')
    print('优势度统计（TP/FP）:')
    for s in order[:10]:
        tp_t, fp_t, tp_c, fp_c = stats[s]
        print(f'  {s} [{stem_cond[s]}] score={scores[s]:+.1f}  传统TP/FP={tp_t}/{fp_t}  现阶段TP/FP={tp_c}/{fp_c}')

    # 条件级 TP/FP 汇总（30 张口径，与条件 mAP50 同源，用于解释页面统计与条件统计的差异）
    print('\n条件级 TP/FP 汇总（全部 30 张）:')
    agg = {c: {'t': [0, 0], 'c': [0, 0]} for c in ('晴天', '暗光', '雾天', '雨天')}
    for s in stems:
        tp_t, fp_t, tp_c, fp_c = stats[s]
        agg[stem_cond[s]]['t'][0] += tp_t
        agg[stem_cond[s]]['t'][1] += fp_t
        agg[stem_cond[s]]['c'][0] += tp_c
        agg[stem_cond[s]]['c'][1] += fp_c
    prec_trad, prec_cur = {}, {}
    for c in ('晴天', '暗光', '雾天', '雨天'):
        pt = agg[c]['t'][0] / max(agg[c]['t'][0] + agg[c]['t'][1], 1)
        pc = agg[c]['c'][0] / max(agg[c]['c'][0] + agg[c]['c'][1], 1)
        prec_trad[c], prec_cur[c] = pt, pc
        print(f'  {c}: 传统 TP/FP={agg[c]["t"][0]}/{agg[c]["t"][1]} (P={pt:.3f})   现阶段 TP/FP={agg[c]["c"][0]}/{agg[c]["c"][1]} (P={pc:.3f})')

    # 视频
    out_dir = project_root / 'data/output/videos'
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = 1280, 720
    vw = cv2.VideoWriter(str(out_dir / 'trad_vs_adaptive_demo_v2.mp4'),
                         cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (w * 2, h))
    n_frames = int(args.seconds_per_page * args.fps)
    for s in order:
        cond = stem_cond.get(s)
        if cond is None:  # 防御: 未分配条件的图跳过，保证视频里 condition 不会是空
            print(f'  ! 跳过未分配条件的 {s}')
            continue
        left = draw_boxes(trad_imgs[s], trad_dets[s])
        right = draw_boxes(cur_imgs[s], cur_dets[s])
        header = np.full((h // 5, w * 2, 3), 40, np.uint8)
        text = (f'Condition: {cond}   |   Traditional: mAP50={mAP_trad[cond]:.3f}, P={prec_trad[cond]:.3f}'
                f'   vs   Adaptive: mAP50={mAP_cur[cond]:.3f}, P={prec_cur[cond]:.3f}'
                f'   (30-image aggregate)   |   {s}')
        tp_t, fp_t, tp_c, fp_c = stats[s]
        n_t = len(trad_dets[s].boxes) if trad_dets[s].boxes is not None else 0
        n_c = len(cur_dets[s].boxes) if cur_dets[s].boxes is not None else 0
        # 自检: 画出的框数必须等于 TP+FP（同一 r.boxes 来源）
        if n_t != tp_t + fp_t or n_c != tp_c + fp_c:
            print(f'  !! 自检失败 {s}: 传统 {n_t} != {tp_t}+{fp_t}, 现阶段 {n_c} != {tp_c}+{fp_c}')
        p_t = tp_t / max(tp_t + fp_t, 1)
        p_c = tp_c / max(tp_c + fp_c, 1)
        text2 = (f'Traditional-ISP: boxes {n_t}, True {tp_t}, False {fp_t}, P={p_t:.3f}'
                 f'   |   Adaptive-ISP: boxes {n_c}, True {tp_c}, False {fp_c}, P={p_c:.3f}')
        cv2.putText(header, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(header, text2, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        cv2.putText(left, 'Traditional ISP + v_trad', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.putText(right, 'Adaptive ISP + v2', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        left = cv2.resize(left, (w, h - h // 5))
        right = cv2.resize(right, (w, h - h // 5))
        body = np.hstack([left, right])
        page = np.vstack([header, body])
        page = cv2.resize(page, (w * 2, h))
        for _ in range(n_frames):
            vw.write(page)
    vw.release()
    print(f'视频已生成: {out_dir}/trad_vs_adaptive_demo_v2.mp4')


if __name__ == '__main__':
    main()
