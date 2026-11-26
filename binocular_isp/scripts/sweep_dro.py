#!/usr/bin/env python
"""
线性域 DRO 结构改进扫参（32 张基准图）

变体: DRO 强度 {0.3, 0.5, 0.7} × 作用范围 {全桶, 仅暗光桶}
评测: v2 分条件 mAP50（快评），胜出者再跑完整六方

用法（本地）:
  python scripts/sweep_dro.py
"""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
torch.backends.cudnn.enabled = False

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / 'src'))
sys.path.insert(0, str(project_root / 'scripts'))

from isp_pipeline.pipeline import ISPPipeline
from isp_pipeline.adaptive_params import classify_scene, RAW_PARAMS
from aodraw_benchmark import build_class_map, compute_ap50

W, H = 1280, 720

ANN = project_root.parent / 'AODRaw/annotations/test_annotations.json'
ANN_DOWN = project_root.parent / 'AODRaw/annotations/test_annotations_downsample_scale3_bbox_min_size32.json'


def build_pipe(p, dro_strength, w, h):
    cfg = {
        'isp': {
            'srgb': {
                'exposure_bias': p.get('exposure_bias', 0.0),
                'contrast': p.get('contrast', 1.0),
                'tone_method': p.get('tone_method', 'linear'),
            },
            'sharpen': {
                'method': 'unsharp' if p.get('sharpen_strength', 0) > 0 else 'none',
                'strength': p.get('sharpen_strength', 0.0),
            },
        },
        'output': {'width': w, 'height': h, 'bit_depth': 8},
    }
    if dro_strength > 0:
        cfg['isp']['dro'] = {'enabled': True, 'strength': dro_strength, 'sigma': 16.0}
    return ISPPipeline(cfg)


def main():
    ann = json.load(open(ANN, encoding='utf-8'))
    tags = {}
    for img in ann['images']:
        tags[Path(img['file_name']).stem] = img.get('tag', [])

    def cond_of(t):
        if 'rain' in t:
            return '雨天'
        if 'fog' in t:
            return '雾天'
        if 'low_light' in t:
            return '暗光'
        return '晴天'

    from ultralytics import YOLO
    model = YOLO(str(project_root / 'data/models/best_v2.pt'))
    class_map = build_class_map(
        json.load(open(ANN_DOWN, encoding='utf-8'))['categories'], model.names)
    gts_by_img = defaultdict(list)
    for a in json.load(open(ANN_DOWN, encoding='utf-8'))['annotations']:
        gts_by_img[a['image_id']].append(a)
    stem2id = {Path(i['file_name']).stem: i['id']
               for i in json.load(open(ANN_DOWN, encoding='utf-8'))['images']}
    meta_of = {i['id']: i for i in json.load(open(ANN_DOWN, encoding='utf-8'))['images']}

    raw_dir = project_root / 'data/input/aodraw_bench/AODRaw/images'
    stems = sorted(p.stem for p in raw_dir.glob('*.ARW'))

    # 判别场景（默认渲染，与 gen_adaptive_outputs 同口径）
    dims = {Path(i['file_name']).stem: (i['width'], i['height'])
            for i in json.load(open(ANN_DOWN, encoding='utf-8'))['images']}
    pipe_default = ISPPipeline({'output': {'width': 2000, 'height': 1333, 'bit_depth': 8}})
    scene_of = {}
    for s in stems:
        w, h = dims[s]
        pipe_default.config['output']['width'] = w
        pipe_default.config['output']['height'] = h
        prov, _ = pipe_default.process_file(str(raw_dir / f'{s}.ARW'))
        scene_of[s] = classify_scene(prov)

    # 变体: (名称, 强度, 是否仅暗光桶)
    variants = [
        ('基线', 0.0, False),
        ('DRO0.3全桶', 0.3, False),
        ('DRO0.5全桶', 0.5, False),
        ('DRO0.7全桶', 0.7, False),
        ('DRO0.3仅暗光', 0.3, True),
        ('DRO0.5仅暗光', 0.5, True),
        ('DRO0.7仅暗光', 0.7, True),
    ]

    def eval_all(img_map):
        dets = {c: defaultdict(list) for c in ('晴天', '暗光', '雾天', '雨天')}
        gts_all = {c: defaultdict(list) for c in ('晴天', '暗光', '雾天', '雨天')}
        for s in stems:
            cond = cond_of(tags[s])
            im = cv2.resize(img_map[s], (W, H), interpolation=cv2.INTER_AREA)
            r = model.predict(im, conf=0.05, verbose=False)[0]
            if r.boxes is not None and len(r.boxes):
                for bb, sc, c in zip(r.boxes.xyxy.cpu().numpy(),
                                     r.boxes.conf.cpu().numpy(),
                                     r.boxes.cls.cpu().numpy().astype(int)):
                    dets[cond][c].append((float(sc), *bb.tolist()))
            mid = stem2id[s]
            m = meta_of[mid]
            sx, sy = W / m['width'], H / m['height']
            for a in gts_by_img[mid]:
                cid = class_map.get(a['category_id'])
                if cid is None:
                    continue
                bb = a['bbox']
                gts_all[cond][cid].append((bb[0] * sx, bb[1] * sy,
                                           (bb[0] + bb[2]) * sx, (bb[1] + bb[3]) * sy))
        out = {}
        for cond in gts_all:
            aps = [compute_ap50(dets[cond].get(c, []), g)
                   for c, g in gts_all[cond].items() if g]
            out[cond] = float(np.mean(aps)) if aps else 0.0
        return out

    results = {}
    for name, strength, dark_only in variants:
        cur = {}
        t0 = time.time()
        for s in stems:
            scene = scene_of[s]
            dro = strength if (not dark_only or scene == 'lowlight') else 0.0
            w, h = dims[s]
            pipe = build_pipe(RAW_PARAMS[scene], dro, w, h)
            cur[s], _ = pipe.process_file(str(raw_dir / f'{s}.ARW'))
        r = eval_all(cur)
        results[name] = r
        print(f'{name}: 晴天={r["晴天"]:.3f} 暗光={r["暗光"]:.3f} '
              f'雾天={r["雾天"]:.3f} 雨天={r["雨天"]:.3f}  ({time.time()-t0:.0f}s)', flush=True)

    json.dump(results, open(project_root / 'data/output/exp08_fiveway/sweep_dro.json', 'w'),
              indent=1, ensure_ascii=False)
    print('已保存: sweep_dro.json')


if __name__ == '__main__':
    main()
