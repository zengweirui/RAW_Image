#!/usr/bin/env python
"""
MLP 参数回归的监督数据生成：32 张基准图逐图扫参

- 每图: 默认参数渲染（判别口径）→ 7 维场景特征
- 扫参网格: exposure {0.3, 0.7, 1.0} × contrast {1.0, 1.3} × tone {linear, filmic}
            × sharpen {0, 2.0} = 24 组合
- 每组合对每图: 管线渲染 + v2 评测 per-image mAP50
- 每图最优组合 → (特征, 最优参数) 监督对 → sweep_mlp_data.json

用法（本地）:
  python scripts/sweep_mlp_params.py
"""

import itertools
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
from aodraw_benchmark import build_class_map, compute_ap50

W, H = 1280, 720
EXPOSURES = [0.3, 0.7, 1.0]
CONTRASTS = [1.0, 1.3]
TONES = ['linear', 'filmic']
SHARPENS = [0.0, 2.0]


def extract_features(im):
    """7 维场景特征（im: BGR uint8）"""
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F).var()
    resid = gray - cv2.GaussianBlur(gray, (3, 3), 0)
    b, g, r = (im.astype(np.float32).mean(axis=(0, 1)) + 1e-6)
    return [
        float(gray.mean()) / 255.0,          # 亮度
        float(gray.std()) / 255.0,           # 对比度
        float(np.log1p(lap)) / 12.0,         # 高频能量
        float(resid.std()) / 255.0,          # 噪声
        float(np.log(r / b)),                # 色温（R/B 对数比）
        float((gray > 250).mean()),          # 高光占比
        float((gray < 10).mean()),           # 阴影占比
    ]


def main():
    ann = json.load(open(project_root.parent / 'AODRaw/annotations/test_annotations.json',
                         encoding='utf-8'))
    tags = {}
    for img in ann['images']:
        tags[Path(img['file_name']).stem] = img.get('tag', [])

    from ultralytics import YOLO
    model = YOLO(str(project_root / 'data/models/best_v2.pt'))
    class_map = build_class_map(ann['categories'], model.names)
    gts_by_img = defaultdict(list)
    for a in ann['annotations']:
        gts_by_img[a['image_id']].append(a)
    stem2id = {Path(i['file_name']).stem: i['id'] for i in ann['images']}
    meta_of = {i['id']: i for i in ann['images']}

    raw_dir = project_root / 'data/input/aodraw_bench/AODRaw/images'
    stems = sorted(p.stem for p in raw_dir.glob('*.ARW'))
    print(f'共 {len(stems)} 张基准图')

    # 判别用默认参数渲染 + 特征
    pipe_default = ISPPipeline({'output': {'width': W, 'height': H, 'bit_depth': 8}})
    features = {}
    for s in stems:
        prov, _ = pipe_default.process_file(str(raw_dir / f'{s}.ARW'))
        features[s] = extract_features(prov)
        print(f'  特征 {s}: ' + ' '.join(f'{v:.3f}' for v in features[s]))

    combos = list(itertools.product(EXPOSURES, CONTRASTS, TONES, SHARPENS))
    print(f'扫参组合: {len(combos)}')

    scores = defaultdict(dict)   # combo_idx -> stem -> per-image mAP50
    t0 = time.time()
    for ci, (eb, ct, tm, sh) in enumerate(combos):
        pipe = ISPPipeline({'isp': {'srgb': {'exposure_bias': eb, 'contrast': ct,
                                             'tone_method': tm},
                                    'sharpen': {'method': 'unsharp' if sh > 0 else 'none',
                                                'strength': sh}},
                            'output': {'width': W, 'height': H, 'bit_depth': 8}})
        for s in stems:
            im, _ = pipe.process_file(str(raw_dir / f'{s}.ARW'))
            r = model.predict(im, conf=0.05, verbose=False)[0]
            dets = defaultdict(list)
            if r.boxes is not None and len(r.boxes):
                for bb, sc, c in zip(r.boxes.xyxy.cpu().numpy(),
                                     r.boxes.conf.cpu().numpy(),
                                     r.boxes.cls.cpu().numpy().astype(int)):
                    dets[c].append((float(sc), *bb.tolist()))
            gts_all = defaultdict(list)
            mid = stem2id[s]
            meta = meta_of[mid]
            sx, sy = W / meta['width'], H / meta['height']
            for a in gts_by_img[mid]:
                cid = class_map.get(a['category_id'])
                if cid is None:
                    continue
                bb = a['bbox']
                gts_all[cid].append((bb[0] * sx, bb[1] * sy,
                                     (bb[0] + bb[2]) * sx, (bb[1] + bb[3]) * sy))
            aps = [compute_ap50(dets.get(c, []), g) for c, g in gts_all.items() if g]
            scores[ci][s] = float(np.mean(aps)) if aps else 0.0
        el = time.time() - t0
        done = ci + 1
        print(f'  [{done}/{len(combos)}] eb={eb} ct={ct} tm={tm} sh={sh}  '
              f'已用时 {el/60:.0f}min 预计总 {el/done*len(combos)/60:.0f}min', flush=True)

    # 每图最优组合
    best_of = {}
    for s in stems:
        ci = max(range(len(combos)), key=lambda i: scores[i][s])
        best_of[s] = {'combo': combos[ci], 'score': scores[ci][s]}
    for s in stems:
        print(f'  最优 {s}: {best_of[s]["combo"]}  mAP={best_of[s]["score"]:.3f}')

    out = project_root / 'data/output/exp08_fiveway/sweep_mlp_data.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({
        'grid': {'exposures': EXPOSURES, 'contrasts': CONTRASTS,
                 'tones': TONES, 'sharpens': SHARPENS},
        'features': features,
        'scores': {str(k): v for k, v in scores.items()},
        'best_of': best_of,
    }, open(out, 'w', encoding='utf-8'), indent=1)
    print(f'已保存: {out}')


if __name__ == '__main__':
    main()
