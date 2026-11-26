#!/usr/bin/env python
"""
自研-MLP 版输出生成：判别渲染 → 7 维特征 → MLP 回归参数 → 最终渲染

与 gen_adaptive_outputs.py 同流程，仅参数来源从 RAW_PARAMS 查表换成 MLP 回归。
输出: data/output/exp08_fiveway/adaptive_raw32_mlp/

用法（本地）:
  python scripts/gen_mlp_outputs.py
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / 'src'))
sys.path.insert(0, str(project_root / 'scripts'))

from isp_pipeline.pipeline import ISPPipeline
from sweep_mlp_params import extract_features

ANN = project_root.parent / 'AODRaw/annotations/test_annotations_downsample_scale3_bbox_min_size32.json'
MLP_FILE = project_root / 'data/output/exp08_fiveway/mlp_params.json'


def parse_args():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec', default=str(MLP_FILE), help='MLP 权重 json')
    return parser.parse_args()


def mlp_forward(x, spec):
    w1 = np.array(spec['w1'], np.float32)
    b1 = np.array(spec['b1'], np.float32)
    w2 = np.array(spec['w2'], np.float32)
    b2 = np.array(spec['b2'], np.float32)
    h = np.maximum(x @ w1.T + b1, 0)
    return h @ w2.T + b2


def mlp_params(features, spec):
    lo = np.array(spec['feature_min'], np.float32)
    hi = np.array(spec['feature_max'], np.float32)
    pmin = np.array(spec['param_min'], np.float32)
    pmax = np.array(spec['param_max'], np.float32)
    x = np.clip((np.array(features, np.float32) - lo) / (hi - lo + 1e-8), 0, 1)
    yn = mlp_forward(x, spec)
    y = yn * (pmax - pmin) + pmin
    eb, ct, sh, filmic = float(y[0]), float(y[1]), float(y[2]), float(y[3])
    return {'exposure_bias': eb, 'contrast': ct,
            'sharpen_strength': sh,
            'tone_method': 'filmic' if filmic > 0.5 else 'linear'}


def pipeline_for(p, width, height):
    sharpen = p.get('sharpen_strength', 0.0)
    return ISPPipeline({
        'isp': {
            'srgb': {
                'exposure_bias': p.get('exposure_bias', 0.0),
                'contrast': p.get('contrast', 1.0),
                'tone_method': p.get('tone_method', 'linear'),
            },
            'sharpen': {
                'method': 'unsharp' if sharpen > 0 else 'none',
                'strength': sharpen,
            },
        },
        'output': {'width': width, 'height': height, 'bit_depth': 8},
    })


def main():
    args = parse_args()
    spec = json.load(open(args.spec, encoding='utf-8'))
    ann = json.load(open(ANN, encoding='utf-8'))
    dims = {}
    for img in ann['images']:
        dims[Path(img['file_name']).stem] = (img['width'], img['height'])

    raw_dir = project_root / 'data/input/aodraw_bench/AODRaw/images'
    out_dir = project_root / 'data/output/exp08_fiveway/adaptive_raw32_mlp'
    out_dir.mkdir(parents=True, exist_ok=True)

    pipe_default = ISPPipeline({'output': {'width': 2000, 'height': 1333, 'bit_depth': 8}})
    for raw_path in sorted(raw_dir.glob('*.ARW')):
        s = raw_path.stem
        w, h = dims[s]
        prov, _ = pipeline_for({}, w, h).process_file(str(raw_path))
        feats = extract_features(prov)
        p = mlp_params(feats, spec)
        print(f'  {s}: ' + ' '.join(f'{v:.3f}' for v in feats) +
              f' → eb={p["exposure_bias"]:.2f} ct={p["contrast"]:.2f} '
              f'sh={p["sharpen_strength"]:.2f} {p["tone_method"]}')
        out, _ = pipeline_for(p, w, h).process_file(str(raw_path))
        cv2.imwrite(str(out_dir / f'{s}.png'), out)
    print(f'完成: {out_dir}')


if __name__ == '__main__':
    main()
