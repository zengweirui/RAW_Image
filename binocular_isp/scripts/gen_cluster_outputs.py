#!/usr/bin/env python
"""
部署版簇参数输出生成：判别渲染 → 7 维特征 → 簇查表/软插值 → 最终渲染

特征超范围时回退 RAW_PARAMS 规则（安全网）。
输出: data/output/exp08_fiveway/adaptive_raw32_cluster/

用法（本地）:
  python scripts/gen_cluster_outputs.py
"""

import json
import sys
from pathlib import Path

import cv2

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / 'src'))
sys.path.insert(0, str(project_root / 'scripts'))

from isp_pipeline.pipeline import ISPPipeline
from isp_pipeline.adaptive_params import classify_scene, RAW_PARAMS
from isp_pipeline.cluster_params import load_cluster_spec, cluster_predict
from sweep_mlp_params import extract_features

ANN = project_root.parent / 'AODRaw/annotations/test_annotations_downsample_scale3_bbox_min_size32.json'
SPEC_FILE = project_root / 'data/output/exp08_fiveway/cluster_params.json'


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
    spec = load_cluster_spec(SPEC_FILE)
    ann = json.load(open(ANN, encoding='utf-8'))
    dims = {}
    for img in ann['images']:
        dims[Path(img['file_name']).stem] = (img['width'], img['height'])

    raw_dir = project_root / 'data/input/aodraw_bench/AODRaw/images'
    out_dir = project_root / 'data/output/exp08_fiveway/adaptive_raw32_cluster'
    out_dir.mkdir(parents=True, exist_ok=True)

    pipe_default = ISPPipeline({'output': {'width': 2000, 'height': 1333, 'bit_depth': 8}})
    n_fallback = 0
    for raw_path in sorted(raw_dir.glob('*.ARW')):
        s = raw_path.stem
        w, h = dims[s]
        prov, _ = pipeline_for({}, w, h).process_file(str(raw_path))
        feats = extract_features(prov)
        p = cluster_predict(feats, spec)
        if p is None:
            p = dict(RAW_PARAMS[classify_scene(prov)])
            n_fallback += 1
            print(f'  {s}: 特征超范围 → 回退规则 {p}')
        else:
            print(f'  {s}: eb={p["exposure_bias"]:.2f} ct={p["contrast"]:.2f} '
                  f'sh={p["sharpen_strength"]:.2f} {p["tone_method"]}')
        out, _ = pipeline_for(p, w, h).process_file(str(raw_path))
        cv2.imwrite(str(out_dir / f'{s}.png'), out)
    print(f'完成: {out_dir}（回退 {n_fallback}/32）')


if __name__ == '__main__':
    main()
