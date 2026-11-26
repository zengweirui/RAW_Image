#!/usr/bin/env python
"""
生成 32 张基准 ARW 的场景自适应管线输出（RAW 域，五方对比"自研"列 + 检测器不变性验证用）

流程: 默认参数渲染一次 → classify_scene 判场景 → get_srgb_overrides 取场景参数
      → 带覆盖参数重跑管线 → 存 PNG（data/output/adaptive_raw32/）

输出分辨率 = 官方 downsample_scale3 标注中该图的原生尺寸（2000×1333 / 2000×1125），
保证官方检测器评测时 GT 坐标口径一致（不变性验证要求）。

用法（本地 adaptiveisp 环境）:
  python scripts/gen_adaptive_outputs.py
"""

import json
import sys
import time
from pathlib import Path

import cv2

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / 'src'))

from isp_pipeline.pipeline import ISPPipeline
from isp_pipeline.adaptive_params import classify_scene, RAW_PARAMS

ANN = project_root.parent / 'AODRaw/annotations/test_annotations_downsample_scale3_bbox_min_size32.json'


def native_dims():
    ann = json.load(open(ANN, encoding='utf-8'))
    out = {}
    for img in ann['images']:
        stem = img['file_name'].split('/')[-1].rsplit('.', 1)[0]
        out[stem] = (img['width'], img['height'])
    return out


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
    raw_dir = project_root / 'data/input/aodraw_bench/AODRaw/images'
    out_dir = project_root / 'data/output/exp08_fiveway/adaptive_raw32'
    out_dir.mkdir(parents=True, exist_ok=True)

    dims = native_dims()
    counts = {}
    for raw_path in sorted(raw_dir.glob('*.ARW')):
        stem = raw_path.stem
        if stem not in dims:
            print(f'  ! 跳过 {stem}（不在官方标注中）')
            continue
        out_path = out_dir / f'{stem}.png'
        if out_path.exists():
            print(f'  跳过 {stem}（已存在）')
            continue
        w, h = dims[stem]
        t0 = time.time()
        # 判别用默认参数渲染（与 adaptive_params 标定统计同口径: 暗光亮度 49~59 等）
        prov, _ = pipeline_for({}, w, h).process_file(str(raw_path))
        scene = classify_scene(prov)
        p = dict(RAW_PARAMS[scene])
        out, _ = pipeline_for(p, w, h).process_file(str(raw_path))
        cv2.imwrite(str(out_path), out)
        counts[scene] = counts.get(scene, 0) + 1
        print(f'  {stem} {w}x{h}: {scene} ({p})  耗时 {time.time()-t0:.1f}s')
    print(f'\n完成，共 {sum(counts.values())} 张，场景分布 {counts}')
    print(f'输出目录: {out_dir}')


if __name__ == '__main__':
    main()
