#!/usr/bin/env python
"""
自适应 ISP 版训练数据生成（与 trad_train_prep 完全对称）

每张训练图: 场景判别（亮度/对比度统计量）→ 套对应自适应参数组
（与演示脚本 make_demo_video.py 的"现阶段"处理完全一致，
保证训练域 = 演示域 = 测试域）

用法（服务器）:
  python adapt_train_prep.py --src /home/zeng/datasets/aodraw/images/train \
      --out /home/zeng/datasets/aodraw_adapt
"""

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, '/home/zeng/binocular_isp/src')
from isp_pipeline.adaptive_params import classify_scene, PARAMS


def apply_adaptive(img):
    """与 make_demo_video.py 现阶段处理完全一致（含两级增益）"""
    scene = classify_scene(img)
    p = dict(PARAMS[scene])
    if scene == 'lowlight':
        # 亮度分级提亮: 重度暗(<45, 含受益于提亮的暗雾天)保持2.0; 轻度暗(纯暗光)用1.2
        gray_mean = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
        gain = 2.0 if gray_mean < 45 else 1.2
    else:
        gain = 2.0 ** p.get('exposure_bias', 0.0)
    im = img.astype(np.float32) * gain
    if p['contrast'] != 1.0:
        gray = im.mean(axis=(0, 1), keepdims=True)
        im = (im - gray) * p['contrast'] + gray
    if p['sharpen_strength'] > 0:
        blurred = cv2.GaussianBlur(im, (0, 0), 1.0)
        im = im + p['sharpen_strength'] * (im - blurred)
    return np.clip(im, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    out_imgs = out / 'images' / 'train'
    out_labels = out / 'labels' / 'train'
    out_imgs.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    imgs = sorted(src.glob('*.JPG'))
    print(f'共 {len(imgs)} 张')
    from collections import Counter
    cnt = Counter()
    for i, p in enumerate(imgs):
        im = cv2.imread(str(p))
        scene = classify_scene(im)
        cnt[scene] += 1
        cv2.imwrite(str(out_imgs / p.name), apply_adaptive(im))
        if (i + 1) % 1000 == 0:
            print(f'  进度 {i+1}/{len(imgs)}')

    print('场景分布:', dict(cnt))

    label_src = src.parent.parent / 'labels' / 'train'
    for t in label_src.glob('*.txt'):
        shutil.copy(t, out_labels / t.name)

    yaml_lines = [
        f'path: {out.resolve()}',
        'train: images/train',
        'val: /home/zeng/datasets/aodraw_val/images/train',
        '',
        'nc: 33',
    ]
    with open(src.parent.parent / 'data.yaml', encoding='utf-8') as f:
        yaml_lines += [l for l in f.read().splitlines() if l.startswith('names') or l[0].isdigit() or l.startswith('  ')]
    (out / 'data.yaml').write_text('\n'.join(yaml_lines), encoding='utf-8')
    print(f'完成: {out}')


if __name__ == '__main__':
    main()
