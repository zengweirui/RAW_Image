#!/usr/bin/env python
"""
传统 ISP 版训练数据生成（对照实验用）

把 AODRaw 训练集 JPG 用"固定传统参数"处理（与管线 simple_tone_map/unsharp
在 gamma 域等价: 曝光+0.3档、对比度1.1、温和锐化0.5——代表传统固定调教，
无场景自适应、无门控锐化等本项目创新内容），生成对照训练集。

用法（服务器）:
  python trad_train_prep.py --src /home/zeng/datasets/aodraw/images/train \
      --out /home/zeng/datasets/aodraw_trad
"""

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

FIXED_TRAD = dict(gain=2.0 ** 0.3, contrast=1.1, sharpen=0.5)


def apply_trad(img):
    im = img.astype(np.float32) * FIXED_TRAD['gain']
    gray = im.mean(axis=(0, 1), keepdims=True)
    im = (im - gray) * FIXED_TRAD['contrast'] + gray
    if FIXED_TRAD['sharpen'] > 0:
        blurred = cv2.GaussianBlur(im, (0, 0), 1.0)
        im = im + FIXED_TRAD['sharpen'] * (im - blurred)
    return np.clip(im, 0, 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', required=True, help='原训练图像目录')
    parser.add_argument('--out', required=True, help='对照数据集根目录')
    args = parser.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    out_imgs = out / 'images' / 'train'
    out_labels = out / 'labels' / 'train'
    out_imgs.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    imgs = sorted(src.glob('*.JPG'))
    print(f'共 {len(imgs)} 张')
    for i, p in enumerate(imgs):
        im = cv2.imread(str(p))
        cv2.imwrite(str(out_imgs / p.name), apply_trad(im))
        if (i + 1) % 1000 == 0:
            print(f'  进度 {i+1}/{len(imgs)}')

    # 标签直接复制（文件名一致）
    label_src = src.parent.parent / 'labels' / 'train'
    for t in label_src.glob('*.txt'):
        shutil.copy(t, out_labels / t.name)

    # data.yaml
    yaml_lines = [
        f'path: {out.resolve()}',
        'train: images/train',
        'val: /home/zeng/datasets/aodraw_val/images/train',
        '',
        'nc: 33',
    ]
    with open(Path(src).parent.parent / 'data.yaml', encoding='utf-8') as f:
        yaml_lines += [l for l in f.read().splitlines() if l.startswith('names') or l[0].isdigit() or l.startswith('  ')]
    (out / 'data.yaml').write_text('\n'.join(yaml_lines), encoding='utf-8')
    print(f'完成: {out}')


if __name__ == '__main__':
    main()
