#!/usr/bin/env python
"""
ISPNet 推理: 32 张基准 ARW → 同域学习型 ISP 输出（五方对比第五列）

输入预处理与训练口径一致（官方 downsampled_raw 规格）:
  rawpy 相机白平衡线性 RGB（16bit）→ 归一化 [0,255] → 降采样 2000 宽
输出: sRGB PNG（1280x720 由评测侧统一缩放，这里输出原生降采样分辨率）

用法（本地 adaptiveisp）:
  python scripts/infer_ispnet.py --weights data/best_ispnet.pt
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / 'scripts'))

from train_ispnet import ISPNet


def arw_to_linear_npy(arw_path, width=2000):
    import rawpy
    with rawpy.imread(str(arw_path)) as r:
        rgb16 = r.postprocess(use_camera_wb=True, no_auto_bright=True,
                              output_color=rawpy.ColorSpace.raw, output_bps=16)
    rgb16 = rgb16.astype(np.float32) / 65535.0 * 255.0
    h, w = rgb16.shape[:2]
    scale = width / w
    rgb16 = cv2.resize(rgb16, (width, int(round(h * scale))),
                       interpolation=cv2.INTER_AREA)
    return rgb16


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', default=str(project_root / 'data/models/best_ispnet.pt'))
    parser.add_argument('--arw-dir', default=str(project_root / 'data/input/aodraw_bench/AODRaw/images'))
    parser.add_argument('--out-dir', default=str(project_root / 'data/output/exp08_fiveway/ispnet32'))
    args = parser.parse_args()

    ckpt = torch.load(args.weights, map_location='cpu')
    model = ISPNet()
    model.load_state_dict(ckpt['model'])
    model.eval()
    info = ckpt.get('psnr')
    if info is None:
        info = ckpt.get('val')
    if info is None:
        print(f"权重 epoch {ckpt.get('epoch')}")
    elif isinstance(info, float):
        print(f"权重 epoch {ckpt.get('epoch')}, val {info:.4f}")
    else:
        print(f"权重 epoch {ckpt.get('epoch')}, val {info}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for arw in sorted(Path(args.arw_dir).glob('*.ARW')):
        linear = arw_to_linear_npy(arw)
        x = torch.from_numpy(linear.transpose(2, 0, 1) / 255.0).unsqueeze(0)
        with torch.no_grad():
            srgb = model(x)[0].clamp(0, 1).numpy().transpose(1, 2, 0)
        img = (srgb * 255).astype(np.uint8)
        cv2.imwrite(str(out_dir / f'{arw.stem}.png'), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print(f'  {arw.stem}: {linear.shape[1]}x{linear.shape[0]} → 已保存')

    print(f'完成: {out_dir}')


if __name__ == '__main__':
    main()
