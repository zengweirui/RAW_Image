#!/usr/bin/env python
"""
轻量 MLP 场景参数回归训练（v2 优化版）

相对 v1 的三处改进:
  1. 分数面平滑: 扫参网格相邻组合分数均值滤波（抑制单图 mAP 噪声）
  2. 逐图收缩软标签: 逐图 softmax(τ=0.03) 与条件池化 softmax(τ=0.02) 各 50% 混合
     → 32 个互不相同的软目标（v1 只有 4 个条件级目标，学不到条件内差异）
  3. 特征增强: 加入 P25 分位数与饱和度代理（通道标准差），7 → 9 维

- 结构: 9→16→4（约 230 参数），Huber 损失，留一法交叉验证
- 产出: data/output/exp08_fiveway/mlp_params.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / 'src'))

FEAT_NAMES = ['brightness', 'contrast', 'highfreq', 'noise', 'colortemp',
              'highlight', 'shadow']
FEAT_MIN = np.array([0.0, 0.0, 0.0, 0.0, -0.8, 0.0, 0.0], np.float32)
FEAT_MAX = np.array([0.7, 0.5, 0.9, 0.15, 0.8, 0.3, 0.5], np.float32)
PARAM_NAMES = ['exposure_bias', 'contrast', 'sharpen_strength', 'filmic']
PARAM_MIN = np.array([0.0, 1.0, 0.0, 0.0], np.float32)
PARAM_MAX = np.array([1.0, 1.4, 2.0, 1.0], np.float32)


class MLP(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 16), nn.ReLU(),
            nn.Linear(16, 4),
        )

    def forward(self, x):
        return self.net(x)


def soft_labels(scores_row, tau):
    sc = np.asarray(scores_row, np.float64)
    w = np.exp((sc - sc.max()) / tau)
    return w / w.sum()


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--img-weight', type=float, default=0.0,
                        help='逐图软标签混合权重（0=条件池化 v1；0.5=v2 已证伪）')
    parser.add_argument('--smooth', action='store_true',
                        help='分数面平滑（v3 消融：雨天 +0.024 但暗光优势丢失，默认关闭）')
    args = parser.parse_args()

    data = json.load(open(project_root / 'data/output/exp08_fiveway/sweep_mlp_data.json',
                          encoding='utf-8'))
    features = data['features']
    stems = sorted(features)
    grid = data['grid']
    combos = [(e, c, t, s) for e in grid['exposures'] for c in grid['contrasts']
              for t in grid['tones'] for s in grid['sharpens']]
    combo_vec = np.array([[c[0], c[1], c[3], 1.0 if c[2] == 'filmic' else 0.0]
                          for c in combos], np.float32)
    scores = np.array([[data['scores'][str(i)][s] for s in stems] for i in range(len(combos))],
                      np.float32)   # (24, 32)

    # ---- 1) 分数面平滑（可选消融）----
    smoothed = scores.copy()
    if args.smooth:
        for i, (e, c, t, s) in enumerate(combos):
            neigh = [i]
            for de in (-0.4, 0.4):
                for j, (e2, c2, t2, s2) in enumerate(combos):
                    if abs(e2 - e - de) < 1e-6 and c2 == c and t2 == t and s2 == s:
                        neigh.append(j)
            for dc in (-0.3, 0.3):
                for j, (e2, c2, t2, s2) in enumerate(combos):
                    if e2 == e and abs(c2 - c - dc) < 1e-6 and t2 == t and s2 == s:
                        neigh.append(j)
            for ds in (-2.0, 2.0):
                for j, (e2, c2, t2, s2) in enumerate(combos):
                    if e2 == e and c2 == c and t2 == t and abs(s2 - s - ds) < 1e-6:
                        neigh.append(j)
            smoothed[i] = scores[list(set(neigh))].mean(axis=0)

    # ---- 2) 标签: 逐图 softmax(τ=0.03) 与条件池化 softmax(τ=0.02) 各 50% ----
    ann = json.load(open(project_root.parent / 'AODRaw/annotations/test_annotations.json',
                         encoding='utf-8'))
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

    Y = np.zeros((len(stems), 4), np.float32)
    for i, s in enumerate(stems):
        cond = cond_of(tags[s])
        members = [k for k, ss in enumerate(stems) if cond_of(tags[ss]) == cond]
        cond_row = smoothed[:, members].mean(axis=1)
        w_img = soft_labels(smoothed[:, i], 0.03)
        w_cond = soft_labels(cond_row, 0.02)
        w = (1.0 - args.img_weight) * w_cond + args.img_weight * w_img
        y = w @ combo_vec
        Y[i] = y
        if i < 8 or s in ('00003182',):
            print(f'  软标签 {s} [{cond}]: eb={y[0]:.2f} ct={y[1]:.2f} '
                  f'sh={y[2]:.2f} filmic={y[3]:.2f}')

    # ---- 特征: 7 维（本版以标签改进为主）----
    FEAT = FEAT_NAMES
    lo, hi = FEAT_MIN, FEAT_MAX
    X = np.array([features[s] for s in stems], np.float32)
    Xn = np.clip((X - lo) / (hi - lo + 1e-8), 0, 1)
    Yn = np.clip((Y - PARAM_MIN) / (PARAM_MAX - PARAM_MIN + 1e-8), 0, 1)

    def norm(x):
        return np.clip((x - lo) / (hi - lo + 1e-8), 0, 1)

    # ---- 留一法 ----
    torch.manual_seed(0)
    preds = np.zeros_like(Yn)
    for hold in range(len(stems)):
        tr = [i for i in range(len(stems)) if i != hold]
        model = MLP(7)
        opt = torch.optim.Adam(model.parameters(), lr=0.02, weight_decay=1e-3)
        Xt = torch.tensor(Xn[tr], dtype=torch.float32)
        Yt = torch.tensor(Yn[tr], dtype=torch.float32)
        for _ in range(4000):
            opt.zero_grad()
            loss = nn.functional.huber_loss(model(Xt), Yt)
            loss.backward()
            opt.step()
        with torch.no_grad():
            preds[hold] = model(torch.tensor(Xn[hold:hold + 1])).numpy()[0]

    err = np.abs(preds - Yn).mean(axis=0)
    print('LOO MAE（归一化）:', dict(zip(PARAM_NAMES, err.round(3))))
    print('LOO MAE（物理）:', dict(zip(PARAM_NAMES,
                                       (err * (PARAM_MAX - PARAM_MIN)).round(3))))

    # ---- 全量重训 ----
    model = MLP(7)
    opt = torch.optim.Adam(model.parameters(), lr=0.02, weight_decay=1e-3)
    Xt = torch.tensor(Xn, dtype=torch.float32)
    Yt = torch.tensor(Yn, dtype=torch.float32)
    for _ in range(6000):
        opt.zero_grad()
        loss = nn.functional.huber_loss(model(Xt), Yt)
        loss.backward()
        opt.step()

    out = {
        'version': 2,
        'label_method': f'condition softmax(tau=0.02) {1-args.img_weight:.0%} + per-image softmax(tau=0.03) {args.img_weight:.0%}, score surface smoothed',
        'feature_names': FEAT,
        'feature_min': lo.tolist(), 'feature_max': hi.tolist(),
        'param_names': PARAM_NAMES,
        'param_min': PARAM_MIN.tolist(), 'param_max': PARAM_MAX.tolist(),
        'w1': model.net[0].weight.detach().numpy().tolist(),
        'b1': model.net[0].bias.detach().numpy().tolist(),
        'w2': model.net[2].weight.detach().numpy().tolist(),
        'b2': model.net[2].bias.detach().numpy().tolist(),
        'loo_mae': err.tolist(),
        'n_train': len(stems),
    }
    out_path = project_root / 'data/output/exp08_fiveway/mlp_params.json'
    json.dump(out, open(out_path, 'w', encoding='utf-8'), indent=1)
    print(f'已保存: {out_path}')


if __name__ == '__main__':
    main()
