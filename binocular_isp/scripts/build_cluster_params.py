#!/usr/bin/env python
"""
构建部署版簇参数表（k=12 簇查表 + 软插值）

- 输入: sweep_npy_data.json（600 训练图 × 24 组合分数）
- 处理: 特征归一化 → k-means(k=12) → 每簇分数聚合 argmax 最优组合
- 输出: exp08_fiveway/cluster_params.json（KB 级部署包:
        质心、簇参数、特征标定统计、训练特征经验范围）

用法（本地）:
  python scripts/build_cluster_params.py
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / 'src'))

FEAT_NAMES = ['brightness', 'contrast', 'highfreq', 'noise', 'colortemp',
              'highlight', 'shadow']
FEAT_MIN = np.array([0.0, 0.0, 0.0, 0.0, -0.8, 0.0, 0.0], np.float32)
FEAT_MAX = np.array([0.7, 0.5, 0.9, 0.15, 0.8, 0.3, 0.5], np.float32)
K = 12


def kmeans(X, k, seed=0, iters=100):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(X))[:k]
    C = X[idx].copy()
    for _ in range(iters):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
        labels = d.argmin(1)
        newC = np.array([X[labels == j].mean(0) if (labels == j).any() else C[j]
                         for j in range(k)])
        if np.abs(newC - C).max() < 1e-10:
            break
        C = newC
    return labels, C


def main():
    data = json.load(open(project_root / 'data/output/exp08_fiveway/sweep_npy_data.json',
                          encoding='utf-8'))
    grid = data['grid']
    combos = list(itertools.product(grid['exposures'], grid['contrasts'],
                                    grid['tones'], grid['sharpens']))
    stems = sorted(data['features'])
    X = np.array([data['features'][s] for s in stems], np.float32)
    Xn = np.clip((X - FEAT_MIN) / (FEAT_MAX - FEAT_MIN + 1e-8), 0, 1)
    S = np.array([[data['scores'][str(ci)][s] for s in stems]
                  for ci in range(len(combos))], np.float32)

    labels, C = kmeans(Xn, K)
    print(f'k={K} 簇大小: ' +
          ' '.join(str(int((labels == j).sum())) for j in range(K)))

    params, sizes = [], []
    for j in range(K):
        m = labels == j
        sizes.append(int(m.sum()))
        ci = int(S[:, m].mean(1).argmax())
        eb, ct, tm, sh = combos[ci]
        params.append({'exposure_bias': float(eb), 'contrast': float(ct),
                       'sharpen_strength': float(sh),
                       'tone_method': tm})
        print(f'  簇{j:2d} (n={sizes[j]:3d}): {combos[ci]}')

    out = {
        'version': 1,
        'description': '部署版簇参数表: k=12 特征空间簇查表 + 软插值（600 训练图扫参聚合）',
        'feature_names': FEAT_NAMES,
        'feature_min': FEAT_MIN.tolist(),
        'feature_max': FEAT_MAX.tolist(),
        'feature_empirical_min': X.min(0).tolist(),
        'feature_empirical_max': X.max(0).tolist(),
        'k': K,
        'centroids': C.tolist(),
        'params': params,
        'temperature': 0.1,
        'fallback': 'RAW_PARAMS 规则（特征超出经验范围时回退）',
        'n_train': len(stems),
    }
    out_path = project_root / 'data/output/exp08_fiveway/cluster_params.json'
    json.dump(out, open(out_path, 'w', encoding='utf-8'), indent=1)
    print(f'已保存: {out_path}')


if __name__ == '__main__':
    main()
