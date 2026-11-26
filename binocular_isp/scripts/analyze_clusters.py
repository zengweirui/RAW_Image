#!/usr/bin/env python
"""
特征空间聚类细分验证：用 600 张训练图的 24 组合扫参分数（零新计算）

回答: "更细的参数划分有没有真实收益"
- 条件级参数（4 桶）→ 簇级参数（k=8/12/16）→ 逐图最优（oracle 上限）
- 全部用 sweep_npy_data.json 的 per-image per-combo 分数做算术，无新评测
- 注意: 簇参数在同一批图上选出 = 训练集内口径（乐观上限），
  但"条件级 vs 簇级 vs oracle"三者同口径，增益对比有效

用法（本地）:
  python scripts/analyze_clusters.py
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root / 'src'))

FEAT_MIN = np.array([0.0, 0.0, 0.0, 0.0, -0.8, 0.0, 0.0], np.float32)
FEAT_MAX = np.array([0.7, 0.5, 0.9, 0.15, 0.8, 0.3, 0.5], np.float32)
COND_OF = {'雨天': 'rain', '雾天': 'fog', '暗光': 'low', '晴天': 'normal'}


def cond_of(tags):
    if 'rain' in tags:
        return 'rain'
    if 'fog' in tags:
        return 'fog'
    if 'low_light' in tags:
        return 'low'
    return 'normal'


def kmeans(X, k, seed=0, iters=50):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(X))[:k]
    C = X[idx].copy()
    for _ in range(iters):
        d = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
        labels = d.argmin(1)
        newC = np.array([X[labels == j].mean(0) if (labels == j).any() else C[j]
                         for j in range(k)])
        if np.abs(newC - C).max() < 1e-8:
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
                  for ci in range(len(combos))], np.float32)   # 24 x N

    ann = json.load(open(project_root.parent / 'AODRaw/annotations/train_annotations.json',
                         encoding='utf-8'))
    tags = {}
    for img in ann['images']:
        tags[Path(img['file_name']).stem] = img.get('tag', [])
    conds = np.array([cond_of(tags.get(s, [])) for s in stems])

    print(f'样本 {len(stems)}，条件分布: ' +
          ' '.join(f'{c}={int((conds == c).sum())}' for c in ('low', 'normal', 'rain', 'fog')))

    # 条件级最优组合
    cond_best = {}
    for c in ('low', 'normal', 'rain', 'fog'):
        m = conds == c
        ci = int(S[:, m].mean(1).argmax())
        cond_best[c] = ci
        print(f'  条件最优 {c}: {combos[ci]}')

    # 基线: 每图用其条件最优组合的分数
    base = np.array([S[cond_best[conds[i]], i] for i in range(len(stems))])
    # oracle: 每图自己的 argmax
    oracle = S.max(0)
    print(f'\n基线（条件级参数）mAP 均值: {base.mean():.4f}')
    print(f'Oracle（逐图最优）mAP 均值: {oracle.mean():.4f}  '
          f'(增益上限 +{oracle.mean() - base.mean():.4f})')

    # 簇级分析
    print()
    for k in (8, 12, 16):
        labels, _ = kmeans(Xn, k)
        # 簇组成（可解释性）
        comp = {}
        for j in range(k):
            members = conds[labels == j]
            if not len(members):
                continue
            hist = {c: int((members == c).sum()) for c in ('low', 'normal', 'rain', 'fog')}
            bright = float(X[labels == j, 0].mean()) * 255
            comp[j] = (hist, bright, int(len(members)))
        # 簇最优组合 + 增益
        gains = np.zeros(len(stems))
        for j in range(k):
            m = labels == j
            if not m.any():
                continue
            ci = int(S[:, m].mean(1).argmax())
            gains[m] = S[ci, m] - base[m]
        print(f'k={k:2d}: 簇级 mAP {float((base + gains).mean()):.4f}  '
              f'(增益 +{float(gains.mean()):.4f}, 占 oracle 增益的 '
              f'{gains.mean() / max(oracle.mean() - base.mean(), 1e-9) * 100:.0f}%)')
        for j, (hist, bright, n) in sorted(comp.items(), key=lambda x: -x[1][1]):
            dom = max(hist, key=hist.get)
            print(f'    簇{j:2d} (n={n:3d}, 亮度 {bright:5.0f}): ' +
                  ' '.join(f'{c}:{v}' for c, v in hist.items()) + f'  主导={dom}')

    # 保存
    out = {'n': len(stems), 'base': float(base.mean()),
           'oracle': float(oracle.mean()),
           'cluster': {}}
    for k in (8, 12, 16):
        labels, _ = kmeans(Xn, k)
        gains = np.zeros(len(stems))
        for j in range(k):
            m = labels == j
            if not m.any():
                continue
            ci = int(S[:, m].mean(1).argmax())
            gains[m] = S[ci, m] - base[m]
        out['cluster'][str(k)] = {'mAP': float((base + gains).mean()),
                                  'gain': float(gains.mean())}
    json.dump(out, open(project_root / 'data/output/exp08_fiveway/cluster_analysis.json', 'w'),
              indent=1)
    print('\n已保存: cluster_analysis.json')


if __name__ == '__main__':
    main()
