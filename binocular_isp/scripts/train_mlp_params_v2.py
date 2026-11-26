#!/usr/bin/env python
"""
MLP 参数回归 v2：训练集 600 张 npy 扫参 + 本地 32 张基准扫参 混合训练

- 监督: 两个扫参 json 的条件池化软标签（softmax τ=0.02）
- 混合训练缓解特征域偏移（npy 渲染特征 vs ARW 管线渲染特征）
- 产出: data/output/exp08_fiveway/mlp_params_v2.json

用法（本地）:
  python scripts/train_mlp_params_v2.py --sweep-npy <服务器拉回的json> [--mix-weight 0.3]
"""

import argparse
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
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7, 16), nn.ReLU(), nn.Linear(16, 4))

    def forward(self, x):
        return self.net(x)


def soft_labels(scores_row, tau):
    sc = np.asarray(scores_row, np.float64)
    w = np.exp((sc - sc.max()) / tau)
    return w / w.sum()


def load_tags(ann_path):
    ann = json.load(open(ann_path, encoding='utf-8'))
    out = {}
    for img in ann['images']:
        out[Path(img['file_name']).stem] = img.get('tag', [])
    return out


def cond_of(t):
    if 'rain' in t:
        return '雨天'
    if 'fog' in t:
        return '雾天'
    if 'low_light' in t:
        return '暗光'
    return '晴天'


def build_samples(sweep, tags):
    """(特征, 条件软标签) 列表"""
    grid = sweep['grid']
    combos = [(e, c, t, s) for e in grid['exposures'] for c in grid['contrasts']
              for t in grid['tones'] for s in grid['sharpens']]
    combo_vec = np.array([[c[0], c[1], c[3], 1.0 if c[2] == 'filmic' else 0.0]
                          for c in combos], np.float32)
    stems = sorted(sweep['features'])
    scores = np.array([[sweep['scores'][str(i)][s] for s in stems]
                       for i in range(len(combos))], np.float32)
    X = []
    Y = []
    for s in stems:
        cond = cond_of(tags.get(s, []))
        members = [k for k, ss in enumerate(stems) if cond_of(tags.get(ss, [])) == cond]
        cond_row = scores[:, members].mean(axis=1)
        w = soft_labels(cond_row, 0.02)
        X.append(sweep['features'][s])
        Y.append((w @ combo_vec).astype(np.float32))
    return np.array(X, np.float32), np.array(Y, np.float32), stems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sweep-npy', default=str(project_root / 'data/output/exp08_fiveway/sweep_npy_data.json'))
    parser.add_argument('--sweep-local', default=str(project_root / 'data/output/exp08_fiveway/sweep_mlp_data.json'))
    parser.add_argument('--mix-weight', type=float, default=0.5,
                        help='本地 32 张基准样本的混合权重（缓解特征域偏移）')
    args = parser.parse_args()

    tags_train = load_tags(project_root.parent / 'AODRaw/annotations/train_annotations.json')
    tags_test = load_tags(project_root.parent / 'AODRaw/annotations/test_annotations.json')

    Xn, Yn, stems_n = build_samples(json.load(open(args.sweep_npy, encoding='utf-8')), tags_train)
    Xl, Yl, stems_l = build_samples(json.load(open(args.sweep_local, encoding='utf-8')), tags_test)
    print(f'训练域样本: {len(Xn)}, 基准域样本: {len(Xl)}')

    # 混合: 按权重对基准域样本重复采样（权重 0.5 = 两域样本数持平）
    rng = np.random.RandomState(0)
    if args.mix_weight > 0 and len(Xl):
        n_rep = max(1, int(round(len(Xn) * args.mix_weight / max(len(Xl), 1))))
        idx = rng.randint(0, len(Xl), len(Xl) * n_rep)
        X = np.concatenate([Xn, Xl[idx]], 0)
        Y = np.concatenate([Yn, Yl[idx]], 0)
    else:
        X, Y = Xn, Yn
    print(f'混合后样本: {len(X)}')

    def norm(x):
        return np.clip((x - FEAT_MIN) / (FEAT_MAX - FEAT_MIN + 1e-8), 0, 1)

    Xn_ = norm(X)
    Yn_ = np.clip((Y - PARAM_MIN) / (PARAM_MAX - PARAM_MIN + 1e-8), 0, 1)

    # 留出 10% 验证（训练域内）
    perm = rng.permutation(len(X))
    n_val = max(1, len(X) // 10)
    tr, va = perm[n_val:], perm[:n_val]
    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-3)
    Xt = torch.tensor(Xn_[tr], dtype=torch.float32)
    Yt = torch.tensor(Yn_[tr], dtype=torch.float32)
    Xv = torch.tensor(Xn_[va], dtype=torch.float32)
    Yv = torch.tensor(Yn_[va], dtype=torch.float32)
    best_va = 1e9
    for step in range(8000):
        opt.zero_grad()
        loss = nn.functional.huber_loss(model(Xt), Yt)
        loss.backward()
        opt.step()
        if step % 500 == 0:
            with torch.no_grad():
                va = nn.functional.huber_loss(model(Xv), Yv).item()
                best_va = min(best_va, va)
    with torch.no_grad():
        va_err = torch.abs(model(Xv) - Yv).mean(0).numpy()
    print('验证 MAE（归一化）:', dict(zip(PARAM_NAMES, va_err.round(3))))
    print('验证 MAE（物理）:', dict(zip(PARAM_NAMES, (va_err * (PARAM_MAX - PARAM_MIN)).round(3))))

    # 最终模型用全部数据
    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-3)
    Xt = torch.tensor(Xn_, dtype=torch.float32)
    Yt = torch.tensor(Yn_, dtype=torch.float32)
    for _ in range(8000):
        opt.zero_grad()
        loss = nn.functional.huber_loss(model(Xt), Yt)
        loss.backward()
        opt.step()

    out = {
        'version': 2,
        'label_method': 'condition-pooled softmax(tau=0.02)',
        'n_train_domain': len(Xn), 'n_bench_domain': len(Xl), 'mix_weight': args.mix_weight,
        'feature_names': FEAT_NAMES,
        'feature_min': FEAT_MIN.tolist(), 'feature_max': FEAT_MAX.tolist(),
        'param_names': PARAM_NAMES,
        'param_min': PARAM_MIN.tolist(), 'param_max': PARAM_MAX.tolist(),
        'w1': model.net[0].weight.detach().numpy().tolist(),
        'b1': model.net[0].bias.detach().numpy().tolist(),
        'w2': model.net[2].weight.detach().numpy().tolist(),
        'b2': model.net[2].bias.detach().numpy().tolist(),
        'val_mae': va_err.tolist(),
    }
    out_path = project_root / 'data/output/exp08_fiveway/mlp_params_v2.json'
    json.dump(out, open(out_path, 'w', encoding='utf-8'), indent=1)
    print(f'已保存: {out_path}')


if __name__ == '__main__':
    main()
