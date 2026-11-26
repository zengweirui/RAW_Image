"""
部署版场景参数模块：k=12 特征空间簇查表 + 软插值

- 推理: 7 维特征 → 距 12 个质心距离 → softmax 软归属 → 加权参数
- hard 模式: 最近质心直接查表（嵌入式友好）
- 特征超出训练经验范围 → 返回 None（调用方回退 RAW_PARAMS 规则 + 告警）

用法:
    from isp_pipeline.cluster_params import load_cluster_spec, cluster_predict
    spec = load_cluster_spec('cluster_params.json')
    params = cluster_predict(features, spec)   # None 表示需回退
"""

import json

import numpy as np


def load_cluster_spec(path):
    return json.load(open(path, encoding='utf-8'))


def _normalize(features, spec):
    lo = np.array(spec['feature_min'], np.float32)
    hi = np.array(spec['feature_max'], np.float32)
    return np.clip((np.array(features, np.float32) - lo) / (hi - lo + 1e-8), 0, 1)


def _in_empirical_range(features, spec, margin=0.2):
    lo = np.array(spec['feature_empirical_min'], np.float32)
    hi = np.array(spec['feature_empirical_max'], np.float32)
    f = np.array(features, np.float32)
    span = hi - lo + 1e-8
    return bool(((f >= lo - margin * span) & (f <= hi + margin * span)).all())


def cluster_predict(features, spec, hard=False):
    """返回管线参数 dict；特征超范围时返回 None（调用方回退规则）"""
    if not _in_empirical_range(features, spec):
        return None
    x = _normalize(features, spec)
    C = np.array(spec['centroids'], np.float32)
    d2 = ((C - x[None, :]) ** 2).sum(1)
    if hard:
        w = np.zeros(len(C), np.float32)
        w[int(d2.argmin())] = 1.0
    else:
        w = np.exp(-d2 / spec.get('temperature', 0.1))
        w = w / w.sum()
    ps = spec['params']
    exposure = float(sum(w[i] * ps[i]['exposure_bias'] for i in range(len(ps))))
    contrast = float(sum(w[i] * ps[i]['contrast'] for i in range(len(ps))))
    sharpen = float(sum(w[i] * ps[i]['sharpen_strength'] for i in range(len(ps))))
    filmic = float(sum(w[i] * (1.0 if ps[i]['tone_method'] == 'filmic' else 0.0)
                       for i in range(len(ps))))
    return {'exposure_bias': exposure, 'contrast': contrast,
            'sharpen_strength': sharpen,
            'tone_method': 'filmic' if filmic > 0.5 else 'linear'}
