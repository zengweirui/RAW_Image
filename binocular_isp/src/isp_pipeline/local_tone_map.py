"""
线性域局部色调映射（DRO 类模块，结构性改进实验）

原理: 在去马赛克后的线性 RGB 上做 retinex 式增益图——
  亮度图高斯模糊得到"局部环境亮度" base，
  暗区按 (图像均值/base)^strength 提亮（阴影提升），
  亮区增益收敛到 1（不破坏高光）——局部版的 filmic 阴影提升。

对比 filmic（全局 S 曲线）: DRO 的增益是逐像素自适应的，
  能同时提升暗角细节、保留亮区层次——相机机内 DRO 的简化形态。
"""

import cv2
import numpy as np


def apply_dro(linear_rgb, strength=0.5, sigma=16.0, max_gain=4.0):
    """
    线性域局部色调映射（linear_rgb: HxWx3 float32 [0,1]）

    strength: 阴影提升强度（0=关闭，0.3 温和，0.5 标准，0.8 强）
    sigma: 环境亮度估计的高斯尺度（越大越"全局"）
    max_gain: 暗区增益上限（防噪声爆炸）
    返回: 处理后的线性 RGB [0,1]
    """
    if strength <= 0:
        return linear_rgb
    r, g, b = linear_rgb[..., 0], linear_rgb[..., 1], linear_rgb[..., 2]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    base = cv2.GaussianBlur(lum, (0, 0), sigma)
    base = np.maximum(base, 1e-4)
    target = float(base.mean())
    gain = (target / base) ** strength
    gain = np.clip(gain, 1.0 / max_gain, max_gain)
    return np.clip(linear_rgb * gain[..., None], 0, 1).astype(np.float32)
