"""
场景自适应 ISP 参数模块（任务驱动 ISP 的最小可行实现）

基于本项目实验数据确定场景判别规则与参数组：
  - dark_isp_study（40张暗光图×16组参数）: 暗光最优 = 提亮1档 + 不锐化 + 不加对比度
  - tune_exposure（27组参数×4条件）: 雨/雾最优 = 锐化增强 + 适度对比度
  - aodraw_benchmark 实测统计: 暗光亮度均值 49~59，雨/雾对比度 29~43，晴天对比度 48~64
     → 阈值: 亮度<70 判暗光；亮度正常但对比度<35 判雨/雾

用法:
    from isp_pipeline.adaptive_params import get_srgb_overrides
    params = get_srgb_overrides(img)   # {'exposure_bias':.., 'contrast':.., 'sharpen_strength':..}
"""

import cv2
import numpy as np

# 各场景的管线参数组（JPG 域，v_adapt 训练与演示口径——勿动，动则需重训 v_adapt）
PARAMS = {
    'lowlight': dict(exposure_bias=1.0, contrast=1.0, sharpen_strength=0.0),   # 暗光: 只提亮
    'weather':  dict(exposure_bias=0.7, contrast=1.3, sharpen_strength=2.0),   # 雨/雾: 强锐化
    'normal':   dict(exposure_bias=0.3, contrast=1.2, sharpen_strength=1.0),   # 正常: 温和
}

# RAW 域参数组（RAW 管线输出用，五方对比"自研"列口径，可独立调优）
RAW_PARAMS = {
    # 暗光: filmic S 曲线（阴影提升+高光滚降 ≈ 简化 DRO）+ 提亮 0.7 档 + 轻度对比
    # 来源: 五方对比雨天专项（2026-11-04）——线性+提亮1.0 在暗雨上 0.476，
    #       filmic+0.7+对比1.1 达 0.693（追平相机直出 0.712），暗光 0.527 ≈ 相机 0.524
    'lowlight': dict(exposure_bias=0.7, contrast=1.1, sharpen_strength=0.0, tone_method='filmic'),
    'weather':  dict(exposure_bias=0.7, contrast=1.3, sharpen_strength=2.0, tone_method='linear'),
    'normal':   dict(exposure_bias=0.3, contrast=1.2, sharpen_strength=1.0, tone_method='linear'),
}

BRIGHTNESS_THRESH = 70.0   # 灰度均值阈值（暗光判别）
CONTRAST_THRESH = 35.0     # 灰度标准差阈值（雨/雾判别）


def scene_stats(img):
    """计算场景统计量（img: BGR uint8 HxWx3）"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return {'brightness': float(gray.mean()), 'contrast': float(gray.std())}


def classify_scene(img, brightness_thresh=BRIGHTNESS_THRESH, contrast_thresh=CONTRAST_THRESH):
    """场景判别: lowlight / weather / normal"""
    s = scene_stats(img)
    if s['brightness'] < brightness_thresh:
        return 'lowlight'
    if s['contrast'] < contrast_thresh:
        return 'weather'
    return 'normal'


def get_srgb_overrides(img):
    """根据图像内容返回管线 srgb 参数覆盖（可直接喂给 simple_tone_map / unsharp）。
    RAW 域参数组（管线 RAW 输出调优而来，见实验四/五）。"""
    return dict(PARAMS[classify_scene(img)])


def get_jpg_overrides(img):
    """JPG 域场景参数（对相机已处理图像做二次处理时使用）。

    与 RAW 域的区别: 相机 JPG 已提亮过，暗光场景再提亮 1 档会放大噪声、
    检测反而退步（实测 -0.009）。JPG 域暗光按亮度分级提亮:
      灰度均值 <45 (重度暗, 含受益于提亮的暗雾天) → 保留提亮1档
      灰度均值 45~70 (轻度暗, 纯暗光)           → 只提亮0.26档(增益1.2, 实测最优)
    来源: dark_jpg_gain_sweep.py + 对称对比实验（v_adapt 口径）。
    """
    scene = classify_scene(img)
    p = dict(PARAMS[scene])
    if scene == 'lowlight':
        gray_mean = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())
        p['exposure_bias'] = 1.0 if gray_mean < 45.0 else 0.26
    return p
