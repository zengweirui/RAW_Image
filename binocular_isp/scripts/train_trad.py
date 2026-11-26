#!/usr/bin/env python
"""
传统 ISP 版对照训练（与 v2 完全同设置: imgsz 1280 × 150 epochs，
唯一区别是训练图像为传统固定参数处理）
兼容性补丁与 train_nocudnn.py 相同（cuDNN 禁用 / fused AdamW 禁用 / workers=0 / amp=False）
"""
import torch
torch.backends.cudnn.enabled = False
import torch.optim
_AdamW = torch.optim.AdamW
def _patched_AdamW(params, *args, **kwargs):
    kwargs["fused"] = False
    return _AdamW(params, *args, **kwargs)
torch.optim.AdamW = _patched_AdamW

from ultralytics import YOLO
model = YOLO("/home/zeng/binocular_isp/data/yolov8n.pt")
model.train(data="/home/zeng/datasets/aodraw_trad/data.yaml",
            epochs=150, imgsz=1280, batch=4, device=0, workers=0,
            amp=False, project="/home/zeng/train_results", name="aodraw_trad_v1")
