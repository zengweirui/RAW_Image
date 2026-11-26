#!/usr/bin/env python
"""
自适应 ISP 版训练（与 v_trad 完全对称: imgsz 1280 × 150 epochs，
唯一区别是训练图像为自适应参数处理）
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
model.train(data="/home/zeng/datasets/aodraw_adapt/data.yaml",
            epochs=150, imgsz=1280, batch=4, device=0, workers=0,
            amp=False, project="/home/zeng/train_results", name="aodraw_adapt_v1")
