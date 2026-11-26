#!/usr/bin/env python
"""
任务监督 ISP 训练（冻结 v2 检测器，检测损失反传微调 ISPNet）

- ISP: ISPNet 观感预训练权重热启动（best_ispnet.pt）
- 检测器: best_v2.pt 冻结（requires_grad=False，train 模式仅用于损失计算）
- 任务损失: v8DetectionLoss（box+cls+dfl，YOLO 官方损失）
- 观感正则: 0.1 x L1(ISP输出, 相机JPG)（letterbox 后同空间）
- 数据: 600 npy + instances_train.json（33 类）+ 同名相机 JPG
- 输出: /home/zeng/ispnet_results_task/best_task_isp.pt + 训练日志

用法（服务器 ultra 环境）:
  python task_isp_train.py
"""

import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/home/zeng/binocular_isp/scripts')
from train_ispnet import ISPNet

SEED = 0
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

NPY_DIR = Path('/data/zeng/aodraw_isp/npy')
JPG_DIR = Path('/data/zeng/aodraw_isp/jpg')
ANN = '/data/zeng/aodraw_isp/annotations/instances_train.json'
CKPT_ISP = '/home/zeng/ispnet_results/best_ispnet.pt'
CKPT_DET = '/home/zeng/binocular_isp/data/best_v2.pt'
OUT_DIR = Path('/home/zeng/ispnet_results_task')
OUT_DIR.mkdir(exist_ok=True)
NEW, STRIDE = 640, 32
BATCH, EPOCHS, LR = 4, 60, 5e-4
PERC_W = 0.1


def letterbox_float(img01, new=NEW, stride=STRIDE):
    """img01: HxWx3 float [0,1] -> 640x640 float [0,1], 左上放置, 右下填充 114/255"""
    h, w = img01.shape[:2]
    r = min(new / h, new / w)
    nw, nh = int(round(w * r / stride)) * stride, int(round(h * r / stride)) * stride
    img = cv2.resize(img01, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new, new, 3), 114.0 / 255.0, np.float32)
    canvas[:nh, :nw] = img
    return canvas, r


def letterbox_tensor(o, new=NEW, stride=STRIDE):
    """o: HxWx3 cuda float [0,1] -> 3xNEWxNEW 可微"""
    h, w = o.shape[:2]
    r = min(new / h, new / w)
    nw, nh = int(round(w * r / stride)) * stride, int(round(h * r / stride)) * stride
    o = F.interpolate(o.permute(2, 0, 1).unsqueeze(0), size=(nh, nw), mode='bilinear',
                      align_corners=False).squeeze(0)   # 3xnhxnw
    canvas = torch.full((new, new, 3), 114.0 / 255.0, device=o.device)
    canvas[:nh, :nw] = o.permute(1, 2, 0)
    return canvas.permute(2, 0, 1)


def main():
    from ultralytics import YOLO
    import types
    det = YOLO(CKPT_DET).model.cuda()
    det.train()
    for p in det.parameters():
        p.requires_grad_(False)
    # 加载模型时 args 是 dict，损失增益需 SimpleNamespace（v8DetectionLoss 用 hyp.box/cls/dfl）
    det.criterion = det.init_criterion()
    det.criterion.hyp = types.SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)

    isp = ISPNet().cuda()
    ck = torch.load(CKPT_ISP, map_location='cuda')
    isp.load_state_dict(ck['model'])
    print(f"ISP 热启动: epoch {ck.get('epoch')}, PSNR {ck.get('psnr'):.2f}")

    ann = json.load(open(ANN))
    img_by_id = {i['id']: i for i in ann['images']}
    gts = defaultdict(list)
    for a in ann['annotations']:
        gts[a['image_id']].append(a)
    stems = [img_by_id[i['id']]['file_name'].rsplit('.', 1)[0] for i in ann['images']]
    random.shuffle(stems)
    val_stems = stems[:60]
    tr_stems = stems[60:]
    print(f'训练 {len(tr_stems)} 验证 {len(val_stems)}')

    opt = torch.optim.Adam(isp.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    start_epoch = 1
    ckpt_file = OUT_DIR / 'last_task_isp.pt'
    if ckpt_file.exists():
        ck2 = torch.load(ckpt_file, map_location='cuda')
        isp.load_state_dict(ck2['model'])
        start_epoch = ck2['epoch'] + 1
        print(f'断点续训: 从 epoch {start_epoch} 继续')
    log = open(OUT_DIR / 'train_log.csv', 'a')
    if start_epoch == 1:
        log.write('epoch,task_loss,perc_l1,val_task_loss\n')
    best_val = 1e9

    def build_targets(chunk):
        targets = []
        for bi, s in enumerate(chunk):
            img_id = [k for k, v in img_by_id.items()
                      if v['file_name'].rsplit('.', 1)[0] == s][0]
            m = img_by_id[img_id]
            r = min(NEW / m['height'], NEW / m['width'])
            for a in gts[img_id]:
                bx, by, bw, bh = a['bbox']
                x1, y1, x2, y2 = bx * r, by * r, (bx + bw) * r, (by + bh) * r
                if x2 - x1 >= 1 and y2 - y1 >= 1:
                    targets.append((bi, a['category_id'], x1, y1, x2, y2))
        if not targets:
            return None
        tgt = torch.tensor(targets, dtype=torch.float32, device='cuda')
        return {'batch_idx': tgt[:, 0].long(), 'cls': tgt[:, 1].long(),
                'bboxes': tgt[:, 2:]}

    def run_batch(chunk):
        arrs = []
        for s in chunk:
            a = np.load(str(NPY_DIR / f'{s}.npy')).astype(np.float32)
            arrs.append(np.transpose(a, (1, 2, 0)) / 255.0)   # HxWx3
        max_h = max(a.shape[0] for a in arrs)
        max_w = max(a.shape[1] for a in arrs)
        # UNet 解码路径要求 8 的倍数（池化/上采样对齐）
        max_h = ((max_h + 7) // 8) * 8
        max_w = ((max_w + 7) // 8) * 8
        padded = []
        for a in arrs:
            h, w = a.shape[:2]
            if h == max_h and w == max_w:
                padded.append(a)
            else:
                # 边缘复制填充（避免零填充污染全局感受野），输出后裁剪回真实尺寸
                p = np.pad(a, ((0, max_h - h), (0, max_w - w), (0, 0)), mode='edge')
                padded.append(p)
        max_h2 = ((max_h // 2 + 7) // 8) * 8
        max_w2 = ((max_w // 2 + 7) // 8) * 8
        xb = torch.stack([torch.from_numpy(
            cv2.resize(a, (max_w2, max_h2), interpolation=cv2.INTER_AREA)
        ).permute(2, 0, 1) for a in padded]).cuda()
        outs = isp(xb)
        imgs_lb = []
        for b, a in enumerate(arrs):
            h, w = a.shape[:2]
            cropped = outs[b][:, :h // 2, :w // 2]   # 半分辨率裁剪回真实尺寸
            imgs_lb.append(letterbox_tensor(cropped.permute(1, 2, 0)))
        imgs_t = torch.stack(imgs_lb)
        batch = build_targets(chunk)
        return imgs_t, batch

    for epoch in range(start_epoch, EPOCHS + 1):
        isp.train()
        tl, pl, nb = 0.0, 0.0, 0
        t0 = time.time()
        random.shuffle(tr_stems)
        for i in range(0, len(tr_stems), BATCH):
            chunk = tr_stems[i:i + BATCH]
            imgs_t, batch = run_batch(chunk)
            if batch is None:
                continue
            preds = det(imgs_t)
            if isinstance(preds, (tuple, list)):
                preds = preds[1]
            if not isinstance(preds, dict) or 'boxes' not in preds:
                print('! 跳过批次: preds 结构异常',
                      list(preds.keys()) if isinstance(preds, dict) else type(preds).__name__,
                      flush=True)
                continue
            out_det = det.loss(batch, dict(preds))   # 注意: model.loss(batch, preds) batch 在前
            task_loss = out_det[0].mean()
            jpg_lb = []
            for s in chunk:
                j = cv2.imread(str(JPG_DIR / f'{s}.JPG')).astype(np.float32) / 255.0
                j = cv2.cvtColor(j, cv2.COLOR_BGR2RGB)
                jlb, _ = letterbox_float(j)
                jpg_lb.append(torch.from_numpy(jlb.transpose(2, 0, 1)).cuda())
            perc = F.l1_loss(imgs_t, torch.stack(jpg_lb))
            loss = task_loss + PERC_W * perc
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(isp.parameters(), 5.0)
            opt.step()
            tl += task_loss.item() * len(chunk)
            pl += perc.item() * len(chunk)
            nb += len(chunk)
        sched.step()
        tl /= max(nb, 1)
        pl /= max(nb, 1)
        isp.eval()
        vt = 0.0
        nv = 0
        with torch.no_grad():
            for i in range(0, len(val_stems), 4):
                chunk = val_stems[i:i + 4]
                imgs_t, batch = run_batch(chunk)
                if batch is None:
                    continue
                preds = det(imgs_t)
                if isinstance(preds, (tuple, list)):
                    preds = preds[1]
                if not isinstance(preds, dict) or 'boxes' not in preds:
                    continue
                out_det = det.loss(batch, dict(preds))
                vl = out_det[0].mean()
                vt += vl.item() * len(chunk)
                nv += len(chunk)
        vt /= max(nv, 1)
        print(f'epoch {epoch:3d}  task_loss={tl:.4f} perc_l1={pl:.4f} val={vt:.4f} '
              f'({time.time()-t0:.0f}s)', flush=True)
        log.write(f'{epoch},{tl:.6f},{pl:.6f},{vt:.6f}\n')
        log.flush()
        torch.save({'model': isp.state_dict(), 'epoch': epoch, 'val': vt}, ckpt_file)
        if vt < best_val:
            best_val = vt
            torch.save({'model': isp.state_dict(), 'epoch': epoch, 'val': vt},
                       OUT_DIR / 'best_task_isp.pt')
    log.close()
    print(f'完成 best_val={best_val:.4f} -> {OUT_DIR}/best_task_isp.pt')


if __name__ == '__main__':
    main()
