#!/usr/bin/env python
"""
候选2 v2: 同域训练轻量学习型 ISP（混合架构 v1 训练脚本）
在 v1 基础上加曝光一致性损失:
  L = L1 + 0.2*(1-SSIM) + 0.5*|mean(pred)-mean(target)| + 1.0*mean(relu(pred-0.98))
目的: 修 v1 的 L1 偏亮问题（晴天 26.7% 像素过曝、PSNR 垫底）

- 监督信号: AODRaw 自带 downsampled RAW↔相机 JPG 对（同域观感真值）
- 输入: npy 线性 RGB（3, H, W）float32，0~255 尺度（官方 LoadImageFromRAW 口径）→ /255
- 输出: sRGB [0,1]（监督信号 = 相机 JPG，RGB 顺序）
- 损失: L1 + 0.2×(1-SSIM)
- 训练: 随机 256x256 裁剪（输入输出同尺度同位置）

用法（服务器 ultra 环境）:
  python train_ispnet.py --raw-dir /data/zeng/aodraw_isp/npy \
      --jpg-dir /data/zeng/aodraw_isp/jpg \
      --out /home/zeng/ispnet_results --epochs 100 --batch 8
"""

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.backends.cudnn.benchmark = True


# ---------------- 模型 ----------------
class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class ISPNet(nn.Module):
    """轻量 UNet: 3ch 线性 RGB -> 3ch sRGB"""

    def __init__(self, base=32):
        super().__init__()
        self.enc1 = ConvBlock(3, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        self.bott = ConvBlock(base * 4, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = ConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = ConvBlock(base * 2, base)
        self.head = nn.Sequential(
            nn.Conv2d(base, 3, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bott(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.head(d1)


# ---------------- 数据 ----------------
def read_raw(path):
    """npy 线性 RGB (3,H,W) float32 [0,255] -> (H,W,3) float32 [0,1]"""
    a = np.load(path)
    a = np.transpose(a, (1, 2, 0))
    return np.clip(a / 255.0, 0.0, 1.0)


class RawJpgPair(torch.utils.data.Dataset):
    def __init__(self, raw_dir, jpg_dir, patch=256, train=True, seed=0):
        self.patch = patch
        raw_paths = sorted(Path(raw_dir).glob('*.npy'))
        jpg_paths = {p.stem: p for p in Path(jpg_dir).glob('*.JPG')}
        self.pairs = [(p, jpg_paths[p.stem]) for p in raw_paths if p.stem in jpg_paths]
        random.Random(seed).shuffle(self.pairs)
        cut = int(len(self.pairs) * 0.9)
        self.pairs = self.pairs[:cut] if train else self.pairs[cut:]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        raw_path, jpg_path = self.pairs[i]
        raw = read_raw(raw_path)
        jpg = cv2.imread(str(jpg_path)).astype(np.float32) / 255.0
        jpg = cv2.cvtColor(jpg, cv2.COLOR_BGR2RGB)
        h, w = raw.shape[:2]
        jpg = cv2.resize(jpg, (w, h), interpolation=cv2.INTER_AREA)
        p = self.patch
        y = random.randrange(0, max(h - p, 1) + 1)
        x = random.randrange(0, max(w - p, 1) + 1)
        x_in = torch.from_numpy(raw[y:y + p, x:x + p].transpose(2, 0, 1))
        x_tg = torch.from_numpy(jpg[y:y + p, x:x + p].transpose(2, 0, 1))
        return x_in, x_tg


def ssim_loss(a, b):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mu_a = F.avg_pool2d(a, 4)
    mu_b = F.avg_pool2d(b, 4)
    va = F.avg_pool2d(a * a, 4) - mu_a ** 2
    vb = F.avg_pool2d(b * b, 4) - mu_b ** 2
    cov = F.avg_pool2d(a * b, 4) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + C1) * (2 * cov + C2)) / \
        ((mu_a ** 2 + mu_b ** 2 + C1) * (va + vb + C2))
    return 1.0 - s.mean()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw-dir', required=True)
    parser.add_argument('--jpg-dir', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--patch', type=int, default=256)
    args = parser.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'device: {device}')

    train_ds = RawJpgPair(args.raw_dir, args.jpg_dir, patch=args.patch, train=True)
    val_ds = RawJpgPair(args.raw_dir, args.jpg_dir, patch=args.patch, train=False, seed=0)
    print(f'训练对: {len(train_ds)}, 验证对: {len(val_ds)}')
    assert len(train_ds) > 0, '没有找到 RAW↔JPG 对，检查目录'

    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=args.batch,
                                           shuffle=True, num_workers=4, pin_memory=True,
                                           persistent_workers=True)
    val_dl = torch.utils.data.DataLoader(val_ds, batch_size=args.batch,
                                         shuffle=False, num_workers=2, pin_memory=True)

    model = ISPNet().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'模型参数: {n_params/1e6:.2f}M')

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / 'train_log.csv', 'w', encoding='utf-8')
    log.write('epoch,train_l1,train_ssim,val_l1,val_ssim,val_psnr\n')

    best_psnr = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot = [0.0, 0.0]
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            l1 = F.l1_loss(pred, y)
            l_exp = (pred.mean() - y.mean()).abs()
            l_clip = F.relu(pred - 0.98).mean()
            loss = l1 + 0.2 * ssim_loss(pred, y) + 0.5 * l_exp + 1.0 * l_clip
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot[0] += l1.item() * x.size(0)
            tot[1] += (1.0 - ssim_loss(pred, y).item()) * x.size(0)
        sched.step()
        n = len(train_ds)
        tr_l1, tr_ssim = tot[0] / n, tot[1] / n

        model.eval()
        vt = [0.0, 0.0, 0.0]
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                vt[0] += F.l1_loss(pred, y).item() * x.size(0)
                vt[1] += (1.0 - ssim_loss(pred, y).item()) * x.size(0)
                vt[2] += (-10 * torch.log10(((pred - y) ** 2).mean() + 1e-8)).item() * x.size(0)
        m = len(val_ds)
        va_l1, va_ssim, va_psnr = vt[0] / m, vt[1] / m, vt[2] / m
        print(f'epoch {epoch:3d}  train L1={tr_l1:.4f} SSIM={tr_ssim:.4f} | '
              f'val L1={va_l1:.4f} SSIM={va_ssim:.4f} PSNR={va_psnr:.2f}dB')
        log.write(f'{epoch},{tr_l1:.6f},{tr_ssim:.6f},{va_l1:.6f},{va_ssim:.6f},{va_psnr:.4f}\n')
        log.flush()

        if va_psnr > best_psnr:
            best_psnr = va_psnr
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'psnr': va_psnr},
                       out / 'best_ispnet.pt')
        if epoch % 10 == 0:
            torch.save({'model': model.state_dict(), 'epoch': epoch},
                       out / 'last_ispnet.pt')

    log.close()
    print(f'完成, best PSNR={best_psnr:.2f}dB → {out}/best_ispnet.pt')


if __name__ == '__main__':
    main()
