#!/bin/bash
# AODRaw-mmdetection 环境安装（服务器执行）
# 版本组合: torch 2.2.0+cu121 + mmcv 2.2.0（官方测试过的兼容搭配）
# 驱动 550.78 支持 CUDA 12.4，cu121 运行时完全兼容
C=/home/zeng/miniconda3/bin/conda
if [ ! -d /home/zeng/miniconda3/envs/mmdet ]; then
  $C create -n mmdet python=3.10 -y
fi
$C run -n mmdet pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
$C run -n mmdet pip install mmcv==2.2.0 mmengine mmpretrain -i https://pypi.tuna.tsinghua.edu.cn/simple
cd /home/zeng/AODRaw-mmdetection
$C run -n mmdet pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple
echo "mmdet 环境安装完成"
