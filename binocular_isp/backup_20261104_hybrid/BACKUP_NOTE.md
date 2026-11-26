# 备份说明（2026-11-04，混合架构尝试前）

## 备份时点的算法状态（自研管线最终版）

- 参数表已拆分：
  - `adaptive_params.PARAMS` = JPG 域参数组（v_adapt 训练/演示口径，冻结勿动）
    - lowlight: exposure 1.0 / contrast 1.0 / sharpen 0
    - weather: 0.7 / 1.3 / 2.0；normal: 0.3 / 1.2 / 1.0
  - `adaptive_params.RAW_PARAMS` = RAW 域参数组（五方对比"自研"列口径）
    - lowlight: **filmic + 0.7 + 对比1.1 + 禁锐化**（雨天专项 2026-11-04，雨天 0.476→0.693）
    - weather: 0.7 / 1.3 / 2.0 linear；normal: 0.3 / 1.2 / 1.0 linear
- 五方最终数字（v2 裁判，32 基准图，33 类 mAP50）：
  - 传统: 晴天 0.304 / 暗光 0.524 / 雾天 0.625 / 雨天 0.712
  - 自研: 晴天 0.185 / 暗光 0.527 / 雾天 0.615 / 雨天 0.693
  - TA-ISP: 0.175 / 0.348 / 0.520 / 0.620
  - 同域学习型(ISPNet): 0.186 / 0.321 / 0.508 / 0.653
  - 交叉裁判 yolov8n: 雨天自研 0.387 反超传统 0.383
- 模型：data/best_v2.pt（裁判）、best_adapt2.pt、best_trad.pt、best_ispnet.pt（ISPNet 第一版，
  训练于官方 npy + L1+0.2SSIM，val PSNR 26.5dB；推理用 rawpy 前端——混合 v0）
- 输出：data/output/adaptive_raw32/（自研列 32 张）、ispnet32/（学习型列 32 张）、
  benchmark/five_way_comparison.csv + five_way_grid_*.png

## 混合架构尝试计划

1. 前端一致性验证：我们 rawpy 前端输出分布 vs 官方 npy 分布
2. 混合 v1：重训 ISPNet（同一 600 对官方 npy+JPG 数据）加曝光一致性损失，修晴天过曝
3. 五方复评 + 双口径，观察利弊（预期：晴天升/雨天或降——亮度约束的权衡）
