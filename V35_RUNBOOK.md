# V3.5 正式全量运行手册（本次实例实际执行配置）

> 对应 `idea3.5.md` 的落地实现与本次 24h 单实例的实际执行计划。代码入口：
> `scripts/run_v3_graduation_pipeline.py --mode formal`。
>
> **✅ 已执行完毕（2026-11-21 06:13 UTC），本文件作为归档保留。** 最终结果见 [`README.md`](./README.md) §1，交接见 [`jiaojie.md`](./jiaojie.md)。

## 1. 本次实例实际配置

| 项目 | 值 | 说明 |
| :--- | :--- | :--- |
| GPU | RTX PRO 6000 Blackwell 96GB | 单卡 |
| Stage 1 | 跳过（复用云盘 `v3_supplement.tar` / `manifests/v3_supplement_streams.jsonl`，4180 流） | 完整 |
| Stage 2 | 跳过（`ub_540p_best.pt` Ep45 / `ub_720p_best.pt` Ep45 已完成） | 完整 |
| Stage 3 | 540p ×2 与 720p ×1.5，5 学生（L/S/P × prior/noprior） | `--compile`，T=7 教师中心 5 帧蒸馏，50% 概率 Phase B/C TTA |
| **Stage 3 轮数** | **120 epochs / 分辨率**（A 1–36，B 37–98，C 99–120；QAT 109–120，12 轮） | 严格对齐 `idea3.5.md` #362 黄金比例；`L=192/S=192/P=96` + `precomputed_base/wb` + 编译损失与 `proj_loss`；540p Ph-A ~4.8s/step、Ph-B/C(50% TTA) ~5.8s/step，720p ~4.1–4.9s/step；双分辨率 + Stage 4–7 全流程 ~30–34h，每 25 步/120s 原子写盘并同步 GDrive，支持跨实例通过 `resume_on_new_instance.sh` 无缝断点续训 |
| Stage 4 | 全彩 ChromaHead：25 轮，120 训练流 / 32 验证流，baked-FP16 特征，亮度边缘引导防渗色 | 读取真 4:2:0 全彩流（排除灰度 compact/supplement），UI 流 2× 过采样 + `0.08` 抗渗色约束 |
| Stage 5 | 10 模型 fold + bake + FP16/INT8 pack | 预检通过（FP32 FMA mean<1e-6 / max<5e-5），720p Client-P blob 395.68KB < 420KB |
| Stage 6 | GLES 3.2 验证 + 双群体共享配方（12 线程并行 `aq-mode=2` 网格）+ 热片 Sidecar（336B/2s） | 6 个 V3 打包模型 GLES 3.2 验证全通过（72.28–76.27 dB，含 `720p Client-P = 72.94 dB`） |
| Stage 7 | 120 帧全长 Val 评测（含 56 条 Val `CRF18 / 1080p CRF42` 端点流）+ PCHIP 阶梯 + ABR 仿真；**Test 盲测默认锁定** | 完整 |

## 2. 已实现的 idea3.5 要点

- #351 FastVIFNegLoss：可分离高斯 + GT 金字塔共享 + `groups=3` 三统计量打包（`torch.compile` 实测从 3453ms 降至 321ms/step）。
- #352 SharedLossContext & `#352.2`：每步一次计算 GT/教师/光流/DWT/FFT/Bicubic/Lap/小波上下文，5 学生共享，直接复用 `precomputed_base`。
- #353 教师 B*T 向量化 + 启动期 pkt-ratio GPU 常驻 + T=7 前后 halo 裁剪中心 5 帧蒸馏 + `t_clip_mb=96` + `return_feat=(phase=='A')`。
- #354 分级大微批（`L=192 / S=192 / P=96`，峰值显存 ~62GB/96GB）免拆块 + `#354.2` `precomputed_wb` 等效核复用及 `wb_proxies` 代理反传 + 单次 `.tolist()` 同步 + 编译真实值损失与 `proj_loss`（`FFT` 保持 eager 避免复数算子回退）。
- #355 `HotU8Pool` Host RAM 解码 Y 池（保留 >=55GB 空闲内存）+ CPU 裁剪小块 RAFT 异步预取 + 充裕时 RAFT 常驻内存（实测 `data_wait≈0.12s/epoch`）。
- #356 基底单位 Frobenius 谱归一化 + 破对称 alpha 初始化（`std=0.12` + `linspace(-0.08,0.08,K)`）+ `0.20*tanh` 有界门控 + 批内基底多样性正则（下限 0.004）。
- #357 Client-P(720p) `stem 16 / mid 64 / body 3` + 0 参数高清浅层跳跃（`verify_compute_shader.py` 已补全 `op=1` + `op=3` GLES 3.2 验证，shader 零改动）。
- #358 先验门控 Seam-3DLUT（`g=2*sigmoid`，双表合并为单次 `grid_sample`，部署期烘焙进 `seam_mask`）。
- #359 7D 全维 `trust_clamp` 小头 `delta∈[0.004,0.08]` + 独立 5× LR 快速组；双分辨率校准 `rd_complexity`。
- #360 两级 Haar 小波 + Teacher Advantage Gate。
- #361 空间纹理焦距加权 + Live/VOD 双模时域权重。
- #362 120 轮黄金三阶段（A 1–36，B 37–98，C 99–120，QAT 109–120；防模糊 Phase C：L2+VIF+hinge+0.10 小波+0.03 FFT）+ 2 轮坐标上升 Model Soup（32/64 真 VMAF）。
- #363 教师 2× 水平翻转 TTA（`--teacher-tta --teacher-tta-prob 0.50`），正式模式 Phase B/C 默认开启，可用 `--no-teacher-tta` 关闭。
- #364 ChromaHead baked-FP16 特征 + `0.08` 亮度边缘防渗色 + 真 4:2:0 彩流分层采样 + UI 流 2× 过采样。
- #365 12 线程并行 `aq-mode=2` 严格网格搜索（`gpu_lock` + 确定性 CRF 排序）+ 4 clip `legacy<=0` 门控。
- #366 热片 RDO = Charbonnier + 0.12 FastVIF + 0.08 LapHalo；δ_seg/seam 计入 336B/2s。
- #367 废除静态 VMAF 底座，实测 RD 曲线 PCHIP 插值 + 4 策略 ABR + 波动 Trace + 诚实省流门控。
- #368 56 条 Val `CRF18 / 1080p CRF42` 端点流（`build_v35_val_anchors.py`）+ Stage 7d Test 盲测默认锁定。

## 3. 运行与监控

```bash
cd /root/workspace/video-chaofen
tail -f logs/v3/v3_formal_pipeline.log          # 总控
tail -f logs/v3/client_S_540p_prior_metrics.csv # 学生曲线
nvidia-smi
bash colab_sync.sh --status
```

## 4. 断点续训 / 跨实例

- 学生每 25 步或 120s 原子写 `checkpoints/v3/client_*_latest.pt` 并同步云盘；
  教师每 50 步/120s 同步。`logs/v3_pipeline.enabled` 存在时，`src/keepalive.py`
  发现流水线退出会自动重新拉起 `run_v3_graduation_pipeline.py --mode formal`，各阶段从断点续跑。
- 新实例：`bash /content/gdrive/MyDrive/colab/video-chaofen/resume_on_new_instance.sh`
  （本手册与代码随 30s 同步守护进程实时上云）。

## 5. 验收门禁

- 学生权重：`client_*_best.pt` 仅在 QAT baked-FP16 utility 更优时刷新；Phase A/B 与 Phase C 分阶段记录。
- Stage 5：fold < 1e-5、baked < 1e-5、FP16 PSNR ≥ 45dB、blob < 420KB（10 模型）。
- Stage 7：Val 全线报告 + PCHIP 阶梯 + ABR 省流；Test 仅在 `--run-final-blind-test` 下解锁。
