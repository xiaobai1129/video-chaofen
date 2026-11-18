# V3.5 正式全量运行手册（本次实例实际执行配置）

> 对应 `idea3.5.md` 的落地实现与本次 24h 单实例的实际执行计划。代码入口：
> `scripts/run_v3_graduation_pipeline.py --mode formal`。

## 1. 本次实例实际配置

| 项目 | 值 | 说明 |
| :--- | :--- | :--- |
| GPU | RTX PRO 6000 Blackwell 96GB | 单卡 |
| Stage 1 | 跳过（复用云盘 `v3_supplement.tar` / `manifests/v3_supplement_streams.jsonl`，4180 流） | 完整 |
| Stage 2 | 跳过（`ub_540p_best.pt` Ep45 / `ub_720p_best.pt` Ep45 已完成） | 完整 |
| Stage 3 | 540p ×2 与 720p ×1.5，5 学生（L/S/P × prior/noprior） | `--compile`，T=7 教师中心 5 帧蒸馏 |
| **Stage 3 轮数** | **60 epochs / 分辨率**（A 1–18，B 19–48，C 49–60；QAT 55–60，6 轮） | 实测 ~5.7s/step、93 step/epoch；60 轮是 24h 单实例内跑完双分辨率 + Stage 4–7 的时间可行值（idea3.5 的 120 轮需 ~1.5s/step 的理论上限，本机实测无法达到）。阶段性质量仍优于 V2 150 轮（V3 原 108 轮方案 Ep12 已 29.39dB）。 |
| Stage 4 | 全彩 ChromaHead：25 轮，120 训练流 / 32 验证流，baked-FP16 特征，亮度边缘引导防渗色 | 完整 |
| Stage 5 | 10 模型 fold + bake + FP16/INT8 pack | 预检通过，blob 36–407KB < 420KB |
| Stage 6 | GLES 3.2 验证 + 双群体共享配方（aq-mode=2 网格，4 Val clip legacy<=0 门控）+ 热片 Sidecar（336B/2s，VIF+Halo+δ） | 完整 |
| Stage 7 | 120 帧全长 Val 评测 + 实测 PCHIP 三桶阶梯 + 4 策略 ABR 仿真；**Test 盲测默认锁定**，仅 `--run-final-blind-test` 且冻结 SHA256 后执行 | 完整 |

## 2. 已实现的 idea3.5 要点

- #351 FastVIFNegLoss：可分离高斯 + GT 金字塔共享 + `groups=3` 三统计量打包。
- #352 SharedLossContext：每步一次计算 GT/教师/光流/DWT/FFT/Bicubic/Lap/小波上下文，5 学生共享。
- #353 教师 B*T 向量化 + 启动期 pkt-ratio GPU 常驻 + T=7 前后 halo 裁剪中心 5 帧蒸馏。
- #354 分级大微批（L=192 / S=96 / P=48）免拆块 + 等效核复用辅助。
- #355 未启用（实测 data_wait≈0.1s/epoch，CPU 解码非瓶颈；MP4 已全量驻留 Host RAM）。
- #356 基底单位 Frobenius 谱归一化 + `0.20*tanh` 有界门控 + 批内基底多样性正则。
- #357 Client-P(720p) `stem 16 / mid 64 / body 3` + 0 参数高清浅层跳跃。
- #358 先验门控 Seam-3DLUT（`g=2*sigmoid`，部署期烘焙进 seam_mask，shader 零改动）。
- #359 7D 全维 `trust_clamp` 小头 `delta∈[0.004,0.08]` + 独立 5× LR 快速组；双分辨率校准 `rd_complexity`。
- #360 两级 Haar 小波 + Teacher Advantage Gate。
- #361 空间纹理焦距加权 + Live/VOD 双模时域权重。
- #362 60 轮三阶段（防模糊 Phase C：L2+VIF+hinge+0.10 小波+0.03 FFT）+ 2 轮坐标上升 Model Soup（32/64 真 VMAF）。
- #363 教师 2× 水平翻转 TTA 已实现（`--teacher-tta`），本次为节省 ~1.4× 教师时间默认关闭，Phase B/C 可随时开启。
- #364 ChromaHead baked-FP16 特征 + 亮度边缘防渗色 + 120 流 / 25 轮。
- #365 aq-mode=2 严格网格 + 4 clip legacy<=0 门控。
- #366 热片 RDO = Charbonnier + 0.12 FastVIF + 0.08 LapHalo；δ_seg/seam 计入 336B/2s。
- #367 废除静态 VMAF 底座，实测 RD 曲线 PCHIP 插值 + 4 策略 ABR + 波动 Trace + 诚实省流门控。
- #368 CRF18/1080p CRF42 端点 + Stage 7d Test 盲测默认锁定。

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
