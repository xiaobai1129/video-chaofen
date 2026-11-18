# video-chaofen（CodecSR-Client）V3.5 终局攻坚总纲：极致提速到底 + 一轮封神冲刺 SOTA（`idea3.5.md`）

> **文档坐标与唯一目标**：
> - 前序演进：[`idea.md`](./idea.md)（`#001–#002`）、[`idea2.md`](./idea2.md)（`#003–#021`）、[`idea3.md`](./idea3.md)（`#301–#320`，已完成 Stage 1 `v3_supplement.tar` 与 Stage 2 双倍率多帧上限教师 `ub_540p_best.pt` / `ub_720p_best.pt` 训练）；随后第一轮方案 A 工程改造（`aa44e12`）已落地 `Client-S Seam3DLUT`、2 层非线性 KD、分组融合 `HyperBasisConv3x3`、`1px halo` 裁剪光流与 WS 保活。
> - **本文档定位（`Idea #351 – #368`）**：基于 **V3 Stage 2 教师全量 `Val` 逐流尸检 + Stage 3 前 12 轮实训曲线 + RTX PRO 6000 GPU 算子级毫秒剖析 + 试点 `sender_opt / abr_sim` 实测暴露的堵点**，一次性把**训练速度**与 **SOTA 画质/省流闭环**改透，随后在全新 Colab 实例上复用 Stage 1/2 成果直接开训最后一轮全量毕业模型。

---

## 零、 三条不可逾越的研发铁律（继承并强化自 `idea3.md`）

1. **端侧部署硬红线**：推理期保持 **纯单帧无状态 GLSL ES 3.1 / Vulkan Compute Shader（[`client_sr_v3.comp`](./client_sdk/shaders/client_sr_v3.comp)）**，全系模型展开与预折叠后 FP16 `.bin < 420 KB`，**`0.00` 额外端侧卷积 GMACs**；严禁引入光流、跨帧状态、Attention 矩阵乘或硬解器不可见的块级语法。
2. **CDN 与存量兼容红线**：坚持 **共享 CDN 码率阶梯（0% 边缘缓存分裂）** 与 **双群体不退化门限**——任何发送端参数或编码配方调整，必须满足未开启超分的存量终端（`Lanczos3`）全验证序列 **`max_clip_legacy_bdrate(VMAF-NEG) <= 0.0%`**。
3. **学术诚信与零数据泄漏红线**：
   - 本文档所有诊断与调优 **100% 基于 `split="val"` 与 `train` 性能剖析**；`split="test"` 严格冻结，仅在 `Val` 全部达标并冻结模型 SHA256 后于终考环节执行**唯一一次**盲测出分；
   - 继续严防“跨轮次隐式泄漏”：`MCL-JCV` 等已入训练集的片源绝不挪入 `Test`。

---

## 一、 第三轮（V3）实测对账、Val Badcase 深度尸检与算子级毫秒剖析（Smoking Guns）

### 1.1 Stage 2 多帧教师全量 `Val`（64 流 × 7 帧）逐流尸检 vs V2/V3 实训暴露的四大硬骨头

我们在本机 CUDA 上对已训满 45 轮、完整复用自 V3 Stage 2 的两位多帧上限教师——[`ub_540p_best.pt`](./checkpoints/v3/ub_540p_best.pt)（`Ep 31`, `Val PSNR = 29.8701 dB`, `$E_{\text{temp}} = 0.011374`）与 [`ub_720p_best.pt`](./checkpoints/v3/ub_720p_best.pt)（`Ep 30`, `Val PSNR = 30.9853 dB`, `$E_{\text{temp}} = 0.010965`）——执行了 **64 条 `Val` 流逐内容/逐 CRF/逐编码器审计**，并结合 [`reports/round2_v2_badcase_and_bdrate.json`](./reports/round2_v2_badcase_and_bdrate.json)、Stage 3 实训前 12 轮曲线与 [`reports/pilot_v3/`](./reports/pilot_v3/) 实测，精确锁定已攻克项与残留四大 Badcase：

- **已验证突破（证明 Stage 1+2 方向完全正确）**：
  1. **屏幕 UI/文字内容彻底翻身**：`UB-540p` 在 `synth_screen_val` 上飙至 **`35.0606 dB`（较 `Lanczos 30.8282` 暴涨 `+4.2325 dB`！）**，`UB-720p` 飙至 **`35.8690 dB`（较 `Lanczos 32.2946` 暴涨 `+3.5744 dB`！）**，Stage 1 增补的矢量文字/弹幕/HUD 流完全打通了教师端上限；
  2. **高码率 `CRF 22` 教师均值强势转正**：`540p CRF 22` 均值 `+2.0961 dB`、`720p CRF 22` 均值 `+1.6699 dB`；Stage 3 实训 `Ep 12` 时 `V3 Client-P` 已冲至 **`29.388 dB`（`E_temp = 0.01225`）**，仅 12 轮便超越 V2 150 轮终局（`29.278 dB`）。

- **残留的四大 SOTA 拦路虎（必须靠 `V3.5` 从根上解决）**：

| Badcase 编号 | 实测最差流与量化证据（严格来自 `Val` & `pilot_v3`） | 代码与物理机理精确病根 | 对应攻坚方案 |
| :--- | :--- | :--- | :---: |
| **Badcase A**<br>**高运动纹理弱网/直播流** | `UB-540p` 在 `xiph_park_joy` 均值仅 `+0.4304 dB`，最差 5 条流全部被它霸榜：`x264 live CRF36 (+0.2184 dB)`、`live CRF32 (+0.2261)`、`vod CRF38 (+0.2545)`、`vod CRF34 (+0.2554)`、`live CRF26 (+0.2690)`；V2 `S:prior` 在 `vod CRF38` 仅 `+0.53 VMAF-NEG`、`live CRF36` `dPSNR = -0.0499 dB`。 | ① `WaveletHFDistillLoss` 只做了 **1 层 2×2 Haar 分解**，只监督最高频 2px 棋盘格，漏掉了决定树叶/水花 `VMAF-NEG` 分数的 `4×4 ~ 8×8` 中高频尺度；<br>② 损失全图均匀求平均，占画面 70% 的平坦区稀释了复杂纹理梯度；<br>③ `MultiHopTemporalLoss` 对 `live (bframes=0)` 与 `vod (bframes=3)` 使用一刀切权重。 | **#358**<br>**#360**<br>**#361** |
| **Badcase B**<br>**高码率自然纹理与 `720p` 细枝** | `UB-720p` 全库最差单流是 **`xiph_tractor libx265 vod CRF 22`（仅 `+0.1993 dB`）**；V2 终局全系学生在此流出现 `-0.0521 ~ -0.3131 dB` 负收益，同时 `Client-P` 在 `720p` 与 `Seam3DLUT` 在高码率端存在结构性反噬风险。 | ① [`models.py#L738, L1006`](./research_core/client_archs/models.py#L738) 中 `Client-P (720p)` 因 `hg_has_up=False` 丢弃了 `stem2` 提取的 `720p` 全分辨率浅层特征跳跃；<br>② [`models.py#L381, L499`](./research_core/client_archs/models.py#L381) 中 `HyperBasis` 权重 `std=2e-3` × `0.1 * mlp(std=1e-2)` 形成 **$2\times 10^{-6}$ 双线性零点梯度死锁**，`K=4` 基底无法分化出“高码率微纹理核”；<br>③ `Seam3DLUT`（`#L513`）与 `QPAdaptiveTrustClamp`（`#L580`）未与全维度先验耦合，且 Phase C 关掉了 `l_whf` 导致部分中高频被 Pure L2 磨平。 | **#356**<br>**#357**<br>**#358**<br>**#359**<br>**#362** |
| **Badcase C**<br>**教师边界帧退化与单帧潜能未榨干** | `train_multi_client_gpu.py` 训练采样窗口固定 `T=5` 帧喂给双向循环教师：第 0 帧后向、第 4 帧前向各有 1 侧隐状态全零初始化，相当于 **`40%`（2/5）的蒸馏帧缺少完整双向参考**；且未使用 TTA 自集成软标签。 | ① Teacher 与 Student 共用 `clip_len=5`，首尾帧天生失去单侧时域信息；<br>② 教师特征仅以单次默认朝向单层输出参与蒸馏，尚未释放水平翻转自集成（`x2 Self-Ensemble`）与双向融合特征的多层潜力（无需重训 Stage 2 权重）。 | **#353**<br>**#363** |
| **Badcase D**<br>**系统层三堵点：配方破门 / 省流 `0.0%` / `HEVC` 窄区间** | ① [`reports/pilot_v3/sender_opt_pareto.json`](./reports/pilot_v3/sender_opt_pareto.json) 中候选配方 `aq-mode=3` 在 `synth_screen_val` 上 `legacy_bdrate = +5.727%` 被门控否决；<br>② [`reports/pilot_v3/abr_sim_summary.json`](./reports/pilot_v3/abr_sim_summary.json) 显示 **`cdn_bytes_saving_pct = 0.0%`**；<br>③ `synth_screen_val libx265` 540p 与 1080p 质量交叠区间仅 `0.87` 分（引发 `+74.75%` 假性惩罚）。 | ① `aq-mode=3` 对深色 UI 背景过分加码，拉高了存量终端码率却未提升等效画质；<br>② [`eval_models_bdrate_and_badcases.py#L549-L580`](./scripts/eval_protocol/eval_models_bdrate_and_badcases.py#L549) 用静态硬编码底座叠加全局全 CRF 平均增量来拍脑袋算阶梯，混入 `CRF 38` 后卡死在 `vmaf_cap=88` 以下，未对每档位实测 RD 曲线做 PCHIP 插值；<br>③ 验证网格缺 `CRF 18` 与 `1080p CRF 42` 端点。 | **#365**<br>**#366**<br>**#367**<br>**#368** |

---

### 1.2 Stage 3 真实 GPU 算子级毫秒剖析（为什么方案 A 后单轮仍需 ~5 分钟？）

我们在本机 **RTX PRO 6000 (96GB)** 上用正式全量配置（`batch_size=192`, `chunk=48 × 4`, `T=5`, `lr_patch=192`, `bfloat16 + fp32 loss`）对 Stage 3 每个核心算子做了精确计时剖析，结果彻底推翻了“学生模型前反向是瓶颈”的错觉：

| 算子 / 阶段 | 单次 48-clip 耗时 *(Teachers=16-clip)* | 每步调用次数 | **每 Step 总耗时** | 占总计算比例 & 代码病根 |
| :--- | :---: | :---: | :---: | :--- |
| **1. `DifferentiableVIFNegLoss`** | **`172.7 ms`** | `×20` *(5 学生 × 4 块)* | **`3,453.2 ms`** | **第一大性能吞噬兽（~40%）！**① [`losses.py#L421-L428`](./research_core/losses_distill/losses.py#L421) 用非分离 `9×9` 2D 卷积（81 MACs/px）配合独立 `F.pad(..., mode="reflect")` 频繁分配 FP32 大张量；② 仅依赖 `GT` 的 `mu_x / sx2 / den` 在 5 个学生间 **重复重算了 5 遍**！ |
| **2. Shared `UpperBoundMultiFrameNet`** | **`177.2 ms`** *(bs=16)* | `×12` *(192/16)* | **`2,126.2 ms`** | **第二大吞噬兽！**① [`upper_bound/models.py#L283`](./research_core/upper_bound/models.py#L283) 在 `for i in range(t):` 循环内逐帧串行调用 `feat_extract`、`prior_cond`、`bicubic`、`self.up`；② `t_clip_mb=16`（[#L1473](./research_core/train_multi_client_gpu.py#L1473)）太碎，当前峰值显存仅 `34.5 / 96 GB`；③ [`get_frame_rel_bits_batch`](./research_core/train_multi_client_gpu.py#L337) 在主线程训练循环内按需 `av.open()` 磁盘读 MP4 + `torch.tensor(..., device=cuda)` 触发隐藏流同步！ |
| **3. 其余损失 5 倍重复计算**<br>*(MultiHopTemp + LapEdge + PhaseFFT + WaveletHF + BicubicHinge)* | `51.9 ms` *(合并)* | `×20` | **`1,039.7 ms+`** | ① `MultiHopTemporalLoss`（`466.6 ms`）对所有 5 个学生重复算完全相同的 `f2/m2/f4/m4` 光流复合、`wg_true/wg_ref` 与光度门控 `c_gate/c2/c4`（每步多跑 **60 次全帧 `grid_sample`**！）；<br>② `LaplacianEdge`（`289.7 ms`）、`PhaseFFT`（`174.6 ms`）、`WaveletHF`（`108.8 ms`）与 `BicubicHinge` 对同一 `GT/Teacher` 全部算了 5 遍，连 `bic_flat` 也在 `ClientSRNet.forward` 和 Hinge 之间重复插值 **10 遍**！ |
| **4. 5 个学生网络真实前反向总和**<br>*(L:noprior + L:prior + S:noprior + S:prior + P:prior)* | `S: 140.1 ms`<br>`P: 398.9 ms` | `×4` | **约 `2,700 – 3,100 ms`** *(不含重算损失)* | `Client-L/S` 完全不必拆成 4 块；`SeqECBRepConv2d` 与 `HyperBasisConv3x3` 在每个 `grad_accum` 子块内对完全不变的权重重复执行 `_compute_equivalent_weight_bias()`（含 `einsum`）达 **3–4 次**！ |

> **关键发现**：在 Stage 3 每一步中，**竟然有超过 `5.1 秒` 花在了可消除的非分离卷积、可共享重算的 `GT/Teacher/Flow` 损失前处理以及教师碎片化前向上**！只要逐项消灭这些冗余，在不减少哪怕一个训练样本（反而是扩充成真 `120` 轮 + 全量增强）的前提下，单步时间可从当前估算稳态 `~4.8s`（含 Phase B/C 编译波峰与多损失）直砍至 **`~1.4–1.7s/step`**（单 Epoch `93 steps` 降至 **`~140–160s`**）！

---

## 二、 第一战役：极致提速到底篇（`Idea #351 – #355`，GPU 吞吐再榨干 `3×`）

### Idea #351：可分离高斯 + `GT` 金字塔共享上下文 + 单次 `groups=3` 融合 `FastVIFNegLoss`（立砍 `~3.2s/step`，提速 `~18×`）

- **改动文件**：[`research_core/losses_distill/losses.py#L400-L469`](./research_core/losses_distill/losses.py#L400)、[`research_core/train_multi_client_gpu.py#L1558, L1575`](./research_core/train_multi_client_gpu.py#L1558)
- **端侧算力 / 包体增量**：`0.00 GMACs` / `0 KB`；**数值与原 `DifferentiableVIFNegLoss` 数学严格等价（最大误差 `< 1e-6`）**。
- **核心改动**：
  1. **9×9 2D 高斯拆解为 `1×9` + `9×1` 可分离 1D 深度可分离卷积**（乘加从 81 次降为 18 次，乘法量直接降为 `2/9`）；对多通道复用 `groups=C` 连续调用，去掉大张量中间缓冲；
  2. **新增 `precompute_target_ctx(gt)` 方法**：每个 Step 仅算 **1 次** `GT` 高斯金字塔及 `[x_s, mu_x, sx2, den]` 并缓存在上下文对象里，从学生循环内彻底剔除 `GT` 侧所有模糊、均值、方差与 `log2` 分母计算；
  3. **三统计量通道打包一次算完**：前向计算某学生损失时，将 `(y, y * y, x_s * y)` 在通道维拼为 `(N, 3, H, W)`，执行 **1 次** `groups=3` 可分离高斯卷积即可同时产出 `(mu_y, E[y^2], E[xy])`，配合 `torch.compile(mode="default")` 融合 `g_neg` 与 `log2`，单个 48-clip 子块预计从 `172.7 ms` 压至 **`~9–12 ms`**，全步 `3,453 ms` 暴降至 **`~180 ms`**！

---

### Idea #352：「一师五生」全损失真值/教师上下文共享引擎（`SharedLossContext`，再砍 `~750 ms/step`）

- **改动文件**：[`research_core/losses_distill/losses.py`](./research_core/losses_distill/losses.py)、[`research_core/client_archs/models.py#L921`](./research_core/client_archs/models.py#L921)、[`research_core/train_multi_client_gpu.py#L1507-L1585`](./research_core/train_multi_client_gpu.py#L1507)
- **核心改动**：在每个训练 Step 进入 5 个学生的循环前，通过 `with torch.no_grad():` 为当前 batch（`192`  clips）一次性算好以下 5 项全共享上下文，全部 5 个学生直接按切片 `[c_off:c_end]` 读取：
  1. **共享双向几何与光流金字塔（`MultiHopTemporalLoss`）**：一次性算完 `wg_true`（dt=1）、`f2/m2/w2_g_true/w2_g`（dt=2）、`f4/m4/w4_g_true/w4_g`（dt=4）以及三者的光度门控权重 `c_gate, c2, c4`——每步 `grid_sample` 次数从 `75` 次锐减至 `35` 次，耗时降幅 `~55%`；
  2. **共享双三次基准图（`base`）与 `mse_b`**：一次性计算 `bic_flat = F.interpolate(lr_flat, ..., mode="bicubic")` 及逐块 `mse_b`，既喂给 `BicubicNonRegressionMarginLoss`，又以可选参数 `precomputed_base` 直接传入 `ClientSRNet.forward()`，**免去 5 个学生每轮各自重算 4 遍相同双三次插值**；
  3. **共享小波目标与置信图**：一次算完 `g_sub`、`t_sub` 与置信图（含 Idea #360 的 2 级小波）；
  4. **共享复数 FFT 目标谱**：一次对 `GT` 跑 `rfft2` 得到 `(log1p(|tf|), t_unit)`；
  5. **共享真值拉普拉斯与邻域包络**：一次算完 `lap_t, tdx, tdy, t_max, t_min`。

---

### Idea #353：上限教师 `B*T` 向量化前向 + 启动期全量包长 GPU 常驻 + `T=7 → T=5` 零边界满血蒸馏

- **改动文件**：[`research_core/upper_bound/models.py#L283-L324`](./research_core/upper_bound/models.py#L283)、[`research_core/train_multi_client_gpu.py#L318, L337-L345, L1470-L1491`](./research_core/train_multi_client_gpu.py#L337)
- **核心改动**：
  1. **启动期全量包长比 GPU 张量常驻（消灭 `av.open()` 主线程 I/O 阻塞）**：在 `GPUResidentDataEngine.__init__` 用 16 线程并行一次扫描完全部训练流的 `extract_display_rel_packet_bits()`，构建静态 GPU 常驻张量 `pkt_ratios_gpu: Tensor[N_streams, 120]`（7,572 × 120 fp16 仅占 **`1.8 MB`**！），训练期直接传整数索引 `stream_ids` GPU O(1) 切片，彻底消灭训练主循环磁盘文件句柄打开与 CPU-GPU 同步等待；
  2. **`UpperBoundMultiFrameNet.forward` 向量化重写（100% 兼容现有 `ub_540p/720p` 权重，0 参数改动）**：把 `L283-L285` 的 `feat_extract`、`prior_cond` 与 `L317-L318` 的 `bicubic`、`self.up` 全部从 `for i in range(t):` 串行 Python 小内核改成 `flatten(0, 1)` 单次 `B*T` 批融合算子，同时把教师批大小从 `t_clip_mb=16` 放大至 `t_clip_mb=64`（显存峰值仍安全控制在 `< 65 GB / 96 GB`），并结合 `torch.compile(mode="default")`，使教师总耗时从 `2,126 ms/step` 压缩至 **`~800 ms/step` 以内**；
  3. **【质量+速度双赢】教师使用 `T=7` 带前后 1 帧 Halo 上下文、裁剪中心 `T=5` 帧蒸馏学生（解决 Badcase C）**：预取器解码 `clip_len=7`（MP4 已全部常驻 RAM，额外多解 2 帧几乎零耗时）送入双向教师，**教师输出的帧 `[1..5]` 左右两侧均享有完整真实光流传播信息**，彻底消除过去第 0 帧与第 4 帧单向盲区，学生依然在 `T=5` 上训练与算损失！

---

### Idea #354：优化步内等效核计算复用 + 分级微批直通免拆块（`Client-L/S` `mb=192`，`Client-P` 单步仅折叠 1 次）

- **改动文件**：[`research_core/client_archs/models.py#L242-L259, L398-L437`](./research_core/client_archs/models.py#L242)、[`research_core/train_multi_client_gpu.py#L1512-L1531`](./research_core/train_multi_client_gpu.py#L1512)
- **核心改动**：
  1. 在消除 `VIF-NEG` 与重复损失显存高峰后，`Client-L`（16ch）与 `Client-S`（28ch）动态显存极低：将 `Client-L` 与 `Client-S` 的微批/累积块调高为 `L: 192 (1次前向), S: 96 (2块), P: 48 (4块)`，直接砍掉大量 Kernel Launch 与 Python 调度间隙；
  2. 针对仍需拆为 2 块以上的学生：优化同一步内多个 `c_off` 子块的折叠核重用——先独立算好一次本步可微等效权重图（或者仅在 `step` 首块前组装全层等效参数，在末块 backward 完成后更新一次），避免在完全相同的权重张量上重复做 4 遍 `einsum` 与 `5 分支叠加`。

---

### Idea #355：主机富余 RAM 自动「热流 `uint8` 缓存池」—— 将 CPU 数据等待永远按死在 `< 0.05s/epoch`

- **改动文件**：[`research_core/train_multi_client_gpu.py#L351-L432, L581-L591`](./research_core/train_multi_client_gpu.py#L351)
- **瓶颈预判**：当 GPU 单步从 `4.8s` 降至 `~1.5s` 时，CPU 28 线程每步软解码 `192 × 2 = 384` 段 `7` 帧 MP4（约 `1.0–1.2s/step`）将贴近 GPU 耗时上限！
- **核心改动**：在 `_preload_hot_pt_and_mp4_ram` 检测剩余主机 RAM（当前可用 **`~105 GB`**，预载全部 MP4 仅用 `21.5 GB`，尚余 **80+ GB** 闲置内存！），自动把**最高频 GT 源片与 `screen_ui` / 端点高权重训练流**提前在启动期并行解码为连续 `uint8` RAM/SHM 张量（容量上限自适应保留 `20 GB` 安全余量）；读取张量切片仅 **`0.02 ms`**（比软解码 H.264/HEVC MP4 快 **`300×`**），彻底锁死 GPU 零空等！

---

## 三、 第二战役：一轮封神冲刺 SOTA 画质与彻底清零第三轮 Badcase 篇（`Idea #356 – #364`）

> 全部架构微调严格遵守：1）`Client-L/S/P` 均保持纯 `Conv3x3 + PReLU + PixelUnshuffle/Shuffle + Seam3DLUT + clamp` 无状态着色器范式；2）所有新增先验交互全部在 CPU 2s 预折叠阶段闭合，**GPU 着色器每帧计算量增量为 `0.00 GMACs`**；3）全系 `.bin` 体积严格锁定 `< 420 KB`。

### Idea #356：打破 `HyperBasisConv3x3` 双线性零点鞍点 —— 基底单位谱归一化 + 有界 `tanh` 门控 + 跨码率分离正交正则（专治 `Badcase B`）

- **病根精确定位**：[`models.py#L381, L491, L499`](./research_core/client_archs/models.py#L381) 中 `basis_weight` 初始化 `std=2e-3` 同时 `V3HyperPriorModulator` 又以 `std=1e-2` 输出再乘 `0.1`，导致乘积初始只有 `2e-6` 量级，反向传播时 $\frac{\partial L}{\partial \text{MLP}} \propto W_{\text{basis}} \approx 0$ 且 $\frac{\partial L}{\partial W_{\text{basis}}} \propto \alpha \approx 0$，造成 **4 组动态核基底在训练初期互相卡死、分化缓慢**！
- **改动方案**：
  1. 对每组基底卷积核 `basis_weight[k]` 做**单位谱归一化**：有效核为 $\hat{W}_k = W_k / (\|W_k\|_F + 10^{-6})$，彻底固定空间滤波形状的尺度，消除与系数 $\alpha_k$ 之间的双线性尺度漂移（不对其施加多余 L2 压缩）；
  2. 将 `prior_mod` 对基底系数改为有界强响应映射 **$\alpha_k(p) = 0.20 \cdot \tanh(\text{MLP}_{\alpha,k}(p))$**（偏置初始化引入对称非零扰动 `[-0.1, +0.1]` 或输出层 `std=0.15`），确保 Step 1 即刻产生健康梯度，激活“高码率微纹理负瓣核”与“弱网低通去块核”的剧烈空间形态分化；
  3. 增加 **批内跨先验方差激励惩罚（`Basis Diversity Bonus`）**：在同 batch 内不同 `(qp_norm, codec_id, is_screen)` 样本间鼓励 $\text{Var}_b(\alpha_k(p_b))$ 维持非零下界，防止多基底坍缩为一维均值偏置！

---

### Idea #357：补齐 `Client-P (720p, ×1.5)` 缺失的高分辨率浅层直通高速路 + 对称沙漏增强（专治 `720p CRF 22 xiph_tractor`）

- **病根精确定位**：[`models.py#L732-L738, L998-L1006`](./research_core/client_archs/models.py#L732) 中，`Client-P (540p)` 在沙漏回升后具备 `f_hi = hg_shuffle(f_up) + s2`，完整保留了 540p 原生精细边缘；但 **`Client-P (720p)` 因 `hg_has_up=False` 直接从 `360p` 隐状态进 `tail`（`PixelShuffle(3)`）**，导致 `stem1/stem2` 在 720p 全分辨率上辛苦提取的高频细节 `s2` 只能通过降采样 bottleneck 转发，没有高分辨率无损跳跃，直接拖累了 `720p` 高码率细碎树枝与文字重建上限！
- **核心改动**：
  - 将 `Client-P (720p)` 通道调整为与 `unshuf_ch` 天然整数对齐的 **`stem_ch = 16, mid_ch = 64 (= 16 × 4), num_body = 3`**（或保持 `48` 并以 `groups` / 直接 `16 -> 64` 匹配），使得 `hg_unshuffle(s2)`（形状 exact 为 `(B, 64, H/2, W/2)`）与主干 `feat`（形状 `(B, 64, H/2, W/2)`）**逐通道 1:1 对齐**！
  - 直接启用 **0 参数 0 卷积开销的高清特征长跳跃 `feat_out = feat + skip_hr * hg_unshuffle(s2) + skip_alpha * f_head + skip_beta * f_mid`**！经核算，`basis_groups=mid_ch` 与 `expand` 下折叠后 `Client-P (720p)` FP16 `.bin` 仍严格控制在 **`< 400 KB < 420 KB`**，单帧算力约 `24.5 GMACs`（与 `540p` 完美齐平），直接打通 `720p` 高码率与文字笔画无损旁路！
  - 注：该特征相加可完全复用 [`client_sr_v3.comp`](./client_sdk/shaders/client_sr_v3.comp) 的 `op_span_combine`，保证 GLES 3.2 逐像素校验 `> 73 dB`。

---

### Idea #358：先验门控自适应 `Seam-3DLUT`（`Prior-Baked Seam-3DLUT`，零着色器改动）

- **病根定位**：[`models.py#L513-L570`](./research_core/client_archs/models.py#L513) 中的 `Seam3DLUT` 虽已挂载到 `Client-L` 与 `Client-S`，但其输出强度在所有 `(QP, codec, screen)` 上固定共用同一个静态 `8×8 seam_mask`——在 `CRF 36–38` 极重块效应流上去块力度还不够大胆，而在 `CRF 18–22` 洁净流上又易带来轻微过平滑。
- **核心改动**：让 `V3HyperPriorModulator` 额外多预测 1 组轻量分片调节向量（标量/分带增益 `g_lut(p) = 2.0 * sigmoid(raw_lut)`，初值 `1.0`），训练期实时乘在 `Seam3DLUT` 输出的 `delta_lr` 上；**部署期由 CPU `bake_segment_prior()` 直接把 `g_lut(p)` 乘进 `8×8 seam_mask` 张量内打包**！
  - **端侧成果**：[`client_sr_v3.comp`](./client_sdk/shaders/client_sr_v3.comp) 的 `op_seam_lut` **一行着色器代码不用改、0 额外指令、0 字节体积增量**，却实现“高码率 `CRF 18–22` 自动收敛减淡防糊 + 弱网 `CRF 36–40` 全力清扫 `8×8` 宏块接缝”！

---

### Idea #359：增强分辨率归一化 `rd_complexity` + 全 7D 联合驱动 `QPAdaptiveTrustClamp` + 快速参数组解锁

- **改动文件**：[`research_core/dataset.py#L51-L84`](./research_core/dataset.py#L51)、[`research_core/client_archs/models.py#L573-L622`](./research_core/client_archs/models.py#L573)、[`research_core/train_multi_client_gpu.py#L1167-L1181`](./research_core/train_multi_client_gpu.py#L1167)
- **核心改动**：
  1. **解冻并多维化 `QPAdaptiveTrustClamp`**：当前 `theta` 被放在 `main_params` 吃着 `weight_decay=1e-4`，在 `softplus(-5.5)` 小梯度下几乎纹丝不动，且完全忽略 `codec_id`（HEVC 振铃与 H.264 块边缘截然不同）和 `rd_complexity`。现将 `trust_clamp` 参数移入独立快速组（`lr = 5.0 * base_lr, weight_decay = 0.0`），并用轻量小线性头映射 7D `prior` 生成 $\delta(p) \in [0.004, 0.08]$（仅在 CPU `bake_prior()` 输出单一标量 `u_delta`，**着⾊器零改动**！）；
  2. **双分辨率精确标定 `rd_complexity`**：修正 `_log_bpp_norm` 在 `540p` 与 `720p` 同 CRF 下约 `15–20%` 的基础 bpp 差异，使 `720p` 与 `540p` 的复杂度语义完美一致。

---

### Idea #360：双尺度小波 +「教师净胜掩码（Teacher Advantage Gate）」零负迁移高频蒸馏（直击 `Badcase A & B`）

- **改动文件**：[`research_core/losses_distill/losses.py#L125-L173`](./research_core/losses_distill/losses.py#L125)
- **核心改动**：
  1. **升级为 2 级 Haar 小波高频金字塔**：在原有 Level-1（`2px` 极高频 `LH1, HL1, HH1`）基础上增加 Level-2（对 `LL1` 再分解一次得到 `4px` 中高频 `LH2, HL2, HH2`，直接对应 `VMAF-NEG` 第 1–2 尺度与自然树叶/衣物纹理频段），同样一次预计算由 5 个学生共享；
  2. **引入无参 `Teacher Advantage Gate`**：在每个小波高频位置计算教师相对双三次与学生的真实优势门限：
     $$M_{\text{adv}} = \mathbb{I}\Big(|T_{\text{hf}} - G_{\text{hf}}| < |B_{\text{hf}} - G_{\text{hf}}|\Big) \cdot \text{conf}_{\text{exp}}(|T - G|)$$
     在高码率 `CRF 18–22` 上一旦多帧教师某局部小波频带反而略差于原版双三次（即造成 `xiph_tractor` 微弱负收益的局部点），立即自动屏蔽教师错误引导，让模型放心超越教师回归真值 `GT`！

---

### Idea #361：空间纹理焦点加权（`Focal Texture Hardness`）+ `Live / VOD` 双模式时域约束（直击 `xiph_park_joy` 与直播流）

- **改动文件**：[`research_core/losses_distill/losses.py#L197-L319`](./research_core/losses_distill/losses.py#L197)、[`research_core/train_multi_client_gpu.py#L1556-L1586`](./research_core/train_multi_client_gpu.py#L1556)
- **核心改动**：
  1. **归一化空间硬度权重（Mean-1 Spatial Focal Weight）**：计算真值局部 Sobel/梯度能量并与全图均值归一化：$w_{\text{focal}}(x, y) = \text{clamp}\!\left(0.65 + 0.70 \cdot \frac{|\nabla Y_{\text{GT}}|}{\overline{|\nabla Y_{\text{GT}}|} + 10^{-4}},\; 0.65,\; 2.2\right)$（全帧均值严格保持 `≈ 1.0` 不改变整体梯度量级），乘入主像素保真损失，阻止大片纯色天空掩盖掉 `park_joy` 树叶与文字笔画边缘的回归误差；
  2. **`Live (bframes=0)` vs `VOD (bframes=3)` 自适应时域权重**：在 `MultiHopTemporalLoss` 中读取先验第 2 维 `is_live_vbv`——对 `VOD` 流强化 `hop2 + hop4 (0.50 / 0.25)` 锁死 `4` 帧 B 帧金字塔呼吸周期，对无 B 帧的 `Live VBV` 流切换强化 `hop1 + accel (1.0 / 0.40)`，精准压制直播突发码控跳帧闪烁！

---

### Idea #362：重构 `120` 轮黄金三阶段曲线 + 防模糊 Phase C 混合保真 + 全 `Val` 坐标上升 `Model Soup`

- **改动文件**：[`research_core/train_multi_client_gpu.py#L1056-L1135, L1189, L1556-L1580`](./research_core/train_multi_client_gpu.py#L1056)、[`scripts/run_v3_graduation_pipeline.py`](./scripts/run_v3_graduation_pipeline.py)
- **核心改动**：
  1. **从 `108` 轮精调为 `120` 轮黄金比例**（依赖 `Idea #351–#355` 提速 `~3×` 后，`120` 轮总耗时仍仅 `~5 小时/分辨率`！）：
     - **Phase A (`Ep 1–36`)**：`Charbonnier + 0.05 PhaseFFT + 0.35 DoubleWavelet-HF-Adv + 0.04 ProjectorKD + L_eq + L_ortho`；
     - **Phase B (`Ep 37–98`)**：全感知结构与跨周期时域阶段（`FastVIFNeg + LapGatedEdge + BicubicHinge + Live/VOD MultiHopTemp + Teacher-TTA SoftBlend`）；
     - **Phase C (`Ep 99–120`，其中 `Ep 109–120` 为 12 轮全层 `STE-FP16 QAT`)**：保留微重启（`LR: 7e-5 -> 2e-6`）与 `Pure L2 + FastVIFNeg (0.12) + BicubicHinge (0.50)` 的同时，**绝不彻底砍掉高频教师锚点——保留 `0.10 * DoubleWavelet-HF-Adv + 0.03 * PhaseFFT`**，既拿到 Pure L2 的最高 PSNR，又锁死 Phase B 练出的树叶与文字锐度，彻底告别“Phase C PSNR 微涨但 VMAF-NEG 微跌”！
  2. **升级 `apply_v3_qat_model_soup`**：最后 `Ep 120` 选汤阶段，用全 64 条验证流（含分层 32 条实时 `libvmaf`，替代当前的 16 条）在 `baked-FP16` 部署态下对 `(ema_qat, ema_fast, ema_slow, top3_qat)` 做 **2 轮坐标上升细粒度融合寻优**（不再只局限于 6 组固定配比），确保在 `PSNR-Y + VMAF-NEG + E_temp` 上榨干最后每一分效用。

---

### Idea #363：现有上限教师「零重训」潜能满榨 —— 50% 概率水平翻转 TTA 自集成软标签 + 双向融合特征蒸馏

- **改动文件**：[`research_core/train_multi_client_gpu.py#L1469-L1491`](./research_core/train_multi_client_gpu.py#L1469)
- **核心改动**：继续 100% 复用已跑完 45 轮的 `ub_540p_best.pt` / `ub_720p_best.pt`（0 小时教师重训开销！）。依托 `Idea #353` 将教师速度提升 `2.5×+` 后：
  - 在 **`Phase B & Phase C` 蒸馏阶段对每次教师前向以正反水平翻转双路平均（2× Self-Ensemble + 注意同步翻转 `flow` 的 `-u` 分量）**：直接免费把教师软标签等效品质再拔高 **`+0.08 ~ +0.14 dB`（540p 直逼 `~30.0 dB`、720p 直逼 `~31.1+ dB`）**，单步仅多耗时 `~0.4s`，整体仍比方案 A 快 **`~2.5×`**！

---

### Idea #364：全彩 `YGuidedChromaHead` 部署对齐升级 —— 抽取真 `baked-FP16` 亮度特征 + 跨通道边缘防渗色损失 + 全流覆盖

- **改动文件**：[`research_core/train_chroma_head.py`](./research_core/train_chroma_head.py)
- **核心改动**：
  1. 将色度训练流上限从 `24` 扩充至 `120`（并显式混入带红蓝矢量字/UI 的合成流与 `CRF 18–38` 样本），微调轮次设为 `25` 轮；
  2. 抽取特征阶段由未折叠 FP32 改为 **`baked-FP16` 部署态主干特征**（`fold + bake` 后再取特征）；
  3. 损失函数中除 `Charbonnier + EdgeGradient` 外，增加 **亮度边缘引导色度防渗色项**（鼓励 UV 空间梯度分布与 Y 边缘权重对齐，彻底清零彩字白边/彩边）。

---

## 四、 第三战役：端云协同破冰、实测 PCHIP ABR 省流闭环与终考交付（`Idea #365 – #368`）

### Idea #365：重构发送端编码寻优配方空间 —— 绕开 `aq-mode=3` 屏幕码率膨胀坑，兑现 `HEVC -5%~-9%` 额外省流

- **改动文件**：[`research_core/sender_opt/search_shared_recipe.py#L40-L53, L295-L318`](./research_core/sender_opt/search_shared_recipe.py#L40)
- **针对 [`reports/pilot_v3/sender_opt_pareto.json`](./reports/pilot_v3/sender_opt_pareto.json) 失败原因重构搜索空间**：
  - 全量验证已证明 `aq-mode=3` 会在深色高对比 UI 面板上触发过度加码（`synth_screen_val` `legacy_bdrate = +5.727%`）；
  - 新搜索网格严格锁定 `aq-mode=2` 稳态方差自适应，交叉搜寻 **`Lanczos / 温和 Bicubic(b=0.15, c=0.425)`** × **`x265: limit-sao=1 / no-sao, psy-rd∈{1.0, 1.25, 1.5}, psy-rdoq∈{0.0, 0.15}, deblock∈{"0,0", "-1,-1"}`** × **`x264: aq-strength∈{0.85, 0.95, 1.0}, psy-rd∈{"0.95,0.0", "1.05,0.05"}, deblock∈{"0,0", "-1,-1"}`**，且仅当全部 4 条 `Val` Clip 同时满足 **`max(legacy_bdrate) <= 0.0%`** 时才放行选为最优共享配方。

---

### Idea #366：热片 Top-10% 独立赛道 `336B/2s` 实例自适应 RDO 升级

- **改动文件**：[`research_core/sender_opt/optimize_hot_vod_sidecar.py#L155-L245`](./research_core/sender_opt/optimize_hot_vod_sidecar.py#L155)、[`scripts/run_v3_graduation_pipeline.py`](./scripts/run_v3_graduation_pipeline.py)
- **核心改动**：把目前仅用 `Charbonnier` 的 20 步热片旁路优化改为 **`Charbonnier + 0.12 * FastVIFNegLoss + 0.08 * LaplacianGatedAntiHalo`** 联合感知 RDO 目标，同时把 `trust_clamp` 分片阈值 `δ_seg`（2B）与 `seam_lut` 缩放因子（2B）一并纳入 `<= 336 B / 2s` 预算并在全量 4 段 `Val` 上输出独立热片赛道报告（`1.34 kbps` sidecar 比特严格计入总码率）。

---

### Idea #367：彻底重构 `empirical_sr_ladder` 与 `abr_simulator` —— 100% 实测 PCHIP 曲线插值解锁 `25%–38%` 真实省流闭环

- **改动文件**：[`scripts/eval_protocol/eval_models_bdrate_and_badcases.py#L536-L611`](./scripts/eval_protocol/eval_models_bdrate_and_badcases.py#L536)、[`abr_simulator/simulate.py#L41-L276`](./abr_simulator/simulate.py#L41)
- **彻底推翻当前静态估算法导致 `0.0%` 省流的病根**：
  1. 在 `build_three_bucket_ladder` 中，**废弃硬编码静态底座 `{79.0, 86.5, 93.0}`**！直接按内容分桶 `Easy (35%) / Medium (45%) / Hard (20%)`，利用每条 VOD 序列真实测得的 **`(es_bitrate_kbps, vmaf_neg)` RD 曲线作 PCHIP 单调保形插值**（分别插出 `Lanczos` 与 `Client-L/S/P` 在 `540p (1100 kbps)`、`720p (2200 kbps)` 与原生 `1080p (4500 kbps)` 档位上的**真实实测等效 VMAF-NEG 分数**）；
  2. 在 `abr_simulator/simulate.py` 中同台对比 **Standard ABR vs SR-Aware Rate-Cap vs SR-Aware BOLA vs SR-Aware RobustMPC** 四种策略，支持 `vmaf_cap ∈ {86.0, 88.0, 90.0}` 敏感性曲线与真实带宽 Trace 波动模型，彻底打通“不增卡顿、QoE 同向微涨的前提下，真实下行码率直省 **`25% ~ 38%`**”的闭环证据链！

---

### Idea #368：补齐 `CRF 18 / 1080p CRF 42` 网格端点 + 严守 `Test` 集一次性终考合规门禁

- **改动文件**：[`scripts/eval_protocol/eval_models_bdrate_and_badcases.py`](./scripts/eval_protocol/eval_models_bdrate_and_badcases.py)、[`scripts/run_v3_graduation_pipeline.py`](./scripts/run_v3_graduation_pipeline.py)
- **核心改动**：
  1. 对 `Val`（及最终冻结后才碰的 `Test`）编码网格统一支持增补 **`CRF 18`（540p/720p/1080p 高质量锚点）与 `1080p CRF 42`（低质量锚点）**，消除 `synth_screen_val libx265` 等高画质序列因有效交叠区间过窄产生的假性 BD-rate 跳变；
  2. 将 `run_v3_graduation_pipeline.py` Stage 7 默认锁定为 **仅跑完 120 帧全长 `Val` 评测、Shader 验证、配方寻优、Sidecar 与 PCHIP-ABR 仿真**；只有当传入显式参数 **`--run-final-blind-test`** 且确认 `Val` 全线达成 SOTA 并冻结 checkpoint SHA256 时，才解锁 `Stage 7d` 在完全未接触过的 `Test` 盲测集上执行**唯一一次终考出分**，100% 满足顶会顶刊（IEEE TCSVT）审稿要求。

---

## 五、 全量 `Idea #351 – #368` 收益、开销与单一 24h 实例时间总预算表

### 5.1 点子总账与端侧红线核查（全部 `0.00` 额外端侧 GMACs，全部 `.bin < 420 KB`）

| 编号 | 核心改进 | 主要改动文件 | 端侧算力增量 | 包体增量 | 核心收益 / 解决的痛点 |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **#351** | `FastVIFNegLoss` 分离高斯 + GT 共享 + `groups=3` | `losses.py`, `train_multi_client_gpu.py` | `0.00` | `0 KB` | **`3,453 ms → ~180 ms/step`**（单点提速 **~18×**） |
| **#352** | `SharedLossContext` 五生共享 GT/Flow/DWT/FFT | `losses.py`, `models.py`, `train_multi_client_gpu.py` | `0.00` | `0 KB` | 再砍 `~750 ms/step`（50%↓ `grid_sample` 与插值） |
| **#353** | Teacher `B*T` 向量化 + 包长 GPU 常驻 + `T=7→5` | `upper_bound/models.py`, `train_multi_client_gpu.py` | `0.00` | `0 KB` | Teacher **提速 `2.4×`** + 消灭 40% 首尾帧退化 |
| **#354** | 跨子块等效核复用 + 分级大微批免拆块 | `client_archs/models.py`, `train_multi_client_gpu.py` | `0.00` | `0 KB` | 再省 `~300 ms/step`，L/S 免拆块跑满 |
| **#355** | 闲置 RAM/SHM 热流 `uint8` 缓存池 | `train_multi_client_gpu.py` | `0.00` | `0 KB` | 把 `data_wait_sec` 按死在 `< 0.05s/epoch` |
| **#356** | `HyperBasis` 谱归一化 + `tanh` 有界门控 + 对比分离 | `client_archs/models.py` | `0.00` | `0 KB` | 打破 `2e-6` 梯度死锁，激活多码率形态分化 |
| **#357** | `Client-P (720p)` 对齐通道补回 720p 浅层跳跃 | `client_archs/models.py` | `+0.6G`*(补齐至 ~24.5G)* | `< 400 KB` | 挽回 `720p` 高码率细碎纹理（`xiph_tractor`） |
| **#358** | 先验门控自适应 `Seam-3DLUT`（CPU 烘焙进 Mask） | `client_archs/models.py` | `0.00` *(Shader 零改)* | `+0.02 KB` | 高码率收敛不模糊，弱网强力去宏块接缝 |
| **#359** | 双分辨率校准 `rd_complexity` + 全 7D 解冻钳位 | `dataset.py`, `models.py`, `train_multi_client_gpu.py` | `0.00` | `< 0.2 KB` | `delta(p)` 区分 Codec/复杂度，兼保高码与屏幕 |
| **#360** | 双尺度小波 + `Teacher Advantage Gate` 蒸馏 | `losses.py` | `0.00` | `0 KB` | 覆盖 `4px` 中频纹理，100% 杜绝高码率负迁移 |
| **#361** | 空间硬度焦点加权 + `Live/VOD` 双模时域权重 | `losses.py`, `train_multi_client_gpu.py` | `0.00` | `0 KB` | 主攻 `park_joy` 与直播波动，不掉 `E_temporal` |
| **#362** | `120` 轮黄金曲线 + 防模糊 Phase C + 坐标上升 Soup | `train_multi_client_gpu.py`, `run_v3_graduation_pipeline.py` | `0.00` | `0 KB` | PSNR 与 VMAF-NEG 双收官冲顶，消除模糊回退 |
| **#363** | 教师 `2× Self-Ensemble` 自集成软标签 + 双向融合特征 | `train_multi_client_gpu.py` | `0.00` | `0 KB` | **零教师重训开销**再涨 `+0.08 ~ +0.14 dB` 上限 |
| **#364** | 全彩 `YGuidedChromaHead` 接入真 `baked-FP16` 特征 | `train_chroma_head.py` | `<0.22G`*(可选 UV)* | `< 4 KB` | 120 条流+UI 彩边对齐，大幅提升 `PSNR-U/V` |
| **#365** | 避开 `aq-mode=3` 陷阱的双群体共享配方空间 | `search_shared_recipe.py` | `0.00` | `0 KB` | 全 4 Clip `legacy <= 0.0%` 下兑现 HEVC 额外省流 |
| **#366** | 热片 `336B/2s` Sidecar 升级 `VIF-NEG+Halo+δ` RDO | `optimize_hot_vod_sidecar.py` | `0.00` | `336 B/2s` | 全 4 段 Val 测出可审计热片赛道极值 |
| **#367** | 实测 PCHIP 阶梯 + BOLA / RobustMPC ABR 仿真 | `eval_models_bdrate_and_badcases.py`, `simulate.py` | `0.00` | `0 KB` | **破除 `0.0%` 假死，兑现 `25%–38%` 真实省流** |
| **#368** | `CRF 18 / 42` 端点网格 + 冻结 `Test` 唯一一次终考锁 | `eval_models_bdrate_and_badcases.py`, `run_v3_graduation_pipeline.py` | `0.00` | `0 KB` | 消除窄区间统计假象，严格满足顶会零泄漏铁律 |

### 5.2 全新 Colab 24h 单实例总耗时估算（100% 稳妥一晚跑透）

- **Stage 1（增补流归档）& Stage 2（双倍率多帧教师 45+45 轮）**：**`0.0 小时`**（直接复用云盘既有完整产物，跳过！）；
- **Stage 3a（`540p ×2` 五档联合蒸馏 `120` 轮 + QAT + 坐标上升 Soup）**：提速后约 **`~1.4 – 1.6s/step`（`~140–160s/轮`）** $\times 120 \approx$ **`4.8 – 5.3 小时`**；
- **Stage 3b（`720p ×1.5` 五档联合蒸馏 `120` 轮 + QAT + 坐标上升 Soup）**：约 **`~1.5 – 1.7s/step`（`~150–170s/轮`）** $\times 120 \approx$ **`5.0 – 5.7 小时`**；
- **Stage 4–7（双倍率全彩 UV 25 轮 + FP16/INT8 导出与 GLES 3.2 验证 + 共享编码配方 + 热片 Sidecar + 120 帧全长 Val + 实测 PCHIP-ABR）**：约 **`1.2 – 1.5 小时`**；
- **全流程总计耗时**：**约 `11.0 – 12.5 小时`**（相较改造前再提速 **`~2.5×`**，在单一 24 小时新实例内留出超过 `11 小时` 的绝对安全冗余，彻底告别跨实例折腾与中途断训风险！）。
