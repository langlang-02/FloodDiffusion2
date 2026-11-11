# G1 rot69 latent 的 FD2 分段文本训练

本入口冻结 FD1 的 G1 rot69 因果 VAE，用32维 posterior mean（不额外缩放）训练 FD2 生成器。生成器从随机权重开始，使用 Partial Attention、共享历史8窗口、CLIP ViT-B/32 token hidden states。未加入尚未构造的 latent FK 几何矩阵，扩散损失为有效窗口元素平均 MSE。

## 数据与文本对齐

复用相邻 `FloodDiffusion/outputs/bones_g1_native38`、`bones_g1_rot6d69` 和 `g1_segment_labels_v1`。VAE 为 `FloodDiffusion/outputs/g1_rot69_root_temporal_500ep_bs2048_mpjpe/best.pt`。

文本来自 BONES-SEED 的 `seed_metadata_v002_temporal_labels.jsonl`，不使用整段全局描述。latent位置 j 的原始时间为：

```text
(start_frame + min(4*j, frames-1)) / 20 秒
```

采用左闭右开区间，保留原始镜像动作对应的左右标注。相邻相同描述合并，区间转换为 `text` 和 `text_end`；FD2 cross-attention mask 限制每个位置读取对应描述。间隙使用空文本并保留动作监督，20条完全无标注训练片段排除，最终148885条训练片段。训练/验证/测试沿用原始 source-group 划分；验证使用既有8107条冻结 cohort，测试不参与选择。

## 启动与恢复

以 Linux 用户 `langlang` 在 Zellij 中运行：

```bash
bash scripts/run_g1_fd2_segment_3gpu.sh
# 同一输出目录恢复：
bash scripts/run_g1_fd2_segment_3gpu.sh \
  --resume outputs/g1_fd2_rot69_segment_clip_k8_500ep_bs128/latest.pt
```

固定物理 GPU1/2/3，每卡64，全局192。默认500epochs、1024hidden/8层/8头、chunk5个latent、10个schedule步、K8、CFG5、文本dropout0.1、EMA0.99。AdamW2e-4，1000update预热后余弦降至1e-6；VAE FP32，扩散BF16，启用非重入activation checkpointing。W&B在线项目为 `flood-g1-fd2`，使用langlang已有凭据，禁止输出或复制密钥。

每轮保存latest，每25轮保存编号权重。沿用现有分段生成实验的策略：关闭周期性全量生成验证，仅在最后一轮生成验证并按global MPJPE保存best。恢复保留优化器、EMA、学习率进度与各rank RNG；源代码、数据、文本、VAE和CLIP身份必须匹配。DistributedSampler每轮至多丢弃2条训练样本，随shuffle轮换。

日志位于 `outputs/g1_fd2_rot69_segment_clip_k8_500ep_bs128.log`；运行目录的 `live_status.json` 含step、loss、ETA和显存，`wandb_run.json` 含在线链接。

## 验证

```bash
/data/langlang/envs/gentrack-momask/bin/python \
  -m unittest discover -s tests -p test_g1_fd2.py -v
```

测试覆盖时间偏移/间隙/尾帧、细分文本mask、历史及窗口隔离、activation checkpoint梯度一致性。实际三卡完整模型/每卡128的短程训练、保存、恢复和生成评估在 `outputs/g1_fd2_smoke_production_shape` 验证；smoke评估仅证明流程，不能作为生成质量结论。

## Batch 速度测试与续训（2026-11-03）

三卡端到端实测包含数据加载、VAE、CLIP、FD2反向、DDP通信、AdamW和EMA。每档每轮使用相同12288条动作，先预热每卡1024条。64和128额外使用另一组相同样本复测；以下为汇总吞吐，轮耗时不含评估与权重落盘。

| 每卡batch | 全局batch | 样本/秒 | 预计分钟/轮 | 峰值分配显存GiB/卡 |
|---|---|---|---|---|
| 64 | 192 | 193.27 | 12.84 | 4.12 |
| 128 | 384 | 192.33 | 12.90 | 5.39 |
| 256 | 768 | 131.37 | 18.89 | 8.06 |
| 512 | 1536 | 84.95 | 29.21 | 13.53 |

64与128基本持平（差异不足1%）；指定的64/256/512中选择64。正式训练从epoch1/update388切换到每卡64，保留模型、EMA、优化器与各rank RNG。原始检查点、身份与源码归档在运行目录的 `batch128_archive_epoch0001/`；迁移记录见 `batch_size_migration.json`。`latest.pt` 已更新为可直接恢复的64配置。输出目录保留历史名称 `g1_fd2_rot69_segment_clip_k8_500ep_bs128`，实际batch以identity/日志为准。

目标仍为500epochs，剩余499轮每轮776updates，累计调度终点387612；1000update预热继续，不重启。W&B运行ID仍为 `f8dva8wb`。完整结果位于 `outputs/g1_fd2_batch_benchmark_20261103/summary.json`。

### 临时目录与异常恢复

启动脚本将 `TMPDIR`、`TMP`、`TEMP` 固定为 `/data/langlang/tmp/fd2`（权限700），供 Python、DataLoader 进程通信等临时文件使用，避免系统 `/tmp` 空间不足导致等待。保留短路径以满足 Unix socket 路径长度限制。该设置不迁移数据集或更换 W&B 账户。

2026-11-09 从 epoch223 / step172660 恢复：此前 `/tmp/pymp-*` 创建失败后训练停滞。原 checkpoint 与错误日志保存在实验目录 `tmp_recovery_20261109/`。仍使用 GPU1/2/3、每卡64和原 W&B run。恢复命令：

```bash
bash scripts/run_g1_fd2_segment_3gpu.sh --resume outputs/g1_fd2_rot69_segment_clip_k8_500ep_bs128/latest.pt
```

检查是否正常训练时，应确认 `live_status.json` 的 step 和修改时间持续更新，不能仅依据进程存活或显存占用。

## Latent history corruption experiment (2026-11-11)

`bash scripts/run_g1_fd2_history_3gpu.sh` runs as langlang on physical GPUs 1/2/3.
It initializes generator weights from the stopped baseline checkpoint (epoch 386),
then trains a fresh optimizer/EMA for 100 additional epochs with LR 2e-5.
Only shared historical latent inputs receive additive N(0, 0.1^2) noise;
future interpolation inputs, targets, masks and text alignment remain unchanged.
This is a noisy-history proxy, not model-generated self-rollout. One Bernoulli
choice per sample shares one perturbed history across packed windows.
Using zero-based fractional epoch e, p=0.8*clip((e-5)/75,0,1).
W&B logs probability, observed selection fraction, noise std and epoch progress.
Validation generates motions every 10 epochs and at completion.
Checkpoint identity includes source hashes, Git commit and initialization SHA256.
`--resume` requires the same identity and initialization provenance arguments.
With resume, model/optimizer/EMA/RNG load only from the resumed checkpoint; the
initialization path is retained for provenance and is not loaded again.

## Actual self-rollout from FD2 epoch 100 (2026-11-11)

`scripts/run_g1_fd2_rollout_4gpu.sh` starts a new 100-epoch fine-tuning run as
langlang on physical GPUs 0/1/2/3, batch48 per rank (global192), LR2e-5.
The initialization is the **EMA** in the original FD2 `epoch_0100.pt`, also used
for the initial semantic baseline. Optimizer and fine-tuning epoch count reset.

Training uses three consecutive FD2 windows, width5 latent tokens each (short
clips can have a shortened last window), beginning at a random valid location.
Each window keeps FD2's triangular per-token noise levels and text-time masks.
`z_hat = z_t + (1-t)*v_hat` reconstructs clean latent estimates. Predictions are
detached before feeding subsequent historical inputs; future supervision always
comes from the immutable GT latent. Each sample starts from GT history; at each
boundary it enters self-rollout with epoch-scheduled probability and then stays
in rollout for the rest of that chain. This uses single-forward estimates, as
ReactiveBFM does, not a complete inference sampler. Gaussian-history noise is
disabled. The previous 8-window packed path remains available with depth1;
depth3 uses three sequential windows instead of eight independent packed windows.
The entry probability remains 0 for five new epochs, ramps to0.8 over75 epochs,
and holds for20 epochs. Actual boundary selection fraction is logged separately.

Every20 **new** epochs, paused training saves an EMA-evaluable checkpoint and
runs `scripts/evaluate_g1_semantics.py` on the same1024 held-out windows as the
initial baseline. TMR uses1975 caption segments; OMG uses1086 eligible central
60-frame/30Hz crops. Pinned motion encoders, exact matching cached text/reference
embeddings, seed20261110, batch32 generation, and the same conversion adapters
are used across checkpoints. Adapter calibration checks are required. These are
external BONES-SEED validation results, not official benchmark results; possible
evaluator training overlap is not established. No GT motion prefix is injected.

W&B logs `semantic/{tmr,omg}/r_precision_top{1,2,3}`, `multi_positive_top{1,2,3}`,
matching score, FID and sample counts. Retrieval uses32 candidates and five fixed
shuffle repeats. TMR and OMG have different embedding spaces and retrieval
protocols; compare checkpoints **within** each evaluator, not raw scores between
evaluators. `best_tmr.pt` and `best_omg.pt` independently maximize same-caption
multi-positive top1. All scheduled evaluation checkpoints are retained. MPJPE
is not the checkpoint-selection criterion for this run. The initial baseline is
logged under `baseline/`. Full manifests include checkpoint and reference hashes.

### Four-GPU rollout batch-size benchmark

`scripts/benchmark_g1_fd2_rollout_batch.py` measures the complete training update
on fixed per-rank motion IDs with rollout depth from the checkpoint and entry
probability0.8. All batch sizes use the same1536 warm-up samples and3072 measured
samples per rank. Timing includes VAE, CLIP, three sequential model windows,
backward, DDP synchronization, clipping, AdamW and EMA. It excludes checkpoints
and semantic evaluation. Candidate runs are isolated from production training.

When migrating batch size at a saved epoch boundary, the learned model, EMA,
optimizer and per-rank RNG states remain exact. `g1_fd2/schedule.py` anchors the
current cosine phase to avoid an LR jump as the remaining update count changes.
Rollout probabilities and every20-epoch semantic evaluations remain epoch-based.
The experiment's original source/checkpoint identity is archived before migration.

The 2026-11-11 benchmark selected **batch128 per GPU (global512)** for this run.
Initial128 measurement was149.02 samples/s and its repeat151.51 samples/s;
48/64/256/512 initial measurements were119.95/129.21/107.69/63.42 samples/s.
Measured peak allocated memory at128 was5.99GiB per GPU. Detailed matched-input
results and the final repeated-run selection are in
`outputs/rollout_bs_benchmark_20261111/summary.json`.
Training resumes at completed epoch5/update3880, preserving optimizer/EMA/RNG.
The launch script now automatically resumes `latest.pt` if present and locks
against duplicate launchers. Semantic evaluation remains every20 new epochs.
