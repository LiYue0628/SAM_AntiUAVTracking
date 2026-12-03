# 基于微调 SAM 2.1 Tiny 的红外反无人机多目标跟踪

《大模型原理与技术》课程作业。本仓库基于 Meta [SAM 2](https://github.com/facebookresearch/sam2) 官方代码（上游 commit `2b90b9f`）。在红外多无人机视频上实现了以下工作：

1. SAM 2.1 Tiny 零样本基线：首帧框提示跟踪，以及点网格自动发现 + 记忆关联。
2. 单帧候选分割微调：冻结图像主干，只更新少量掩码解码器参数。
3. 验证集 ID 断裂归因分析，以及据此设计的关联修复。

上游 SAM 2 的原始说明保存在 [`README_SAM2.md`](README_SAM2.md)。实验代码全部位于 [`experiments/sam21_tiny/`](experiments/sam21_tiny/)，实验细节和逐项结果见该目录下的 [`README.md`](experiments/sam21_tiny/README.md)。

## 版本记录

| 日期 | 内容 |
|---|---|
| 2026-11-26 之前 | 基线：首帧框提示（测试集 HOTA 32.3）；自动发现 + 掩码 IoU 关联（测试集 HOTA 16.5、AssA 11.7、IDSW 36264） |
| 2026-11-26 | 读基线代码；实现单帧候选分割微调脚本、候选评测脚本，以及带逐帧诊断日志的跟踪推理 |
| 2026-11-28 | 512 × 512 正式微调（2000 步，26 分钟）；验证集候选 F1 0.42 → 0.64；ID 断裂归因发现约 90% 为重复轨迹；实现关联修复，验证集 HOTA 23.2 → 44.8 |
| 2026-11-30 | 完成消融实验；整理 README 并上传当前版本 |
| 2026-12-01 | 最终配置的测试集全长评测：HOTA 16.5 → 41.8，IDSW 36264 → 2623 |
| 2026-12-02 | 第二轮改进：框回归头（训练 3000 步，23 分钟）、卡尔曼运动模型 + 放宽删轨、按观测吻合度合并；逐项消融 |
| 2026-12-03 | 三项组合的验证集复核：HOTA 44.8 → 51.4，IDF1 54.8 → 65.7（尚未在测试集上评测，未推送） |

## 环境与数据

- 硬件：RTX 4060 Laptop GPU（8 GB）。
- 软件：Windows 11，Python 3.12，PyTorch 2.8 + CUDA 12.6（conda 环境 `MOTIP`），TrackEval 1.3.0。
- 运行前需把 `.local-deps/sam21-eval` 加入 `PYTHONPATH`，其中包含 TrackEval 和 iopath。
- 权重：`checkpoints/sam2.1_hiera_tiny.pt`，用 `checkpoints/download_ckpts.sh` 下载，不随仓库上传。
- 数据：红外多无人机 MOT 数据，按序列划分为 train 31 / val 10 / test 20。图像 640 × 512，目标平均约 13 × 11 px。目录结构为 `<split>/TrainFrames/<seq>/*.png` 与 `<split>/TrainLabels/<seq>.txt`（MOT 格式）。数据不随仓库上传。

## 方法

### 1. 自动发现跟踪管线（`run_discovery.py`）

- 每帧在 48 × 48 均匀网格上给出点提示，由 SAM 2.1 掩码解码器得到候选。
- 候选依次经过尺寸过滤、质量分阈值和框 NMS。
- 每条轨迹由 SAM 2.1 记忆模块预测当前帧掩码，再与候选做掩码 IoU 匈牙利匹配（门限 0.2）。
- 未匹配的候选新建轨迹；连续 8 帧未匹配的轨迹删除。

### 2. 单帧候选分割微调（`finetune_decoder.py`）

| 项目 | 设置 |
|---|---|
| 输入分辨率 | 512 × 512。显存与速度均可接受，因此未降到 256 |
| 冻结部分 | 图像编码器全部（Hiera、FPN、conv_s0/s1）、掩码解码器 Transformer 第 1 层、prompt encoder 除点嵌入外的部分 |
| 训练参数（`heads_attn`） | 掩码解码器的 IoU 头、目标分数头、超网络 MLP、上采样层、输出 token，Transformer 第 2 层与最终 token→image 注意力，prompt encoder 点嵌入。共 2.61M 参数，占解码器 4.22M 中的 62% |
| 正样本 | 每帧随机取至多 24 个 GT 框，每框内均匀采样 2 个点 |
| 负样本 | 24 × 24 抖动网格点，剔除落在目标内或其外扩半个框尺寸环带内的点，每帧至多 96 个 |
| 掩码损失 | 只有框标注，因此用 BoxInst 式框投影 Dice（掩码在 x、y 方向的投影与框对齐）。三路多掩码输出取损失最小的一路回传 |
| 质量分损失 | 正样本：IoU 头回归各路掩码外接框与 GT 框的 IoU，目标分数头用 BCE 推向 1。负样本：两者都推向 0。权重 2.0 |
| 优化 | AdamW，lr 1e-4，weight decay 1e-4，200 步 warmup + 余弦退火，2000 步，每步 4 帧（逐帧反传累积梯度），梯度裁剪 1.0 |
| 数据增强 | 水平翻转、全局增益/偏置抖动（模拟红外强度变化） |
| 训练数据 | train 31 个序列隔帧采样，共 11453 帧 |
| 资源 | 独占 GPU 时 0.86 s/步，峰值显存 3.0 GB，总时长 26 分钟 |

推理时，微调后的解码器只替换“候选检测”这一路（`run_discovery.py --decoder`），记忆跟踪仍使用预训练解码器，避免影响记忆编码。质量分采用 `iou × sigmoid(obj)`，阈值 0.55。微调权重位于 `experiments/sam21_tiny/weights/ft512_decoder_20261128.pt`。

### 3. ID 断裂归因（`analyze_id_breaks.py`）

跟踪时用 `--diagnostics` 记录每帧每条轨迹的记忆预测框、目标分数和匹配结果。某个 GT 再次被匹配到不同的预测 ID 时，记为一次断裂，再按前一条轨迹 A 在断裂帧的状态归因：已删除、预测为空、预测漂移、门限未过、竞争失败。

归因结论：约 90% 的断裂是重复轨迹。同一目标上同时存活两条以上轨迹，而每帧只有一个观测，匈牙利分配在它们之间来回切换，55%–60% 的断裂会切回之前的 ID。重复轨迹有两个来源：

- 同一点的三路多掩码输出彼此嵌套，框 NMS 0.5 去不掉。
- 未匹配的候选一律新建轨迹。

### 4. 关联修复（`run_discovery.py --fix dedup stage2 suppress merge age`）

- `dedup`：候选掩码与更高分候选的交集占小者面积（IoMin）≥ 0.5 时丢弃。
- `stage2`：第一轮匹配后，未匹配的轨迹和候选按 IoMin ≥ 0.3 或中心距不超过一个目标尺寸，再做一次匹配。
- `suppress`：仍未匹配、但落在某条存活轨迹预测上的候选，不建新轨迹，也不输出。
- `merge`：两条轨迹的预测掩码 IoU ≥ 0.5 时，保留更早出生的一条。
- `age`：匈牙利得分加入轨迹年龄奖励，最多 +0.1，在 IoU 接近时优先分给老轨迹。

## 结果

### 候选检测（验证集 307 帧、8343 个目标，IoU ≥ 0.5）

| 解码器 | 阈值 | 精确率 | 召回率 | F1 |
|---|---|---|---|---|
| 预训练 | 0.65（最优） | 0.492 | 0.367 | 0.421 |
| 微调，iou×obj | 0.55 | 0.543 | 0.763 | 0.635 |
| 微调，iou×obj | 0.65 | 0.778 | 0.542 | 0.639 |

### 跟踪（验证集 10 个序列，各取前 300 帧，共 3000 帧、84233 个 GT 框）

| 配置 | HOTA | DetA | AssA | IDF1 | MOTA | 召回率 | 精确率 | ID 断裂 |
|---|---|---|---|---|---|---|---|---|
| 预训练 | 15.3 | 25.8 | 9.4 | 14.5 | -22.6 | 44.5% | 44.1% | 9593 |
| 预训练 + 全部修复 | 30.2 | 29.2 | 31.5 | 35.2 | 2.1 | 42.7% | 51.7% | 602 |
| 微调 | 23.2 | 35.5 | 15.9 | 21.6 | -5.7 | 76.4% | 54.5% | 18747 |
| 微调 + dedup | 39.3 | 49.6 | 32.1 | 44.8 | 45.6 | 69.9% | 78.2% | 4031 |
| **微调 + 全部修复** | **44.8** | **50.0** | **41.1** | **54.8** | **50.5** | 69.6% | 79.3% | **778** |

原始指标文件在 `experiments/sam21_tiny/results/`。

### 测试集（20 个序列全长，15044 帧、336314 个 GT 框，2026-12-01）

| 方法 | HOTA | DetA | AssA | IDF1 | MOTA | 召回率 | 精确率 | IDSW |
|---|---|---|---|---|---|---|---|---|
| 首帧框提示基线（需首帧 GT 框，all_gt 口径） | 32.1 | 27.4 | **38.5** | 36.0 | -4.0 | 42.9% | 48.0% | **1453** |
| 预训练自动发现 | 16.5 | 28.3 | 11.7 | 13.1 | -26.0 | 48.8% | 43.3% | 36264 |
| **微调 + 全部关联修复（全自动）** | **41.8** | **53.8** | 34.0 | **46.2** | **50.8** | **73.6%** | **77.0%** | 2623 |

全自动的最终配置在 20 个序列中有 18 个 HOTA 超过首帧框提示基线，但 AssA 只在 9 个序列上超过。剩余的 2635 次 ID 断裂中，记忆预测漂移占 32%，轨迹因长时间漏检被删除占 32%，合并时保留了错误的轨迹占 20%。漏检中 82% 是定位不准（候选存在，但与 GT 的框 IoU 在 0.1–0.5 之间）。

## 第二轮改进（2026-12-02 至 12-03，验证集 10 个序列 × 前 300 帧）

以上一轮最终配置为对照组，三项改进各自单独加入做消融，最后再组合复核。三项都用开关控制：

- **框回归头**（`box_head.py`、`train_box_head.py`、`run_discovery.py --box-head`）。定位误差分析显示，定位差的框（与 GT 的 IoU 在 0.1–0.5 之间）没有系统性偏差：宽高比中位数约 1.2，p10 到 p90 为 0.7–1.8，中心偏移两侧对称。所以全局校准无效，需要逐框回归。根源是掩码输出只有 1/4 分辨率（128 × 128），每格约 5 个原图像素，而目标只有约 12 px。
  - 回归头的输入：在 stride 4 和 stride 8 的图像特征上、以及候选自身的掩码 logits 上，以掩码框外扩 2 倍做 RoIAlign（7 × 7），再拼接候选的掩码 token。
  - 输出：相对掩码框的 (dx, dy, log w, log h)，共 1.03M 参数。SAM 全部冻结。
  - 训练：GIoU + 按尺寸归一化的 L1 损失，3000 步，23 分钟，峰值显存 0.8 GB。
  - 作用范围：只修正输出框，掩码和关联逻辑不变。
- **卡尔曼运动模型**（`--fix kf --max-misses 30`）。每条轨迹维护一个匀速卡尔曼滤波，状态为 (cx, cy, w, h, vx, vy)。
  - 漂移抑制：SAM 记忆预测与卡尔曼预测的中心相距超过 2 倍目标尺寸时，这一帧不信任记忆预测。
  - 漏检后重关联：未分配的轨迹和观测再按卡尔曼预测中心做一次匈牙利匹配。门限为 2 倍尺寸，随丢失时间放宽，尺寸比限制在 0.5–2。
  - 放宽删轨：轨迹连续 8 帧未匹配后停止记忆预测，只保留卡尔曼状态，30 帧后才删除。
- **按观测合并**（`--fix merge_obs`）。两条重复轨迹合并时，保留当前帧预测与观测掩码 IoU 更高的那条，而不再一律保留更早出生的那条。

| 配置 | HOTA | DetA | AssA | LocA | IDF1 | MOTA | 召回率 | 精确率 | ID 断裂 |
|---|---|---|---|---|---|---|---|---|---|
| 上一轮最终配置（对照组） | 44.8 | 50.0 | 41.1 | 74.3 | 54.8 | 50.5 | 69.6% | 79.3% | 778 |
| + merge_obs | 45.7 | 50.1 | 42.7 | 74.3 | 55.4 | 50.6 | 69.6% | 79.3% | 745 |
| + kf，删轨放宽到 30 帧 | 50.4 | 49.9 | **51.7** | 74.3 | 64.1 | 50.7 | 69.6% | 79.1% | **494** |
| + 框回归头 | 46.5 | **52.6** | 41.9 | **75.5** | 58.0 | 59.2 | 74.0% | **84.4%** | 922 |
| **三项组合** | **51.4** | 52.5 | 50.9 | **75.5** | **65.7** | **59.4** | **74.1%** | 84.2% | 715 |

组合配置在 10 个序列上的 HOTA 全部高于对照组。指标文件在 `experiments/sam21_tiny/results/val_r2_*`，回归头权重在 `experiments/sam21_tiny/weights/box_head_20261202.pt`。

```powershell
python experiments/sam21_tiny/train_box_head.py --decoder experiments\sam21_tiny\weights\ft512_decoder_20261128.pt --out experiments\sam21_tiny\outputs\boxhead_v1
pwsh -File experiments/sam21_tiny/run_val_round2.ps1 combined --decoder experiments\sam21_tiny\weights\ft512_decoder_20261128.pt --box-head experiments\sam21_tiny\weights\box_head_20261202.pt --fix dedup stage2 suppress merge_obs age kf --max-misses 30
```

## 复现

```powershell
$env:PYTHONPATH = (Resolve-Path '.local-deps\sam21-eval').Path
$env:TQDM_DISABLE = '1'
# 1. 微调（约 26 分钟）
python experiments/sam21_tiny/finetune_decoder.py --out experiments\sam21_tiny\outputs\ft512_v2 --steps 2000
# 2. 候选检测评测
cd experiments/sam21_tiny
python eval_candidates.py --out outputs\cand_eval512\val_candidates.csv --decoder weights\ft512_decoder_20261128.pt
cd ../..
# 3. 验证集跟踪 + TrackEval + ID 断裂归因（基线对照 / 修复消融）
pwsh -File experiments/sam21_tiny/run_val_diag.ps1
pwsh -File experiments/sam21_tiny/run_val_fix.ps1
```

各脚本中的数据路径默认是 `D:\1A_liyue\code\CVPR_spilt_data_sampled_large`，可用 `--data` 修改。`.ps1` 中的 `--decoder` 路径指向 `outputs/ft512_v2/decoder_last.pt`，它与 `weights/ft512_decoder_20261128.pt` 是同一个文件。

## 目录

```
experiments/sam21_tiny/
  run_baseline.py         首帧框提示基线
  run_discovery.py        自动发现 + 记忆关联跟踪（--decoder / --box-head / --fix / --max-misses / --diagnostics）
  finetune_decoder.py     单帧候选分割微调
  box_head.py, train_box_head.py   框回归头及其训练
  eval_candidates.py      候选检测 P/R/F1
  evaluate.py, evaluate_discovery.py   TrackEval 评测
  analyze_id_breaks.py    ID 断裂归因
  duplicate_stats.py      重复轨迹统计
  visualize.py            可视化
  run_*.ps1               批量运行脚本
  weights/                微调后的解码器权重
  results/                指标汇总
```

## 许可

上游 SAM 2 代码遵循 Apache 2.0，见 `LICENSE` 与 `LICENSE_cctorch`。
