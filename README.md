# 基于微调 SAM 2.1 Tiny 的红外反无人机多目标跟踪

《大模型原理与技术》课程作业。本项目把视觉基础模型 [SAM 2.1](https://github.com/facebookresearch/sam2) Hiera-Tiny 改造成**全自动的红外小目标多目标跟踪器**：不需要首帧标注，只用框标注微调，训练和推理都在一块 8 GB 的 RTX 4060 Laptop 上完成。

代码基于 Meta SAM 2 官方仓库（上游 commit `2b90b9f`），上游说明保存在 [`README_SAM2.md`](README_SAM2.md)。本项目的代码全部在 [`experiments/sam21_tiny/`](experiments/sam21_tiny/)。

## 主要结果

**测试集**（20 个序列全长，15044 帧，336314 个 GT 框，全部 GT 轨迹参与评分）

| 方法 | 人工标注 | HOTA | DetA | AssA | IDF1 | MOTA | 召回率 | 精确率 | IDSW |
|---|---|---|---|---|---|---|---|---|---|
| 首帧框提示基线 | 首帧 GT 框 | 32.1 | 27.4 | 38.5 | 36.0 | -4.0 | 42.9% | 48.0% | 1453 |
| 预训练自动发现 | 无 | 16.5 | 28.3 | 11.7 | 13.1 | -26.0 | 48.8% | 43.3% | 36264 |
| 第一轮：微调 + 关联修复 | 无 | 41.8 | 53.8 | 34.0 | 46.2 | 50.8 | 73.6% | 77.0% | 2623 |
| **最终配置（在线）** | 无 | **50.8** | **57.3** | **46.4** | **56.9** | **59.5** | **78.5%** | **81.0%** | 1954 |
| 最终配置 + 离线后处理 | 无 | 51.3 | 58.0 | 46.7 | 57.4 | 60.5 | 79.2% | 81.2% | 1183 |

离线后处理会用到未来帧，不能与在线结果直接比较，因此单独成行。第二轮组合没有单独在测试集上评估。

**验证集上每一轮的累计提升**（10 个序列 × 前 300 帧，3000 帧，84233 个 GT 框）

| 阶段 | HOTA | DetA | AssA | IDF1 | MOTA |
|---|---|---|---|---|---|
| 预训练自动发现 | 15.3 | 25.8 | 9.4 | 14.5 | -22.6 |
| + 解码器微调 | 23.2 | 35.5 | 15.9 | 21.6 | -5.7 |
| + 第一轮关联修复 | 44.8 | 50.0 | 41.1 | 54.8 | 50.5 |
| + 第二轮：框回归头、卡尔曼、按观测合并 | 51.4 | 52.5 | 50.9 | 65.7 | 59.4 |
| **+ 第三轮：红外亮点与轨迹引导提示（最终在线配置）** | **53.4** | **53.6** | **54.4** | **67.2** | **60.7** |
| + 离线后处理（可选） | 53.9 | 53.9 | 55.1 | 67.9 | 61.3 |

## 可视化界面与演示

本项目提供了自包含的离线交互式可视化界面，并以测试集密集序列 `MultiUAV-115`（750 帧，平均每帧 30.9 个目标）制作了并排对比演示视频与动图。

![MultiUAV-115 跟踪效果对比演示](assets/demo_MultiUAV-115.gif)

- **完整演示视频（1080p 级清晰度，12 FPS，15 秒）：** [`assets/demo_MultiUAV-115.mp4`](assets/demo_MultiUAV-115.mp4)（左侧为预训练 SAM 2.1 基线，右侧为第三轮最终在线配置，底部同步展示 750 帧的标注目标数与命中数曲线）。
- **交互式可视化界面（单文件离线版，13.6 MiB）：** [`docs/demo/MultiUAV-115.html`](docs/demo/MultiUAV-115.html)，下载后用任意现代浏览器直接打开即可，无需联网或启动后端服务。
  - 若仓库在 Settings → Pages 中开启 `main / docs`，即可直接在线访问：`https://liyue0628.github.io/SAM_AntiUAVTracking/demo/MultiUAV-115.html`。

**交互式界面截图**

![交互式可视化界面截图](assets/viewer_ui.png)

**主要交互功能**

- **三版本结果切换：** 一键在「最终配置（在线）」「第一轮配置」「预训练 SAM 2.1」之间切换对比。
- **播放与逐帧控制：** 支持播放/暂停、5/12/25 FPS 变速、进度条拖动、键盘空格与左右方向键逐帧步进。
- **视图缩放与平移：** 滚轮支持 1×–12× 缩放，拖动平移，双击复位。
- **图层开关与单轨迹聚焦：** 可独立开关跟踪框、ID 编号、最近 30 帧轨迹、GT 标注框和「只标出误检」模式；点击画面中任意目标框可单独高亮该轨迹并查看起止帧与总帧数。
- **同步统计曲线：** 底部曲线展示全序列标注目标数（灰线）与命中数（黄线），点击曲线任意位置即可跳转。

**`MultiUAV-115` 序列三版本定量对比**（750 帧，23212 个 GT 框，全部 GT 轨迹参与评分）

| 方法 | HOTA | DetA | AssA | IDF1 | MOTA | 精确率 | 召回率 | IDSW |
|---|---|---|---|---|---|---|---|---|
| 预训练 SAM 2.1 | 11.9 | 41.4 | 3.5 | 9.5 | 13.6 | 64.6% | 87.6% | 6044 |
| 第一轮配置 | 46.0 | 73.1 | 29.0 | 52.2 | 93.8 | 98.6% | 95.8% | 142 |
| **最终配置（在线）** | **55.5** | **77.0** | **40.2** | **61.7** | **96.7** | **99.6%** | **97.5%** | **87** |

> 说明：`MultiUAV-115` 是目标较密集的典型序列，最终配置在该序列上的 HOTA（55.5）略高于测试集 20 个序列的平均值（50.8），不代表 `2xx` 系列困难序列（29.6–37.6）的表现。

## 方法

```
输入帧 → Hiera-Tiny 编码（冻结）
  ├─ 检测：48×48 网格点 + 128 个红外亮点 + 轨迹预测点 → 微调解码器 → 阈值 / NMS / 去重 → 框回归头
  └─ 跟踪：每条轨迹的 SAM 2 记忆 → 预训练解码器 → 当前帧预测掩码 → 卡尔曼漂移检查
→ 重复轨迹合并 → 掩码 IoU 匈牙利匹配 → 二阶段匹配 → 卡尔曼重关联 → 新生抑制 → 更新记忆 → MOT 结果
```

### 第一轮：解码器微调与关联修复

- **解码器微调**（`finetune_decoder.py`）。冻结图像主干，只训练掩码解码器的 2.61M 参数。数据只有框标注，所以掩码用 BoxInst 式框投影 Dice 监督，IoU 头和目标分数头用框 IoU 与正负样本监督。2000 步，26 分钟，峰值显存 3.0 GB。验证集候选 F1 从 0.42 升到 0.64。
- **检测与跟踪解耦。** 微调后的解码器只用于检测，记忆跟踪仍用预训练解码器。
- **ID 断裂归因**（`analyze_id_breaks.py`）。逐帧诊断日志显示，约 90% 的断裂来自同一目标上的重复轨迹。
- **关联修复**（`--fix dedup stage2 suppress merge age`）。包括候选去重、二阶段匹配、新生抑制、重复轨迹合并和轨迹年龄奖励。

### 第二轮：定位与运动建模

- **框回归头**（`box_head.py`，`--box-head`）。掩码输出只有 1/4 分辨率，目标却只有约 12 像素。回归头用 RoIAlign 提取图像特征和掩码 logits，逐框修正，共 1.03M 参数，SAM 全部冻结。
- **卡尔曼运动模型**（`--fix kf --max-misses 30`）。用于发现记忆预测漂移和漏检后重关联，删轨时限从 8 帧放宽到 30 帧。
- **按观测合并**（`--fix merge_obs`）。重复轨迹合并时，保留与当前观测更吻合的那条。

### 第三轮：提示覆盖

**动机。** 48×48 网格在原图上的间距约为 13.3 × 10.7 像素，比小目标还大。验证集前 300 帧中，21% 的 GT 框内没有任何网格点，小于 8 像素的目标只有 42% 被覆盖。

- **红外亮点提示**（`--prompts spots --spot-k 128`）。用白顶帽变换（原图减去形态学开运算）突出小亮斑，取响应最强的至多 128 个局部极大值作为点提示。在验证集抽样帧上，GT 框的提示点覆盖率从 78.5% 升到 98.3%，提示点只多约 5.6%。
- **轨迹引导提示**（`--prompts tracks`）。在每条轨迹的卡尔曼预测中心放一个点提示，让已有轨迹的目标始终被提示到。
- **离线后处理**（`postprocess_tracks.py`，可选）。线性补全不超过 8 帧的间隔，删除观测少于 20 帧的轨迹。

## 第三轮消融（验证集，每项单独加在第二轮组合上）

| 配置 | HOTA | DetA | AssA | IDF1 | MOTA | IDSW | ID 断裂 | 结论 |
|---|---|---|---|---|---|---|---|---|
| 第二轮组合（对照） | 51.4 | 52.5 | 50.9 | 65.7 | 59.4 | 623 | 715 | |
| 亮点提示 | 53.3 | 53.5 | 54.4 | 66.9 | 60.5 | 598 | 704 | 保留 |
| 轨迹引导提示 | 53.0 | 53.6 | 53.6 | 66.2 | 60.6 | 560 | 654 | 保留 |
| 低分候选二次关联（`low`，0.35） | 50.9 | 52.0 | 50.4 | 64.5 | 56.8 | 720 | 893 | 未采用 |
| 运动感知关联代价（`motion`） | 51.4 | 52.5 | 50.9 | 65.8 | 59.5 | 590 | 690 | 未采用 |
| **亮点 + 轨迹引导（最终）** | **53.4** | **53.6** | **54.4** | **67.2** | **60.7** | 602 | 694 | 采用 |

- 两种提示叠加只比单用亮点提示高 0.06 HOTA，选它是因为更稳定：10 个序列中 9 个上升，单用亮点为 7 个，单用轨迹引导为 6 个。
- 提升集中在少数序列：MultiUAV-108 上升 7.1，MultiUAV-189 上升 5.6，其余 8 个序列平均上升 0.4。
- 低分二次关联减少了 1695 个漏检，却多出 3795 个误检。
- “没有候选”的漏检从 8144 降到 7197，定位不准的漏检仍约 1.2 万个，是目前最大的误差来源。

前两轮的完整消融见 [`experiments/sam21_tiny/README.md`](experiments/sam21_tiny/README.md) 和 `results/`。

## 环境与数据

- **硬件：** RTX 4060 Laptop GPU（8 GB）。最终配置推理峰值显存约 1.4 GB，验证集平均 0.70 FPS，不满足实时要求。
- **软件：** Windows 11，Python 3.12，PyTorch 2.8 + CUDA 12.6，TrackEval 1.3.0。运行前需把装有 TrackEval 和 iopath 的目录加入 `PYTHONPATH`。
- **基础权重：** `checkpoints/sam2.1_hiera_tiny.pt`，用 `checkpoints/download_ckpts.sh` 下载，不随仓库上传。
- **本项目权重：** 随仓库提供，在 `experiments/sam21_tiny/weights/`。
- **数据：** 红外多无人机 MOT 数据，train 31 / val 10 / test 20 个序列，图像 640 × 512。目录结构为 `<split>/TrainFrames/<seq>/*.png` 与 `<split>/TrainLabels/<seq>.txt`。数据不随仓库上传。

## 复现

`.ps1` 脚本中的 Python 和数据路径是本机路径，使用前需要修改。

```powershell
$env:PYTHONPATH = (Resolve-Path '.local-deps\sam21-eval').Path
$env:TQDM_DISABLE = '1'

# 1. 训练（可跳过，仓库已带权重）
python experiments/sam21_tiny/finetune_decoder.py --out experiments\sam21_tiny\outputs\ft512_v2 --steps 2000
python experiments/sam21_tiny/train_box_head.py --decoder experiments\sam21_tiny\weights\ft512_decoder_20261128.pt --out experiments\sam21_tiny\outputs\boxhead_v1

# 2. 最终配置推理
python experiments/sam21_tiny/run_discovery.py --data <数据目录> --out <输出目录>\predictions `
  --grid 48 --quality 0.55 --score iou_obj `
  --decoder experiments\sam21_tiny\weights\ft512_decoder_20261128.pt `
  --box-head experiments\sam21_tiny\weights\box_head_20261202.pt `
  --fix dedup stage2 suppress merge_obs age kf --max-misses 30 `
  --prompts spots tracks --spot-k 128

# 3. 评测
python experiments/sam21_tiny/evaluate_discovery.py --data <数据目录> --out <输出目录>

# 4. 可选：离线后处理后再评测
python experiments/sam21_tiny/postprocess_tracks.py --pred <输出目录>\predictions --out <离线目录>\predictions --max-gap 8 --min-length 20
python experiments/sam21_tiny/evaluate_discovery.py --data <数据目录> --out <离线目录>

# 5. 生成交互式可视化界面与对比演示视频 / 动图
python experiments/sam21_tiny/build_viewer.py --data <数据目录> --sequence MultiUAV-115 `
  --pred "最终配置（在线）=<最终输出>\predictions" `
  --pred "第一轮配置=<第一轮输出>\predictions" `
  --pred "预训练 SAM 2.1=<基线输出>\predictions" `
  --out docs/demo/MultiUAV-115.html
python experiments/sam21_tiny/make_demo_video.py --html docs/demo/MultiUAV-115.html `
  --mp4 assets/demo_MultiUAV-115.mp4 --gif assets/demo_MultiUAV-115.gif
```

- 测试集一键运行：`run_test_round3.ps1`。
- 第三轮消融：`run_r3_candidates.ps1`、`run_r3_queue.ps1`、`run_r3_combined.ps1`。
- 全部改进都由命令行开关控制，不加开关时与原始基线行为一致。

## 目录

```
experiments/sam21_tiny/
  run_baseline.py                      首帧框提示基线
  run_discovery.py                     自动发现 + 记忆关联跟踪（主程序）
  finetune_decoder.py                  解码器微调
  box_head.py, train_box_head.py       框回归头及其训练
  postprocess_tracks.py                离线插值与短轨迹过滤
  eval_candidates.py                   单帧候选 P/R/F1
  evaluate.py, evaluate_discovery.py   TrackEval 评测
  analyze_id_breaks.py                 ID 断裂与漏检归因
  duplicate_stats.py                   重复轨迹统计
  visualize.py                         静态图表与对照样例
  build_viewer.py, viewer_template.html  生成可播放的单文件网页演示
  make_demo_video.py                   从网页演示导出并排对比视频与 GIF
  weights/                             微调解码器与框回归头权重
  results/                             各次实验的指标汇总

docs/demo/MultiUAV-115.html            自包含离线交互式可视化界面（750 帧）
assets/demo_MultiUAV-115.{gif,mp4}     MultiUAV-115 并排对比演示动图与视频
assets/viewer_ui.png                   交互式可视化界面截图
```

## 版本记录

| 日期 | 内容 |
|---|---|
| 2026-11-26 之前 | 首帧框提示与自动发现两条基线 |
| 2026-11-28 | 解码器微调、ID 断裂归因、第一轮关联修复 |
| 2026-12-01 | 第一轮配置的测试集评估：HOTA 41.8 |
| 2026-12-03 | 第二轮：框回归头、卡尔曼、按观测合并，验证集 HOTA 51.4 |
| 2026-12-15 | 第三轮：亮点提示、轨迹引导提示、离线后处理，验证集 HOTA 53.4（离线 53.9） |
| 2026-12-16 | 最终配置的测试集评估：HOTA 50.8（离线 51.3） |
| 2026-12-28 | 上传交互式可视化界面（`docs/demo/MultiUAV-115.html`），制作演示视频与动图并展示于 README |

## 局限

- 第二轮的改进方向参考了第一轮在测试集上的误差分析，所以测试集并非完全独立。第三轮的方案和参数只依据验证集确定。
- 验证集只用了每个序列的前 300 帧，多数参数只试了一组。离线后处理参数在同一验证集上扫描了约 30 组，验证集数值可能偏乐观。
- 速度约 0.7 FPS，只适合离线分析。

## 许可

上游 SAM 2 代码遵循 Apache 2.0，见 `LICENSE` 与 `LICENSE_cctorch`。
