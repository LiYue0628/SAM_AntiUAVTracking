# SAM 2.1 Tiny 红外视频跟踪基线

本实验使用 Meta SAM 2.1 Hiera Tiny 预训练权重。在每条测试视频的首帧，以标注框初始化全部可见目标，按原序列顺序向前跟踪。传播期间不补充提示。预测掩码以 logit 大于 0 二值化，外接矩形作为 MOT 预测框。首帧用于初始化，评分从下一帧开始。

采用仓库自带的批处理视频预测器 `sam2_video_predictor_legacy`、BF16 自动混合精度和 512 × 512 推理输入。PNG 按上游的 RGB 缩放及归一化流程按需读取。CUDA 扩展的掩码填孔步骤关闭。预测阈值和参数对所有测试视频固定。

## 复现

在仓库根目录，用具备 CUDA PyTorch、OpenCV、SciPy、Matplotlib 和 SAM 2 依赖的 Python 环境运行。评测使用 TrackEval 1.3.0。若按本机方案用独立目录安装实验依赖，先将该路径加入 `PYTHONPATH`。

```powershell
$env:PYTHONPATH = (Resolve-Path '.local-deps\sam21-eval').Path
$env:TQDM_DISABLE = '1'
$samData = 'D:\1A_liyue\code\CVPR_spilt_data_sampled_large\test'
$samOutput = 'experiments\sam21_tiny\outputs\test512'
python experiments/sam21_tiny/run_baseline.py --data $samData --out "$samOutput/predictions" --image-size 512
python experiments/sam21_tiny/evaluate.py --data $samData --out $samOutput
python experiments/sam21_tiny/visualize.py --data $samData --out $samOutput
```

## 评测输出

- `summary.csv` 与 `per_sequence.csv` 提供原版 TrackEval 指标。主口径 `prompted` 仅纳入首帧给过提示的 GT 轨迹。补充口径 `all_gt` 纳入后续新出现的 GT 轨迹，预测保持一致。MOTA 同时给出 TrackEval 合并结果和各序列等权平均值。
- `per_frame.csv` 与 `strata.csv` 提供诊断统计。每帧以 IoU ≥ 0.5 做一对一分配，优先匹配更多框，再最大化 IoU 总和。匹配后将 GT 框归为同 ID、错 ID 或未匹配。错 ID 框比例和 CLEAR ID 切换次数衡量不同现象。
- 近邻组以某目标最近邻中心距不超过该目标框等效边长的两倍定义。密度以该帧的已提示 GT 目标数划分。背景运动由避开 GT 区域的背景角点光流和 RANSAC 仿射拟合估计，单位为原图像素每采样帧。拟合证据不足时保留为空。分组用于描述关联，背景纹理和序列组成会影响比较。
- `visualizations/` 包含逐序列指标图、分组诊断图和左右对照样例。左侧是已提示轨迹的标注框，右侧是模型预测框，同一 ID 始终使用同一颜色。

## 自动发现与 IoU 关联实验

`run_discovery.py` 在每一帧使用 SAM 2.1 的图像掩码解码器响应固定点网格提示。候选经尺寸、模型预测掩码质量和框 NMS 筛选。尺寸上限用于过滤大块背景区域。SAM 2.1 另从各轨迹的记忆预测当帧掩码，两路共享单帧图像编码。外部逻辑在模型输入分辨率上计算掩码 IoU，使用匈牙利分配，门槛为 0.20。未分配的当前候选建立新 ID。用关联后确认的当前掩码写入轨迹记忆，连续八帧无匹配时删除轨迹。

从首帧起由自动分割候选建立轨迹，推理阶段无需标注。评测使用全标注轨迹，并额外给出从第 2 帧起的结果，便于与先前实验的全标注口径对照。两种推理方法的首帧提示条件有差别。`new_entries.csv` 统计首帧后出现的真值目标何时首次与任一预测框达到 IoU ≥ 0.5。该指标衡量发现，轨迹身份保持仍以 AssA 和 IDF1 衡量。对照视频的标注 ID 与预测轨迹 ID 分别编号。

验证帧的框质量筛选结果在 `outputs/discovery256/val_calibration.csv` 和 `outputs/discovery512/val_calibration.csv`。正式测试以 `outputs/discovery512/predictions/settings.json` 为准。`run_discovery_test.ps1` 使用冻结的网格和掩码质量阈值，顺序运行推理、评分和可视化。已完整写出的序列可以续用。

## 单帧候选分割微调（SAM 2.1 Tiny，512 × 512）

`finetune_decoder.py` 冻结图像编码器（Hiera、FPN、conv_s0/s1），只训练掩码解码器的输出头、上采样、输出 token、双向 Transformer 第 2 层与最终 token→image 注意力，以及点提示嵌入，共 2.61M 参数（解码器总计 4.22M）。监督只用 MOT 框：

- 正样本：框内均匀采样的点提示。三路多掩码输出取框投影 Dice（BoxInst 式）最小的一路回传掩码损失；IoU 头目标为各路掩码外接框与 GT 框的 IoU；目标分数头目标为 1。
- 负样本：与推理网格一致的抖动网格点，剔除落在目标内或其外扩半个框尺寸环带内的点。IoU 头与目标分数头目标为 0，直接对应推理时的质量阈值。

训练：train 31 序列隔帧采样，批 4 帧，AdamW 1e-4，余弦退火，2000 步。RTX 4060 Laptop 独占时 0.86 s/步（解码器前后向 0.78 s），峰值显存 3.0 GB，共 26 分钟，故未降到 256。

微调后的解码器只用于候选检测（`run_discovery.py --decoder`），记忆跟踪仍用预训练解码器。

验证集 10 序列每 25 帧取 1 帧（307 帧，8343 个目标），48 × 48 网格，IoU ≥ 0.5（`outputs/cand_eval512/val_candidates.csv`）：

| 解码器 | 打分 | 阈值 | 精确率 | 召回率 | F1 |
|---|---|---|---|---|---|
| 预训练 | iou | 0.65 | 0.492 | 0.367 | 0.421 |
| 微调 | iou | 0.65 | 0.765 | 0.546 | 0.637 |
| 微调 | iou × sigmoid(obj) | 0.55 | 0.543 | 0.763 | 0.635 |
| 微调 | iou × sigmoid(obj) | 0.65 | 0.778 | 0.542 | 0.639 |

```powershell
python experiments/sam21_tiny/finetune_decoder.py --out experiments\sam21_tiny\outputs\ft512_v2 --steps 2000
cd experiments/sam21_tiny
python eval_candidates.py --out outputs\cand_eval512\val_candidates.csv --decoder outputs\ft512_v2\decoder_last.pt
pwsh -File run_val_diag.ps1   # 验证集跟踪 + 诊断日志 + TrackEval + ID 断裂归因
```

## 验证集 ID 断裂归因

`run_discovery.py --diagnostics` 逐帧记录每条存活轨迹的记忆预测框、目标分数、与各观测的最佳掩码 IoU 和匈牙利分配结果。`analyze_id_breaks.py` 按 IoU ≥ 0.5 逐帧匹配 GT。GT 重新被匹配且预测 ID 改变时记为一次断裂，再按前一条轨迹 A 在断裂帧的状态归因：已删除、预测为空、预测漂移（与 GT 框 IoU < 0.3）、掩码 IoU 未过门限、竞争失败（A 的预测仍在目标上，但观测分给了别的轨迹）。若胜出轨迹 B 的预测也在目标上，则记为重复轨迹。验证集每序列取前 300 帧，共 3000 帧，结果在 `outputs/val_diag_*/`。

| 检测解码器 | HOTA | DetA | AssA | IDF1 | 召回率 | 精确率 | 断裂次数 | 重复轨迹断裂占比 | 被 ≥ 2 条轨迹同时预测的 GT 占比 | 首帧后新建轨迹中与已有轨迹重叠的占比 |
|---|---|---|---|---|---|---|---|---|---|---|
| 预训练（q 0.55） | 15.3 | 25.8 | 9.4 | 14.5 | 44.5% | 44.1% | 9593 | 90.4% | 44.9% | 45.1% |
| 微调（iou×obj 0.55） | 23.2 | 35.5 | 15.9 | 21.6 | 76.4% | 54.5% | 18747 | 91.5% | 76.0% | 67.2% |

主因是重复轨迹：同一目标上同时存活两条以上轨迹，每帧只有一个观测，匈牙利分配在它们之间来回切换。55%–60% 的断裂会切回 A 之前的那个 ID（乒乓）。重复轨迹源于“未分配观测即建新轨迹”：同一小目标的多个候选在框 NMS 0.5 下没有合并，或观测与已有轨迹的掩码 IoU 未过门限。检测召回提高后，候选更多，重复也更多，所以 AssA 提升有限。真正的轨迹删除或漂移类断裂不到 7%。

## 关联修复（`run_discovery.py --fix ...`）

- `dedup`：候选按分数排序，掩码与更高分候选的交集占小者面积（IoMin）≥ 0.5 时丢弃。同一点的三路多掩码输出常彼此嵌套，框 NMS 0.5 去不掉。
- `stage2`：首轮掩码 IoU 门限 0.2 之后，未分配轨迹与未分配观测再按 IoMin ≥ 0.3 或中心距不超过一个目标尺寸做一次匈牙利分配。
- `suppress`：仍未分配、但与任一存活轨迹预测的 IoMin ≥ 0.3 的观测，视为该目标的重复候选，既不建新轨迹也不输出。
- `merge`：两条存活轨迹的预测掩码 IoU ≥ 0.5 时，保留更早出生的轨迹，删除另一条。
- `age`：匈牙利得分加入轨迹年龄奖励，最多 +0.1（按 50 帧饱和），只在 IoU 接近时起作用。

验证集消融（10 序列 × 前 300 帧，`run_val_fix.ps1`）：

| 配置 | HOTA | DetA | AssA | IDF1 | MOTA | 召回率 | 精确率 | 断裂 | 重复轨迹断裂 | 1 帧间隔后找回原 ID |
|---|---|---|---|---|---|---|---|---|---|---|
| 预训练 | 15.3 | 25.8 | 9.4 | 14.5 | -22.6 | 44.5% | 44.1% | 9593 | 8674 | 64% |
| 预训练 + 全部修复 | 30.2 | 29.2 | 31.5 | 35.2 | 2.1 | 42.7% | 51.7% | 602 | 105 | 99% |
| 微调 | 23.2 | 35.5 | 15.9 | 21.6 | -5.7 | 76.4% | 54.5% | 18747 | 17152 | 52% |
| 微调 + dedup | 39.3 | 49.6 | 32.1 | 44.8 | 45.6 | 69.9% | 78.2% | 4031 | 3210 | 85% |
| 微调 + 全部修复 | **44.8** | **50.0** | **41.1** | **54.8** | **50.5** | 69.6% | 79.3% | 778 | 195 | 97% |
