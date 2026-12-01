# ProSD-Occ 论文结果：作者 checkpoint 验证

2026-11-15，RPL arwen（RTX 3080 10 GB），账号 hongen，执行根
`/Midgard/home/hongen/projects/InfraOcc-ProSDOcc/prosd_20261115T015944Z`。
论文：`2608.30657v1.pdf`。完整逐格对比见 `reports/prosdocc/verify/summary.md`
（由 `python3 -m repro.prosdocc.verification_summary` 生成）。

## 范围决定

用户决定：作者训练所需显存远超现有资源时，**只用作者 checkpoint 验证论文结果，不从头训练**。

依据：`memory_profile.py`（job 1251694）在单张 3080 上以作者 FP32 + 原有 `with_cp` 跑真实
前向/反向/AdamW 一步，C/L/M 在 batch 1 和 batch 2 下**全部在前向阶段 OOM**（ProSD head 内，
进程已占 9.3–9.6 GiB / 9.64 GiB）。作者 checkpoint 元数据显示训练用 4×96 GB、每卡 batch 4。
batch 1 + 梯度累积也不等价：`infraocc_progressive_head.py:370` 在 B≤1 时跳过
static_consistency 损失。

因此下面所有数字都是**作者权重的推理结果**，不是本轮训练成绩。

## 结果

汇总报告逐格比较 49 个数值（Table 2/3 汇总列 16、Table 11 9、Table 12 扰动列 24），其中 48 个与论文相差
≤0.02 pp，即两位小数四舍五入一致；Table 2 的逐类 IoU 也已单独核对，同样 ≤0.02 pp。

| 论文表 | 内容 | 最大偏差 (pp) | 作业 |
| --- | --- | --- | --- |
| Table 2 | ProSD-Occ C/L/M，gIoU/All/Dyn/Sta 及 19 个分类 | 0.007 | 1251670–1251672 |
| Table 3 | Plain (C) 78.54 / 50.71 / 23.48 / 71.14 | 0.005 | 1251697 |
| Table 10 | 参数量 57.65 / 30.24 / 87.02 M | 完全一致 | 严格加载审计 |
| Table 11 | mIoUdyn 按 BEV 距离分段 | 0.020 | 由已存预测离线计算 |
| Table 12 | 重锚定下 mIoUdyn，4 模型 × 平移/旋转 × 3 档 | 0.010（除下述一格） | 1251698–1251701、1251702 |

### 唯一的偏差：Table 12 Plain (C)，旋转 +1.2°

测得 **22.60**（22.59996），论文印 **21.60**，正好差 1.00 pp。

- 我们这一格的原生作者 evaluate（mIoU 36.98，gIoU 57.52）与独立重算一致；checkpoint 严格加载
  审计 complete；spec 确认为 `c plain … 0 0 1.2`。同一 checkpoint 另外 6 个重锚定格全部吻合。
- 论文 Figure 12 标注此处差距 +4.48 = 26.08 − 21.60，说明图与表同源，不能独立佐证。
- 与论文值只有个位数字不同，小数部分到第四位都吻合，**很可能是论文表格的笔误**（并传到了
  Figure 12）；无法在不联系作者的情况下确认。若为笔误，该处 ProSD 相对 Plain 的优势应是 +3.48 而非
  +4.48，不改变“ProSD 在所有扰动下更稳健”的结论。

## 复现论文数字需要的约定（从代码和实验中确定）

- **评估集**：val 717 + test 1253 = 1970 帧、75 个场景。C/M 为 1968/1970：有一张 CAM_FRONT
  图像是 0 字节，作者代码跳过这两帧；`recompute.py --valid-indices` 用同一子集重算。
- **Table 11 距离原点**：网格原点 (0,0)，**不是** LiDAR 物理位置 (−20.01, 14.14)。
  `distance_bins.py` 同时输出 grid_center / lidar_top / nearest_unit 三种，只有 grid_center 吻合。
- **Table 12 方向**：平移沿 **+x**，旋转 **+yaw**。在 C 上探测：tx 0.4 → 28.32（吻合），
  ty 0.4 → 27.97（不吻合）；yaw +0.4° → 27.77（吻合），−0.4° → 27.74。
- **Table 12 实现**：作者 `InfraOccEgoFrameReanchoring` 放在 val/test pipeline 第一位；矩阵将新
  坐标映射到旧坐标（新 ego2global = 旧 ego2global @ reanchor）。GT 用作者
  `loading._warp_semantics_by_reanchor` 做 BEV 最近邻回拉；`LidarStageRefinement` 读
  `img_metas['ego_frame_reanchoring']` 变换位置编码。
- **坑**：数据集从 `LoadStaticPrior` 读取 `point_cloud_range` 来回拉 GT；作者配置里没设，
  **GT 会被静默跳过不变换**。`make_config.py` 在加入重锚定时给唯一的 `LoadStaticPrior` 补上该字段，
  `verify_eval.sbatch` 在推理前用 `_get_eval_reanchor_mat()` / `_get_eval_point_cloud_range()` 做
  fail-fast 检查。`recompute.py` 另有独立 numpy 实现的 GT 回拉，与原生评估一致。

## Table 10 推理延迟

论文在单张 RTX 4090 上测量；我们只有 RTX 3080，结果**仅作参考，不可比**。
`latency_profile.py`：batch 1，20 次预热 + 200 次计时，只计 `model(return_loss=False, rescale=True)`，
CUDA 同步，不含数据加载。结果见 `reports/prosdocc/verify/{c,l,m}-prosd-latency.json`、`c-plain-latency.json`。

Job 1251734（COMPLETED），每个模型 200 次计时：

| 模型 | 参数量 测得 / 论文 (M) | 3080 均值 / 中位 / p90 (ms) | 论文 4090 (ms) | 比值 | 峰值显存 (MiB) |
| --- | --- | --- | --- | --- | --- |
| ProSD-Occ (C) | 57.65 / 57.65 | 288.4 / 288.5 / 289.2 | 72.06 | 4.0× | 3836 |
| ProSD-Occ (L) | 30.24 / 30.24 | 268.0 / 267.5 / 271.2 | 109.55 | 2.4× | 3712 |
| ProSD-Occ (M) | 87.02 / 87.02 | 396.2 / 394.4 / 396.9 | 164.42 | 2.4× | 4092 |
| Plain (C) | 57.25 / – | 185.6 / 185.6 / 186.2 | –（论文未列） | – | 2073 |

参数量三项完全一致。延迟只能说明：L/M 在 3080 上约慢 2.4 倍，与两代卡的算力差距量级相符；C 慢 4.0 倍，
明显偏离这一比例。论文只写了“单张 RTX 4090、batch 1”，没有说明计时范围；我们的计时包含
`MMDataParallel` 把输入拷到 GPU 的时间。C 偏离的原因没有做 profile，**未确认**。
加载权重时只有审计已确认的相同确定性 buffer 被报告为 unexpected key，没有缺失 key。

## 代码改动（分支 `repro/prosdocc-rpl`，均未提交）

| 文件 | 作用 |
| --- | --- |
| `tools/infraocc/common.py` | 重锚定矩阵与 GT 回拉改为委托作者实现，保留输入校验 |
| `repro/prosdocc/make_config.py` | `--variant {prosd,plain}`、`--reanchor-translation`、`--reanchor-yaw` |
| `repro/prosdocc/recompute.py` | 重锚定参数 + 独立 GT 回拉 |
| `repro/prosdocc/verify_config_check.py` | CPU 预检：坐标测试 + 4 份配置的 head/pipeline/矩阵/pcr |
| `repro/prosdocc/verify_eval.sbatch` | 单次评估：配置 → 审计 → 预检 → 原生评估 → 重算 |
| `repro/prosdocc/table12_specs.txt`, `table12_array.sbatch` | Table 12 的 22 个评估（`%8` 限流） |
| `repro/prosdocc/distance_bins.py` | Table 11 |
| `repro/prosdocc/latency_profile.py`, `latency.sbatch` | Table 10 延迟 |
| `repro/prosdocc/memory_profile.py`, `memory_profile.sbatch` | 显存探测（范围决定的依据） |
| `repro/prosdocc/verification_summary.py` | 与论文逐格对比，列出 >0.05 pp 的单元格 |
| `repro/prosdocc/export_verify.sbatch`, `export_generated_data.sbatch` | 清理前的 CPU-only 导出与 SHA 清单 |
| `repro/prosdocc/verify_export_download.py` | 本地逐文件校验并生成回执 |
| `repro/prosdocc/cleanup_checkpoint_verification.py`, `.sbatch` | 带防护的清理 |

## 复跑方法

在执行根 `code/` 下（moria 上提交，作业固定在 arwen）：

```sh
sbatch -J psd-v-c-plain repro/prosdocc/verify_eval.sbatch c plain plain projects/ProSDOcc/ckpt_final/c_plain.pth
sbatch repro/prosdocc/table12_array.sbatch
sbatch repro/prosdocc/latency.sbatch
```

下载 `artifacts/verify/` 到本地 `reports/prosdocc/verify/` 后运行
`python3 -m repro.prosdocc.verification_summary`。

## 集群清理（已完成）

用户授权“验证完后清理”。顺序：所有作业结束 → 导出 → 下载 → 逐文件 SHA → 删除 → 独立复查。

- **下载并校验**（本地 `reports/prosdocc/verification_export/`，回执 `verify_download_receipt.json`）：
  - 27 次验证评估的预测（job 1251735 打包）：1.7 GB 压缩，87.08 GB 原始；
  - 集群上生成的数据，即多尺度 GT npz、infos pkl、jsonl 索引（job 1251738）：23238 个文件，515 MB；
  - 运行根镜像（artifacts/logs/code）：856 个文件、4 个符号链接。
  - 压缩包和包内每个成员都与集群端清单一致（流式哈希，不解压落盘）。
- **删除前核对本地原件**：4 个作者 checkpoint 和预训练初始化权重的节点副本与本地 SHA 相同；
  上传清单中的 46467 个数据文件在 `InfraOcc_/data/infraocc` 全部存在且大小一致；
  第一次导出包的本地副本与 export.json 的 SHA 一致。
- **删除**（job 1251739，`cleanup_checkpoint_verification.py`，系统 python）：arwen 上的 `NODE_ROOT`（约 145 GB）、
  `miniforge3/envs/infraocc-prosdocc`、`RUN_ROOT/code`、导出暂存目录。脚本在删除前检查回执哈希、所有权标记、
  导出完整性，以及有没有本项目作业或进程仍在使用这些路径。
- **独立复查**：moria 上 env/code/export_verify 均不存在；arwen 上 `/local_storage/users/hongen/` 为空；
  Home 配额从 73.8 降到 66.2 GiB。同账号另一项目（`tvt_author_accum_20261115_01`，`dd2414` env，job 1251727）未受影响。
- **保留**：`RUN_ROOT/artifacts`、`logs`、`bootstrap.sh`（约 44 MB），内有清理报告
  `artifacts/cleanup_checkpoint_verification.json`。

清理后集群上已无可运行环境；如需再跑，要按 handoff 重新部署。

## 未覆盖 / 限制

- 没有重新训练，无法验证训练流程本身能否达到论文数字。
- C/M 只有 1968/1970 帧（与作者代码行为一致）。
- 延迟硬件与论文不同。
- 论文正文写 8×A100、每卡 batch 2、32 epoch，作者 checkpoint 元数据为 4×RTX PRO 6000、
  每卡 4、36 epoch；作者配置文件与后者一致。
