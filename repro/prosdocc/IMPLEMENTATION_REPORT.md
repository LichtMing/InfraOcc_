# ProSD-Occ：RPL 部署与补齐报告

更新于 2026-11-15。实时状态以 `reports/prosdocc/controller.json` 和 Slurm 日志为准。

## 作者代码与补齐边界

最新已 fetch 的 `origin/main`、`infraocc-official/main` 均为
`41b5e90b18980cf0b26dc7d8e3598aeaea230af5`。独立分支 `repro/prosdocc-rpl`、
工作树 `InfraOcc_prosdocc_rpl` 基于此提交。保留原 `InfraOcc_` 工作树及汇报文件。

直接使用最新作者补充的 `occflow_utils.py`、元数据转换、多尺度标签生成和安装方案。
`projects/ProSDOcc` 的 43 个 Python 文件及四个配置来自用户补充目录，模型源码和配置
原样保存；没有减少通道、stage、网格或损失。发布配置的 raw bypass 关闭、static prior
关闭等设置按代码保留，其与论文文字的对应关系仍需作者确认。

| 缺失或不兼容之处 | 补齐方式 | 对模型计算的影响 |
| --- | --- | --- |
| `tools/infraocc/common.py` 不存在，插件导入依赖其中两函数 | 重建参考坐标变换与语义网格重采样；恒等、平移、90°旋转/逆变换、非法矩阵四项测试通过 | 主配置未启用 reanchoring，不进入该分支 |
| 插件未导出 occupancy 数据集；基库又注册同名类 | `entry.py` 只移除基库冲突注册，显式导入作者数据集与已有 LiDAR 编码器，并断言来源 | 确保使用作者实现 |
| MMCV 1.7 的 scatter 传整数设备号，PyTorch 2.7 要求 torch.device | `compat.py` 在此传输接口转换类型 | 不修改网络或损失 |
| MMCV DDP 验证入口访问 PyTorch 已删除的 replicated-tensor 属性 | 保留 DataContainer scatter 后调用当前 PyTorch 的原生 DDP forward；CPU 小模型实际验证前向/反向 | 不修改网络或损失 |
| 旧 C checkpoint 保存了新代码标记 nonpersistent 的固定 buffer | 逐项验证为已声明 buffer、形状与值完全相同，再移除；其他 tensor 严格加载 | 不忽略参数缺失或形状错误 |
| PKL 和多尺度监督未提供 | 用最新作者工具从已有 InfraOcc 生成 | 无算法重写 |
| 原始图像有空文件 | 有效索引包装器保留原始 metadata，不改变 stereo 历史帧选择 | C/M 评估覆盖率有变化 |
| 缺少集群续训/回收工具 | 独立 hook、Slurm 控制器、校验后下载与清理脚本 | 调度和监控适配 |

## 数据与评估

- 只上传已有 InfraOcc：**46,467 文件、53,862,625,686 字节**。作业 1251658
  对全部目标文件 SHA-256 核验通过。没有下载其他数据集。
- 作者 converter 生成训练 **5772 帧 / 215 scene**，评估 **1970 帧 / 75 scene**，
  token 和 scene 均不交叉。这与此前基线的 1253 帧协议不同，不能直接混作同一测试集。
- C/M 使用四路图像，输入 **256×704**；`num_adj=0` 但 stereo 分支仍读取前一帧。
  一个零字节图像影响当前与下一帧，故 C/M 有效评估 **1968/1970**，L **1970/1970**。
  不伪造图像，也不先删帧而改变前帧引用。
- C 为相机预测并保留原生 LiDAR 深度监督；L 为单 sweep LiDAR；M 为相机 + LiDAR。
  `NuScenesDatasetOccupancy` 是继承类名，本次不使用 nuScenes 数据。
- 范围 `[-64,-64,-4.8,64,64,1.6]`。初始 3D 特征 **160×160×8 / 0.8m**，
  最终监督与预测 **320×320×16 / 0.4m**，18 类，free=17。
- 作者全网格指标不额外加可见性 mask；语义均值排除 free、construction_vehicle、
  trailer、other_flat，动态 6 类、有效静态 8 类。gIoU 为非空二分类 IoU。
- `recompute.py` 独立聚合 18×18 混淆矩阵，核验完整形状、标签范围与帧覆盖。
  原生作者评估和独立聚合的指标均保存，不用论文值代替测量。

## 环境与初始化

环境在工作区之外：`/Midgard/home/hongen/miniforge3/envs/infraocc-prosdocc`。
采用 checkpoint 记录的 torch **2.7.1+cu128**、torchvision **0.22.1**、
MMCV **1.7.0**、mmdet **2.28.2**、mmseg **0.30.0**、mmcls **0.25.0**、
spconv-cu124 **2.3.8**。完整插件/CUDA 算子导入和 pip check 已在计算节点通过。

兼容性差异：Python 遵循作者 `3.9` 约束（其 3.9.25 不在当前 conda-forge）；
NumPy 改为 **1.26.4**，因为 2.0.2 与 Matplotlib 3.5.3 实测 ABI 不兼容；
Numba **0.60.0**、networkx **2.8.8**、setuptools **59.5.0**。
用户环境内安装 CUDA **12.8**、GCC/G++ **12.4**；MMCV 编译选项 C++14 改 C++17，
并加入环境内 CUDA include 路径。没有改系统驱动、CUDA、Python 或他人环境。
实际 Python 补丁版本和完整依赖随结果导出。

C/M 保留作者 ResNet-50 ImageNet 初始化与同名 BEVDet stereo 前端权重。
后者来自 STCOcc README 公开链接，SHA-256 为
`d100a56664725024c4f43295fef2cdd054c6fc62c30bed783aea293774058a5e`。
backbone **159/159**、neck **6/6**、view transformer **72/72** 个参数键与形状覆盖通过。
作者未公开原文件哈希，不能证明同名文件与其本地文件逐字节一致。
新的 3D 编码与占据模块按配置初始化；最终 ProSD checkpoint 只用于单独的作者权重评估。

原生 Python 在线下载 ResNet-50 一度停住、未产生训练更新；取消该试跑后，将同一份
`resnet50-0676ba61.pth` 预缓存并上传节点 TORCH_HOME。完整 SHA-256 为
`0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a`，
节点与本地一致；未更换初始化权重。出处与字节数记录在 initialization_source.json。

## 训练、续训与结果回收

- C → L → M，每轨 **36 epoch**；AdamW，lr **1e-4**、weight_decay **1e-2**，
  按 iteration 余弦衰减、min_lr_ratio **1e-5**，梯度裁剪范数 **5**，seed **0**。
  参数核验：C **57,645,178**，L **30,243,588**，M **87,024,846**。
- arwen 为 **10GB RTX 3080**。先测作者 **4卡×batch4 FP32**；只有 CUDA OOM 才尝试
  **4×4 AMP + checkpointing**，再尝试已批准的 **8×2 AMP + checkpointing**。
  global batch 始终 **16**；所有方案均不删损失、降网格或裁剪网络。仍 OOM 则停止该轨。
- 先用作者 checkpoint 评估；与主表参考值最大偏差超过 **1pp** 时停止调查，暂不长训。
  每个可行训练方案需完成 **100 次真实 AdamW 更新**、有限 loss、参数变化和 DDP 一致性。
  AMP overflow 跳步不算更新，最多 500 iteration。
- 作者每两轮验证/保存；另存每轮完整模型、优化器、各 rank RNG、epoch/iter 和指纹。
  首轮后主动交接给续训任务；最多 8 个 **47h** 分段。同 world size、配置和源码指纹
  才恢复。首轮真实交接完成前不能宣称续训已验证。
- RNG/优化器恢复不代表跨进程逐位相同：原生 dataloader worker 与 CUDA 非确定性仍在。
  AMP/checkpointing 会明确标注，8×2 也会影响 BN，不能称为与作者 4×4 FP32 完全等价。
- `controller.py` 持久记录作业 ID，按 Slurm 状态推进；未知错误停止保留现场。
  `finalize.py` 等所有轨终止后 CPU 打包 checkpoint、预测、元数据、配置、日志与环境锁；
  下载后先验归档 SHA、再验逐文件 SHA、再以本地原始 GT 复算混淆矩阵。全部通过后，
  仅清理本次 run 的节点副本与专用环境，保留少量共享审计记录，不碰其他项目。
  若有轨因显存不足停止，仍下载校验诊断结果，但不把它视为训练完成，暂保留准备好的
  数据和环境，供后续恢复；不在训练目标尚未达到时销毁耗时构建的运行条件。

环境准备、作者权重评估、百步试跑、正式 36 轮训练分别报告。最终训练结果以正式
checkpoint 的独立评估为准，不将作者 checkpoint 成绩当作本次训练成绩。
