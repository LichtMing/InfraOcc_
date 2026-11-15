# 显存方案评估：优先保持作者训练方案

2026-11-15。此文件为评估，不授权或启用新的训练方案。
用户最新要求：尽可能保持作者训练配置。主实验因此优先保留 **4 GPU × batch 4**、
作者原始精度设置、原有 with_cp 配置、全部损失、初始化、36 epoch 和调度规则。
CPU 激活卸载尚未启用。8×2 是此前批准的容量试跑，不能视为与 4×4 严格等价。

## 已证实的结果

三个作者 checkpoint 的推理与独立指标复算通过，主指标与参考值最大差异约 0.0065pp。
三个模型在以下九次训练准入中均 OOM，均未通过 100 次真实更新门槛；没有提交正式 36 轮训练。

| 模态 | 4×4 FP32 | 4×4 AMP+已有字段的额外 CP | 8×2 AMP+已有字段的额外 CP |
| --- | --- | --- | --- |
| C | 1251681 / OOM | 1251682 / OOM | 1251683 / OOM |
| L | 1251684 / OOM | 1251685 / OOM | 1251686 / OOM |
| M | 1251687 / OOM | 1251688 / OOM | 1251689 / OOM |

原始日志位于本次 run 的 logs，控制器为 reports/prosdocc/controller.json。
原生网络源码未改。模型参数量 C/L/M 为 57,645,178 / 30,243,588 / 87,024,846。

arwen 为 10GB RTX 3080，Slurm 当前可用节点主要是 10GB 3080、11GB 2080Ti，
另有旧 TitanXp。没有发现可直接采用的 24GB/32GB 节点。
arwen 主机有 503GiB RAM、双路 EPYC 7413、48 CPU，但作业只能使用实际申请的 RAM，
不能把节点空闲内存都视为作业额度。GPU 拓扑读取未成功，未测 PCIe 有效带宽。

## 为什么普通 DDP 增卡仍然 OOM

DDP 复制模型，不把各卡显存合成一个池。本次主要瓶颈在大体积 3D 激活：

- C 的 8×2 在 static_suppression 生成 suppressed_feats 时申请 1000MiB 失败。
  `2×80×320×320×16×4 bytes = 1000MiB`，与完整 FP32 特征的大小一致。
- L 的 8×2 在动态分支的 BatchNorm 申请 400MiB 时失败。
- C/L/M 的 FP32 权重分别仅约 0.215 / 0.113 / 0.324GiB。
  全部 FP32 参数、梯度与 Adam 两个动量总量，理论上约 0.86 / 0.45 / 1.30GiB，
  且本次 OOM 发生在第一次 optimizer.step 之前，Adam 动量尚未建立。
  因此单纯优化/分片 Adam 状态不是优先解决办法。
- 首卡日志还记录了其他 rank 各约 216MiB 的 CUDA 上下文。应检查初始化前的设备绑定；
  八卡时首卡相关额外占用可达约 1.48GiB。但其余卡也 OOM，此项不能单独保证成功。

## CPU 激活卸载的 trade-off

PyTorch save_on_cpu 把 autograd 保存的张量放到 CPU，反向需要时复制回 GPU；
保持原 dtype 的传输原则上不改变层、损失或 batch。这比改成 batch=1 更符合当前目标。
[PyTorch 2.7 autograd](https://docs.pytorch.org/docs/2.7/autograd.html#torch.autograd.graph.save_on_cpu)

代价与限制：

1. 增加 CPU RAM 与 PCIe 传输。pin_memory 可帮助异步回传，但大量 pinned RAM 会有
   系统代价；必须按四个 rank 的合计峰值申请 RAM，不能只看 rank 0。
2. 不能据此保证只慢 20%、慢两倍或能在一天训练完。若每个 rank 每步搬运 S 字节、
   P 个 rank，则双向传输量量级为 2PS；实际新增耗时取决于有效带宽、NUMA、
   同时进行的 GLOO 通信及可重叠比例，需要实测。
3. 只影响 autograd 保存的张量，不能消除当前算子的必要工作空间、活跃输出，
   也不会自动释放普通 Python 字典仍持有的 GPU 张量。因此并非一行包装就保证不 OOM。
4. 当前代码还使用非重入 checkpoint。该机制与 save_on_cpu 都涉及 saved-tensor hooks；
   嵌套时仅最内层 hooks 生效，不能假定两种收益简单叠加，需检查实际保存位置。
5. 全量卸载可能复制很多本来无需搬运的小张量/参数。优先只卸载显存热点，保留原 dtype，
   不做额外压缩、detach 或截断梯度。

依据：[pinned memory 与 CUDA 内存](https://docs.pytorch.org/docs/2.7/notes/cuda.html#use-pinned-memory-buffers)、
[saved-tensor hooks](https://docs.pytorch.org/docs/2.7/autograd.html#torch.autograd.graph.saved_tensors_hooks)。

## 其他方案的优先级

| 方案 | 与作者方案的关系 | 代价与优先级 |
| --- | --- | --- |
| 减少 allocator 碎片、检查 rank 绑定 | 不改变层、损失、batch 或 dtype | 优先；expandable_segments 值得有界验证，但无法消除真实活跃内存需求 |
| 不收集关闭可视化时的诊断特征 | 不影响训练目标，需证明没有损失依赖这些字段 | 优先；当前 SAVED_INTERVALS=0 仍建立 feature_payload，detach 不代表释放显存 |
| 选择性 CPU 激活卸载，保持 4×4 原精度/原 CP | 主要改变内存存储位置 | 在现有硬件上优先的第二阶段方案；先测真实前后向和速度 |
| 扩大 checkpoint 覆盖范围 | 层不减少，但增加重算；包含 BN 时需检查 running stats | 后备；当前适配只打开配置中已有 with_cp 字段，并未覆盖所有可支持模块 |
| 局部 AMP dtype 修正 | 不改结构，但改变精度策略 | 后备；对追求原 FP32 主结果，应先审计而非直接强制半精度 |
| batch=1 + 梯度累积 | 会跳过原生静态一致性损失，且改变 BN 和采样组织 | 不作为主复现方案 |
| FSDP / ZeRO | 可分片状态，但需大量框架与断点适配 | 当前 activation 才是主要瓶颈，优先级低 |
| 换 24GB/32GB 级别 GPU | 最容易保留原生执行配置 | 有资源时首选；是否足够仍要实测，不预先保证显存下限 |

allocator 依据：[PyTorch expandable_segments](https://docs.pytorch.org/docs/2.7/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf)。
ZeRO 依据：[PyTorch distributed optimizers](https://docs.pytorch.org/docs/2.7/distributed.optim.html#torch.distributed.optim.ZeroRedundancyOptimizer)。

### 两个代码级限制

**batch=1 不是等价替代。** infraocc_progressive_head.py:370 明确在 B≤1 时返回 None，
不产生 static_consistency。即使梯度累计到 global batch 16，也不会把这个损失恢复。
4×4 改为 8×2 时，这个按每卡 batch 构造的共识损失也改变了分组和统计，除 BN 外还存在这一差异。

**AMP 不代表所有大张量都是 FP16。** 静态置信度经过 softmax，抑制门与 voxel_feats
相乘时可能发生 FP32 类型提升；1000MiB 的日志与此一致，这是代码与大小推断，尚未做逐层 dtype 实测。
不能盲目把 softmax/CE 等稳定性关键路径全改成 FP16。
[PyTorch AMP 类型规则](https://docs.pytorch.org/docs/2.7/amp.html#cuda-op-specific-behavior)

当前 feature_payload 会保存 camera/points/fused、stage decoder/refined features 与最终体素特征的
detach 引用；这些字段在训练中主要供可视化使用，但即使关闭保存仍会收集。
这说明存在应审计的存活张量，尚不能声称一定能省出多少 GiB。

## 建议下一阶段的验证顺序

1. 回到作者 4×4、原精度与原 CP。先记录首个前向/反向的内存快照和关键 dtype，
   检查 allocator 碎片、设备绑定和仅用于诊断的引用；不改变任何损失或网络宽度。
2. 若仍不足，只对定位出的高占用反向激活使用 CPU 卸载，维持每卡 batch 4 与原 dtype。
   原生权重加载、全部损失键、可比样本的输出/梯度和 BN 运行状态都要核验。
3. 单步通过后再完成 100 次真实 optimizer 更新，测四 rank 的 GPU/RAM 峰值及每步耗时，
   再决定是否提交 36 epoch。当前没有这样的实测，不能给出训练 ETA。

本文件没有启动上述新方案。原计划的九次 GPU-only 准入已停止；已准备的输入与环境保留待恢复。
公开数据的两帧相机有效性、初始化文件缺少作者原始哈希等限制仍需在报告中说明，
不能仅因运行配置接近就预先声称完成严格论文复现。
