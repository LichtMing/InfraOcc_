# 可选的后续显存方案：尚未启用

更新：用户进一步要求尽可能保持作者配置。当前优先考虑 **4×4、原精度、原 CP** 的
内存存储优化。以下 8×2 是此前的草案，不能据此自动开始新试跑。
新的取舍评估与推荐顺序见 MEMORY_TRADEOFFS.md。

相机 C 在 4×4 FP32、4×4 AMP+checkpointing、8×2 AMP+checkpointing 均 OOM，
已按原计划停止，不将作者 checkpoint 推理成绩当成本次训练成绩。
8×2 的具体失败点是作者 `static_suppression` 对完整 3D 特征生成抑制后特征时
额外申请 1000MiB。当前 RPL 没有可用的 24GB/32GB GPU 节点。

可选：在相同 8×2、global batch 16、所有模型层/损失/网格与已有 AMP/checkpointing
不变的前提下，只在原生 forward_train 周围使用 PyTorch
`torch.autograd.graph.save_on_cpu(pin_memory=True)`，把反向所需激活暂存主机内存。
反向时由 PyTorch 恢复到 GPU。实现草稿为 cpu_offload_proposal.py，未被入口或配置引用，
当前提交的任何实验都没有启用。

这会增加主机 RAM、PCIe 传输与训练耗时；并不能保证通过。若获准，先验证
原/适配类参数键一致、实际有限前后向及 100 次真实 DDP 更新，同时测主机与 GPU 峰值。
只有通过才按原 36 epoch 开始长训练，明确标注运行时差异；仍不能运行就停止该轨。
