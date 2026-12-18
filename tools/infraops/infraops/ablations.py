"""V9 ablation intent, not an MMDetection3D config or a training entry point.

All switches are deltas to the verified author config. Keep its stereo depth
path, split, seed, budget and evaluation masks fixed. "history" adds a causal
Retrieve path over three pre-completion frames. "shape_infer" adds Infer,
using current context only when history is off. Keep is always available.
Use the same candidate support and protect current returns in all residual
branches. "free_guard" additionally excludes ray-confirmed free space.
Future observations belong only to revisit_train labels, never model inputs.
"""

import re


_FLAGS = (
    "raw_bypass", "spatial_fusion", "shape_infer", "history", "motion_align",
    "quality_gate", "part_match", "hit_required", "free_guard", "revisit_train",
)

# (id, parent, one added switch, scientific contrast)
_STEPS = (
    ("baseline", None, None, "作者融合基线。先核对原配置的 Raw Bypass 关闭。"),
    ("raw_only", "baseline", "raw_bypass", "单独恢复原始旁路，后续分支不继承。"),
    ("fusion_only", "baseline", "spatial_fusion", "只调整空间相关的模态相对权重。"),
    ("infer_only", "baseline", "shape_infer", "只用当前体素上下文做多尺度形状推断。"),
    ("history_only", "baseline", "history", "在相同坐标读取过去三帧，单独测量历史价值。"),
    ("aligned", "history_only", "motion_align", "只增加预测运动对齐，推理禁用真值轨迹。"),
    ("aligned_infer", "aligned", "shape_infer", "在对齐检索上增加形状推断，与单帧推断交叉比较。"),
    ("spatial_infer", "infer_only", "spatial_fusion", "在单帧推断上加入空间相对融合。"),
    ("spatial_infer_q", "spatial_infer", "quality_gate", "以绝对观测支持 Q 调节单帧补全。"),
    ("joint", "aligned_infer", "spatial_fusion", "在时序检索与推断上引入空间相对融合。"),
    ("joint_q", "joint", "quality_gate", "单独测量 Q 对时序补全的调节作用。"),
    ("matched", "joint_q", "part_match", "限制直接检索来自预测的同实例同部位。"),
    ("hit_only", "joint_q", "hit_required", "限制直接检索来自历史实测命中，暂不要求部位匹配。"),
    ("matched_hit", "matched", "hit_required", "直接检索同时要求部位匹配和历史命中。"),
    ("guarded", "matched_hit", "free_guard", "禁止向当前射线已确认空闲处写入补全残差。"),
    ("full", "guarded", "revisit_train", "只增加训练期重见偏好监督，推理接口与 guarded 相同。"),
)

_REQUIRES = {
    "motion_align": ("history",),
    "part_match": ("motion_align",),
    "hit_required": ("history",),
    "revisit_train": ("shape_infer", "part_match", "hit_required", "free_guard"),
}


def _check_flags(name: str, flags: dict) -> None:
    if not isinstance(flags, dict) or set(flags) != set(_FLAGS):
        raise ValueError(f"{name}: expected exactly {', '.join(_FLAGS)}")
    if any(type(value) is not bool for value in flags.values()):
        raise ValueError(f"{name}: all switches must be boolean")
    if flags["raw_bypass"] and sum(flags.values()) != 1:
        raise ValueError(f"{name}: raw_bypass is an isolated control in this study")
    for switch, prerequisites in _REQUIRES.items():
        for required in prerequisites:
            if flags[switch] and not flags[required]:
                raise ValueError(f"{name}: {switch} requires {required}")
    if not (flags["shape_infer"] or flags["history"]):
        if flags["quality_gate"] or flags["free_guard"]:
            raise ValueError(f"{name}: quality_gate and free_guard need a residual branch")


def validate(rows: list[dict]) -> None:
    """Validate a matrix or custom subset with ancestors first and one delta per edge."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a non-empty list of ablations")
    by_id = {}
    seen = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not {"id", "parent", "changes", "flags", "purpose"} <= row.keys():
            raise ValueError(f"row {index}: missing ablation fields")
        name, parent, flags = row["id"], row["parent"], row["flags"]
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in by_id:
            raise ValueError(f"row {index}: invalid or duplicate id")
        if not isinstance(row["purpose"], str) or not row["purpose"].strip():
            raise ValueError(f"{name}: missing purpose")
        _check_flags(name, flags)
        if index == 0:
            if name != "baseline" or parent is not None or any(flags.values()) or row["changes"] != []:
                raise ValueError("first row must be the unchanged author baseline")
        else:
            if not isinstance(parent, str) or parent not in by_id:
                raise ValueError(f"{name}: parent must be an earlier row")
            delta = [key for key in _FLAGS if flags[key] != by_id[parent][key]]
            if len(delta) != 1 or row["changes"] != delta:
                raise ValueError(f"{name}: expected one accurately declared change, got {delta}")
        signature = tuple(flags[key] for key in _FLAGS)
        if signature in seen:
            raise ValueError(f"{name}: duplicate switch combination")
        seen.add(signature)
        by_id[name] = flags


def plan() -> list[dict]:
    """Return fresh JSON-serializable rows. No file I/O, commands or model imports."""
    rows = []
    by_id = {}
    for name, parent, switch, purpose in _STEPS:
        flags = dict.fromkeys(_FLAGS, False) if parent is None else by_id[parent].copy()
        if switch:
            flags[switch] = True
        rows.append({
            "id": name, "parent": parent, "changes": [switch] if switch else [],
            "flags": flags, "purpose": purpose,
        })
        by_id[name] = flags
    validate(rows)
    return rows
