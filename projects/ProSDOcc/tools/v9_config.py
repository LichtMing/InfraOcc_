"""Materialize one opt-in M experiment config. No framework imports or launches."""
import argparse
from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from pprint import pformat
import runpy

ROOT = Path(__file__).resolve().parents[3]
AUTHOR = ROOT / "projects/ProSDOcc/configs/infraocc_m_4x4_36e_prosd.py"
AUTHOR_SHA256 = "12168f926ec8e604e037b771dea23b31addcf558b7e2964779bb7b3735d8dbc7"


def designs():
    path = ROOT / "tools/infraops/infraops/ablations.py"
    spec = importlib.util.spec_from_file_location("_infraocc_studies", path)
    studies = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(studies)
    return {r["id"]: r["flags"] for r in studies.plan()}


GEOMETRY_CONTROLS = ("author", "camera", "bounds", "both")


def build(name, manifest, digest, partition="val", geometry_control="author"):
    if geometry_control not in GEOMETRY_CONTROLS:
        raise ValueError("unknown geometry control")
    if partition not in ("val", "test", "paired") or name not in designs():
        raise ValueError("unknown variant or evaluation split")
    if sha256(AUTHOR.read_bytes()).hexdigest() != AUTHOR_SHA256:
        raise ValueError("unverified author config")
    root = Path(manifest).resolve(strict=True)
    data = (root / "summary.json").read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("incorrect M3 digest")
    summary = json.loads(data)
    if summary["status"] != "reference_matched" or summary["k"] != 3 or summary["schema"] != 1:
        raise ValueError("expected frozen M3")
    for kind in ("full", "paired", "history_complete"):
        actual = sha256((root / (kind + ".json")).read_bytes()).hexdigest()
        if actual != summary["sets"][kind]["sha256"]:
            raise ValueError("M3 subset digest mismatch")
    cfg = {k: v for k, v in runpy.run_path(str(AUTHOR)).items() if not k.startswith("_")}
    flags = designs()[name]
    cfg["v9_study"] = dict(
        variant=name, author_sha256=AUTHOR_SHA256, m3_sha256=digest, k=3,
        selection_split="val", reporting_split=partition, author_input="hit_unknown",
        verified_free_available=False, free_guard_contrast="unavailable_on_merged_lidar",
        revisit_labels="positive_hits_only" if flags["revisit_train"] else "disabled")
    cfg["v9_study"]["geometry_control"] = geometry_control
    model = cfg["model"]
    # Avoid the author's post-prediction read of GT for visualization.
    cfg["SAVED_INTERVALS"] = model["SAVED_INTERVALS"] = 0
    if geometry_control in ("camera", "both"):
        layers = model["backward_projection"]["transformer"]["encoder"]["transformerlayers"]
        attention, = layers["attn_cfgs"]
        if attention["type"] != "OA_SpatialCrossAttention":
            raise ValueError("unexpected backward projection")
        attention["per_camera_occlusion"] = True
    if geometry_control in ("bounds", "both"):
        model["forward_projection"]["img_view_transformer"]["strict_voxel_bounds"] = True
    if flags["raw_bypass"]:
        model["occupancy_head"]["dynamic_branch_cfg"].update(
            use_raw_feature_bypass=True, raw_bypass_scale_init=0.5,
            raw_bypass_scale_learnable=False)
    elif name != "baseline":
        model["v9_cfg"] = dict(flags=flags, compact=16)
    cfg["custom_imports"]["imports"].append("repro.prosdocc.v9_register")
    cfg["work_dir"] = "./work_dirs/v9/" + name
    if geometry_control != "author":
        cfg["work_dir"] += "_" + geometry_control
    model["meta_info"]["figures_path"] = cfg["work_dir"] + "/figures_path"
    datasets = cfg["data"]
    if flags["history"] or flags["shape_infer"]:
        datasets["train"] = dict(type="V9TrainDataset", dataset=datasets["train"],
                                 history=flags["history"], revisit=flags["revisit_train"])
    # The author group sampler can pad the last batch. Select the builder's
    # standard sequential fallback and validate every step in the detector.
    for key in ("val", "test"):
        datasets[key] = dict(type="V9EvalDataset", dataset=deepcopy(datasets[key]),
                             manifest=str(root), digest=digest, test_mode=True,
                             history=flags["history"],
                             partition=partition if key == "test" else "val")
        datasets[key + "_dataloader"] = dict(runner_type="V9Sequential",
                                             samples_per_gpu=1, shuffle=False)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=designs())
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--summary-sha256", required=True)
    parser.add_argument("--partition", choices=["val", "test", "paired"], default="val")
    parser.add_argument("--geometry-control", choices=GEOMETRY_CONTROLS, default="author")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = args.output.resolve()
    if path.is_relative_to(ROOT) or path.suffix != ".py" or not path.stem.isidentifier():
        raise ValueError("use a new Python configuration outside the repository")
    cfg = build(args.variant, args.manifest, args.summary_sha256, args.partition,
                args.geometry_control)
    source = "".join(f"{key} = {pformat(value, sort_dicts=False)}\n" for key, value in cfg.items())
    compile(source, str(path), "exec")
    with path.open("x", encoding="utf-8") as f:
        f.write(source)


if __name__ == "__main__":
    main()
