# Latest author update audit

Checked 2026-11-15. Both `origin/main` (LichtMing/InfraOcc_) and
`infraocc-official/main` (yanglei18/InfraOcc) resolve to
`41b5e90b18980cf0b26dc7d8e3598aeaea230af5`.

The execution worktree is `/home/students2026/infraocc/InfraOcc_prosdocc_rpl`,
branch `repro/prosdocc-rpl`, based directly on that commit. The original
`InfraOcc_` worktree and its existing reports remain available.

## Author implementations adopted

| Previous gap | Latest upstream addition | Decision |
| --- | --- | --- |
| Missing RoadOcc occupancy utility dependency | `tools/data_converter/occflow_utils.py`, 1,222 lines; converter import updated | Use the author implementation |
| Multi-scale generator did not accept InfraOcc | InfraOcc dataset option, free=17, correct default paths | Use the author generator; discard the redundant local adaptation |
| Metadata entrypoint used old defaults | InfraOcc dataset root and filename prefix | Use the author converter; validate generated paths and counts |
| No installation instructions in old checkout | CUDA 11.6 and 12.8 installation guides | Prefer the author CUDA 12.8 environment |
| Evaluation split unclear | Documentation explicitly specifies all 1,970 evaluation samples and ignored classes | Build the 75-scene evaluation metadata and verify coverage |
| Old launcher defaults and environment variables | torchrun launchers, repository-root resolution, INFRAOCC_* variables | Use the latest author launchers under Slurm |

Other changed files mostly rename RoadOcc/V2X-Real identifiers and comments.
The sparse-VFE registry alias is now InfraOccSimpleMeanVFE. The release does
not add the ProSDOcc model directory to Git: the separately supplied plugin,
configs, and final checkpoints are still required.

## Remaining work

- `tools/infraocc/common.py` is absent from upstream, while the supplied plugin
  imports build_ego_frame_reanchor_matrix and warp_semantics_by_reanchor.
  A small reconstruction is supplied and tested for identity, translation,
  90-degree rotation/inverse, and malformed transforms. Main-table configs
  do not enable reanchoring.
- Metadata PKLs and multi-scale labels must be generated from existing data;
  they are generated artifacts, not missing model architecture.
- Camera/fusion initialization weights must be obtained and their parameter
  coverage verified. Final author checkpoints already exist locally.
- The original dataset contains one zero-byte camera image. Actual evaluation
  coverage must account for every image the stereo frontend consumes.
- Installation, CUDA operators, strict checkpoint compatibility, real training
  updates, and full evaluation still require compute-node verification.

## Provenance and resource observations

- The c_prosd checkpoint records Python 3.9.25, torch 2.7.1+cu128,
  torchvision 0.22.1+cu128, MMCV 1.7.0, mmdet 2.28.2, and mmseg 0.30.0.
- arwen admission check: RTX 3080 10,240 MiB; driver 580.178.04; about 3 TiB
  free node-local storage. This does not establish model memory feasibility.
- The first CPU environment job (1251634) stopped because conda-forge did not
  provide Python 3.9.25. Bootstrap now follows the author's `python=3.9`
  constraint; the resolved patch version will be recorded.
- Dataset transfer is being validated before any training launch. A failed
  transport attempt is not a completed upload.
- Binary transport admission found a site-specific exception to the cluster
  guide: srun --unbuffered converted a 256-byte test into 257 bytes (LF to CRLF),
  corrupting the rsync protocol. The same CPU-only step without --unbuffered
  preserved all 256 bytes. The transfer script therefore uses the verified
  binary-safe mode.
- The interactive rsync stream also failed without the PTY. A one-way 1 MiB
  random stdin stream passed SHA-256 verification, so the production transfer
  uses tar over CPU-only Slurm steps with per-sensor completion markers.
  Final full-file checksums remain a separate required admission gate.
- The public same-name initialization (233,050,405 bytes) has been downloaded
  from STCOcc's documented link. Its SHA-256 and namespace are recorded in
  initialization_source.json; exact model coverage remains to be verified.
- CPU bootstrap 1251645 installed torch 2.7.1/cu128 successfully, then hit a
  legacy editable-install incompatibility: new setuptools spawned an isolated
  build without pkg_resources. The bootstrap now pins setuptools 59.5.0 and
  follows the author's explicit build_ext --inplace step. NumPy/Matplotlib ABI
  compatibility is also checked rather than assuming pip success proves imports.
- The CPU import test confirmed NumPy 2.0.2 / Matplotlib 3.5.3 ABI failure
  (_ARRAY_API / numpy.core.multiarray). The new bootstrap uses NumPy 1.26.4;
  this is an environment compatibility deviation, not a model/loss change.
  Replacement CPU build job: 1251653.
- Source-file audit completed: 46,467 files, 53,862,625,686 bytes; exactly one
  empty camera image. The full SHA-256 manifest is under reports/prosdocc.

## Current continuation state

No model training has been launched. Dataset upload runs in the workstation
user service infraocc-prosd-data-prosd_20261115T015944Z; its log is in the
original InfraOcc_/reports/prosdocc/data-transfer.log. Completed archive parts
are tracked in this worktree's reports/prosdocc/transfer directory.

The next gates are: finish/verify environment 1251653, finish transfer and run
full destination checksums, transfer author final weights and initialization,
install project CUDA ops, generate metadata/scales using the unchanged author
tools, execute plugin/strict-checkpoint admission and real GPU pilots, then
train C/L/M with the approved batch fallback. The added entry.py resolves the
base/plugin duplicate dataset registration and registers the supplied LiDAR
encoders without editing author model or preprocessing files. Its actual
import still requires environment admission.

Model settings are kept as supplied, including raw bypass disabled, static
prior disabled, and the geometric-scaling term. Their differences from the
PDF are reported rather than automatically altered.
