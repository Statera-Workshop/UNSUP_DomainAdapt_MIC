# UNSUP_DomainAdapt_MIC

<!-- registry:begin (Physical AI Model Taxonomy & Registry v2.1, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `perception.segmentation` |
| Learning paradigm (method) | supervised (source) + self-training on the unlabelled target |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **pass**, seed repeats 2/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 4).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | KITTI-STEP 192 x 640: clean labelled half -> corrupted unlabelled half |
| Verdict | **pass** - converged, above the source-only reference |
| Metric | target val mIoU (19 classes, corrupted KITTI-STEP) = **0.1567** (reference: chance / trivial baseline = 0.1544) |
| Training loss, first 10 % → last 10 % | 0.80329 → 0.29174 |
| Compute | 0.634 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 2/4 pass |

![training loss](results/curve.png)

## Notes

MIC (Hoyer et al. 2023): DAFormer + masked image consistency on the target (patch 32, mask ratio 0.7, EMA teacher on the full image). Workshop: on DAFormer, not on HRDA; 6000 steps, batch 4 + 4; peak VRAM 6.8 GiB; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/uda_seg.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/uda_seg.py --model mic
python - <<'EOF'
import json; print(json.load(open("runs/uda4_mic/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
