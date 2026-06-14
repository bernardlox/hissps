# HiSSPS — Bench Protocol for Edge Osteosarcoma Screening

A reproducible bench protocol for training, distilling, quantising, and
benchmarking the Hierarchical Selective State-Space Pathology Screener (HiSSPS):
a 1.1M-parameter, 0.21-GFLOP model that screens osteosarcoma from H&E
histopathology and bone radiographs on edge hardware.

---

## Summary

HiSSPS encodes the biological tissue hierarchy (cellular → tissue → tumour) as
three nested selective state-space members. A selective scan gate suppresses
state updates over homogeneous, diagnostically uninformative regions, and a
hierarchy-preserving distillation transfers a 3.2M-parameter teacher into the
1.1M-parameter edge student. This protocol runs the full path end to end on a
boundary-concentrated synthetic substrate; the manifest loader swaps in the
licensed cohorts when available.

The package follows a core-logging layout: `legend` (config), `cores` (data),
`probes` (modality encoder), `column` (state-space members), `contacts`
(cross-scale links), `sieve` (the gate), `assay` (head and assembly),
`reduction` (objectives), `campaign` (training), `interpretation` (metrics and
statistics), `field` (quantisation, export, edge telemetry), and `wellsite`
(command line).

---

## Equipment and software

Install one of the three ways.

Pip:

```
python -m pip install -e ".[dev]"
```

Conda:

```
conda env create -f environment.yml
conda activate hissps
python -m pip install --no-deps -e .
```

Docker:

```
docker build -t hissps .
docker run --rm hissps --help
```

---

## Materials

| Cohort | Modality | Classes | Size | Access |
|---|---|---|---|---|
| TCIA Osteosarcoma | H&E histopathology | 4 (NT/NVT/VT/NVR) | 1,144 images, 50 patients | https://www.cancerimagingarchive.net/collection/osteosarcoma-tumor-assessment/ |
| BTXRD | radiograph | 2 (normal/tumour) | 3,746 images | https://doi.org/10.1038/s41597-024-04311-y |
| Figshare bone tumour | radiograph | 9 types | 884 images | https://doi.org/10.6084/m9.figshare.27865398 |

The licensed images are downloaded separately. Without them the protocol uses a
synthetic cohort whose discriminative signal is concentrated at tissue
boundaries, so every module and objective is exercised. Headline accuracy
figures below require the real cohorts on a CUDA device.

---

## Reagent and asset setup

```
bash scripts/prepare_cores.sh data
```

Point any data preset at the prepared images with `source=manifest` and
`manifest_path=<file>`; otherwise the default `source=synthetic` runs offline.

---

## Procedure

Each numbered item maps to a training phase and a command.

1. Teacher pre-training and dual-modality fine-tuning (state dims 64/48/32):

   ```
   python -m hissps.wellsite train --config configs/experiment/supplementary_teacher_full.yaml
   ```

2. Hierarchy-preserving distillation to the edge student (state dims 32/24/16,
   T=4, alpha=1.0, beta=1.0, gamma=0.5, gate sparsity lambda=0.1, 50 epochs):

   ```
   python -m hissps.wellsite train --config configs/experiment/main.yaml
   ```

3. Evaluation on a cohort (accuracy, macro-AUC, macro-F1, sensitivity,
   specificity):

   ```
   python -m hissps.wellsite evaluate --config configs/experiment/main.yaml
   ```

4. INT8 quantisation parity and ONNX export for deployment:

   ```
   python -m hissps.wellsite export --config configs/experiment/main.yaml
   ```

5. Edge telemetry against the reference hardware profiles:

   ```
   python -m hissps.wellsite benchmark --config configs/experiment/main.yaml
   ```

Ablations from the study are available as
`configs/experiment/ablation_no_hierarchy.yaml`,
`ablation_no_gate.yaml`, `ablation_no_distill.yaml`,
`ablation_no_multimodality.yaml`, and `ablation_int8_fp32.yaml`.

---

## Timing

| Platform | TDP | Latency | Throughput | Memory | Energy |
|---|---|---|---|---|---|
| NVIDIA Jetson Nano | 10 W | 18.5 ms | 54 img/s | 156 MB | 0.185 J |
| NVIDIA Jetson Orin Nano | 15 W | 7.2 ms | 139 img/s | — | — |
| Raspberry Pi 4 (INT8) | 5 W | 68 ms | — | — | — |
| Mobile ARM (Snapdragon 888) | — | 95 ms | — | — | — |

HiSSPS-Edge runs at 0.21 GFLOPs / 1.1M parameters; the HiSSPS-Full teacher at
0.86 GFLOPs / 3.2M parameters.

---

## Anticipated results

Reported on the licensed cohorts; reproduce with the manifest loader on CUDA.

| Endpoint | Command (config) | Expected |
|---|---|---|
| TCIA 4-class (HiSSPS-Edge) | `evaluate` on `main.yaml` | Acc 99.1, AUC 0.996, F1 0.991 |
| TCIA 4-class (HiSSPS-Full) | `evaluate` on `supplementary_teacher_full.yaml` | Acc 99.2, 0.86 GFLOPs |
| BTXRD binary | `evaluate` on `supplementary_btxrd.yaml` | Acc 97.96, AUC 0.997, F1 0.980 |
| Figshare 9-class | `evaluate` on `supplementary_figshare.yaml` | Acc 97.02, AUC 0.996, F1 0.971 |
| Ablation w/o hierarchy | `ablation_no_hierarchy.yaml` | Acc 97.28 (−1.82 pp), 0.75 GFLOPs |
| Ablation w/o gate | `ablation_no_gate.yaml` | Acc 98.95 (−0.15 pp), 1.45 GFLOPs |
| Ablation w/o distillation | `ablation_no_distill.yaml` | Acc 91.32 (−7.78 pp) |
| Ablation w/o multi-modality | `ablation_no_multimodality.yaml` | Acc 98.80 (−0.30 pp), 0.86 GFLOPs |
| INT8 → FP32 | `ablation_int8_fp32.yaml` | Acc 99.22 (+0.12 pp) |

On the synthetic substrate the absolute numbers differ; the protocol verifies
that the pipeline trains, distils, quantises, and exports correctly.

---

## Troubleshooting

| Symptom | Cause | Action |
|---|---|---|
| Slow forward pass at image_size 224 | the selective scan is a Python recurrence over scan positions | run the smoke preset, or supply the fused kernel in `column/scan.py` |
| `evaluate` loads an untrained model | no checkpoint at `output_dir/model.pt` | run `train` first |
| ONNX export warns about tensor shapes | tracing the unrolled scan | safe to ignore; logits are exported |
| Manifest cohort fails to load | missing `manifest_path` or tensor files | run `scripts/prepare_cores.sh` and set `source=manifest` |

---

## Quality control

```
make lint
make type
make test
make smoke
```

Tests cover tensor shapes, boundary-signal recovery, gate sparsity and
straight-through gradients, the cross-scale equations, single-batch overfit,
metric and statistics reference checks, INT8 parity, the complexity bound, a
no-comment / no-docstring guard, and an end-to-end training smoke.

---

## Ethics and safety

The datasets are retrospective and de-identified at source. This protocol is for
computational validation only; it is not a medical device and does not provide
prospective clinical evidence. Stain normalisation and modality balancing are
applied to reduce inter-laboratory variability, not to alter diagnostic content.
