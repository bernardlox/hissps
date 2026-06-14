# Implementation Map — HiSSPS

All paper provenance lives here (source files carry no comments or docstrings).
Each row maps a paper item to the module that realises it.

## Equations and algorithm

| Paper item | Location | File | Symbol / object | Notes |
|---|---|---|---|---|
| Modality-adaptive patch embedding (H&E k7 s4 → 56×56×64; radiograph k16 s16 → 14×14×64) | §III-B ¶2, Fig.1 | `hissps/probes/sonde.py` | `PatchSonde` | overlapping conv for histology, non-overlapping for radiograph |
| Modality token m∈R^C + modality-specific LayerNorm | §III-B ¶2 | `hissps/probes/calibration.py` | `ModalityCalibration` | shared layers, per-modality norm |
| Selective state-space recurrence h^{t+1}=A h^t + B x^t; y^t = C h^t + D x^t (A,B,C,D input-dependent) | §III-B ¶4, Fig.1 bottom | `hissps/column/scan.py` | `SelectiveScan`, `SSMBlock` | discretised, input-dependent; Level-1 bidirectional |
| SSM block: Linear→Conv1D(k3)→SiLU→scan→gate(SiLU×linear)→Linear | §III-B Fig.1 bottom | `hissps/column/scan.py` | `SSMBlock` | gated output projection |
| Three levels L1 56² d=64 ×2, L2 28² d=48 ×3, L3 14² d=32 ×2; strided-conv k2 s2 downsample | §III-B bullets | `hissps/column/strata.py` | `Stratum`, `Column` | student dims 32/24/16 |
| Eq.(1) bottom-up aggregation h^0_{l+1}=φ((1/N_l)Σ_t h^t_l) | §III-B Eq.(1) | `hissps/contacts/aggradation.py` | `BottomUpAggregation` | linear projection φ to next state dim |
| Eq.(2) top-down modulation τ_1(t)=σ(w^T p_3 + b), p_3=softmax(W_3 h̄_3) | §III-B Eq.(2) | `hissps/contacts/overburden.py` | `TopDownModulation` | Level-3 class prob modulates Level-1 gate threshold |
| Eq.(3) selective scan gate g(x^t_1)=σ(W_2 ReLU(W_1 x^t_1 + b_1) + b_2); STE binary gate; sparsity λ=0.1; skip 40-70% | §III-B Eq.(3), §IV-B | `hissps/sieve/gate.py` | `SelectiveScanGate` | straight-through estimator; threshold from τ_1 |
| Computational complexity O(Σ_{l=1}^3 N_l d_l)=O(N/1²·d1+N/2²·d2+N/4²·d3) | §III-B | `hissps/column/strata.py` | `Column.flops_estimate` | k_1=1,k_2=2,k_3=4 |
| Classification head: 3-level mean hidden → proj → concat 192 → MLP(192→96→K) | §III-B ¶last | `hissps/assay/head.py` | `ClassificationHead` | K∈{4,2,9} |
| Full model assembly (probes→column→contacts→sieve→assay) | §III-B, Fig.1 | `hissps/assay/assemble.py` | `HiSSPS`, `HiSSPSConfig`, `build_model` | teacher/student variants |
| Algorithm 1 — HiSSPS inference with selective scan gate | Alg.1 | `hissps/assay/assemble.py` | `HiSSPS.forward` | implements lines 1-14 |
| L_total = L_CE + α L_gate + β L_distill | §III-C Eq.(4) ctx | `hissps/reduction/objective.py` | `CombinedObjective` | α=1.0, β=1.0 |
| L_gate = λ·mean(g) sparsity regulariser | §III-C | `hissps/reduction/sparsity.py` | `gate_sparsity` | λ=0.1 |
| Eq.(4) L_distill = T²·KL(σ(z_s/T)‖σ(z_t/T)) + γ Σ_l ‖h^{(s)}_l − h̄_l‖²₂ | §III-C Eq.(4) | `hissps/reduction/distillation.py` | `DistillationLoss` | T=4, γ=0.5; logit KL + hierarchy-preserving feature align |

## Training procedure (5 phases, §III-C)

| Phase | Paper | File | Object | Notes |
|---|---|---|---|---|
| I teacher pre-train on TCIA (state 64/48/32, 3.2M, 5-fold patient CV) | §III-C 1) | `hissps/campaign/program.py` | `Phase.TEACHER_PRETRAIN` | histopathology only |
| II teacher fine-tune with BTXRD radiographs, modality-adaptive encoder, modality-balanced sampling, batch 128 | §III-C 2) | `hissps/campaign/program.py` | `Phase.MODALITY_FINETUNE` | dual-modality |
| III knowledge distillation to student (32/24/16, 1.1M), 50 epochs, combined loss | §III-C 3) | `hissps/campaign/program.py`, `hissps/campaign/driller.py` | `Phase.DISTILL`, `Driller` | uses CombinedObjective |
| IV INT8 PTQ (500 calib imgs); QAT 10 epochs if >1% acc drop | §III-C Phase IV | `hissps/field/quantization.py` | `post_training_quantize`, `quant_aware_train` | TensorRT calibration path optional |
| V edge deployment to Jetson Nano / Orin Nano / RPi4 / ARM | §III-C Phase V | `hissps/field/export.py`, `hissps/field/telemetry.py` | `export_onnx`, `benchmark_edge` | latency/throughput/mem/energy |

## Datasets and evaluation (§III-D, §IV, Tables I-IV)

| Item | File | Object | Notes |
|---|---|---|---|
| TCIA / BTXRD / Figshare cohorts + boundary-concentrated synthetic substrate + manifest loader | `hissps/cores/boreholes.py` | `BoreholeCohort`, `SyntheticCohort`, `ManifestCohort` | recoverable signal at tissue boundaries |
| Macenko stain normalisation | `hissps/cores/thin_section.py` | `macenko_normalize` | histology only |
| augmentation (flip, rotate 0-360°, colour jitter, random erasing p=0.1) | `hissps/cores/weathering.py` | `Weathering` | params per §III-C |
| batching / loader (modality-balanced sampling) | `hissps/cores/splitting.py` | `CoreLoader`, `stratified_folds` | patient-level folds |
| accuracy, macro-AUC, macro-F1, sensitivity, specificity | `hissps/interpretation/metrics.py` | `accuracy`, `macro_auc`, `macro_f1`, `sensitivity`, `specificity` | numpy, hand-written |
| Benjamini-Hochberg correction, paired t, bootstrap CI | `hissps/interpretation/inference_stats.py` | `benjamini_hochberg`, `paired_t_test`, `bootstrap_ci` | α=0.05 |
| evaluation loop over folds/seeds | `hissps/interpretation/assessment.py` | `evaluate_cohort` | reports per Table I/IV |

## Reported results targeted by configs (Table I, II, III, IV)

| Config | Reproduces | Notes |
|---|---|---|
| `configs/experiment/main.yaml` | Table I HiSSPS-Edge (TCIA acc 99.1, AUC 0.996, F1 0.991) | student, INT8 |
| `configs/experiment/ablation_no_hierarchy.yaml` | Table II w/o Hierarchy (97.28, ΔAcc −1.82, 0.75 GFLOPs) | collapse levels |
| `configs/experiment/ablation_no_gate.yaml` | Table II w/o Selective Scan Gate (98.95, −0.15, 1.45 GFLOPs) | full scan |
| `configs/experiment/ablation_no_distill.yaml` | Table II w/o Knowledge Distillation (91.32, −7.78) | student alone |
| `configs/experiment/ablation_no_multimodality.yaml` | Table II w/o Multi-Modality (98.80, −0.30, 0.86 GFLOPs) | single-task |
| `configs/experiment/ablation_int8_fp32.yaml` | Table II INT8→FP32 (99.22, +0.12) | precision |
| `configs/experiment/supplementary_teacher_full.yaml` | Table I HiSSPS-Full (TCIA 99.2, 0.86 GFLOPs, 3.2M) | teacher |
| `configs/experiment/supplementary_btxrd.yaml` | Table I/IV BTXRD binary (acc 97.96, AUC 0.997, F1 0.980) | radiograph |
| `configs/experiment/supplementary_figshare.yaml` | Table I Figshare 9-class (acc 97.02, AUC 0.996, F1 0.971) | radiograph |
| `configs/experiment/_smoke.yaml` | pytest smoke only | not for reporting |
