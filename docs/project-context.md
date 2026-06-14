# Project Context — HiSSPS

project_name       : hissps                                  [HIGH]
domain             : edge real-time osteosarcoma screening — cross-modality
                     (H&E histopathology + bone radiograph) hierarchical
                     selective state-space classification                [HIGH]
framework          : PyTorch 2.x + plain torch.nn (hand-written selective
                     scan; no mamba-ssm CUDA kernel); INT8 via TensorRT path
                     for deployment                                       [HIGH]
venue              : IEEE Journal of Biomedical and Health Informatics    [HIGH]
primary_datasets   : 3 datasets (see §6)                                  [HIGH; licenses MED]
compute_target     : training hardware not reported; edge inference fully
                     characterised (see §7)                              [train LOW / edge HIGH]
hparams_reference  : §III-C prose + Eq.(2)(3)(4); no single table (see §8) [MED]
supp_path          : none
extra_signals      : 1 algorithm box; Eq.(1)-(4) + complexity bound; no
                     released weights; retrospective-only; no fairness section

NEEDS_USER_DECISION: 0 (resolved — see §8)

---

## 1. project_name

`hissps` — the method acronym (Hierarchical Selective State-Space Pathology
Screener). Flat package layout, no `src/`. Source: title, Abstract, §II-B.

## 2. supp_path

none. No supplementary file accompanies the manuscript; the paper directory
holds only the main PDF.

## 3. domain

Edge-deployable, real-time osteosarcoma screening. A single lightweight
hierarchical selective state-space backbone classifies two imaging modalities:
H&E histopathology (4-class) and bone radiographs (binary and 9-class).
Source: Abstract, §III-A.

## 4. framework

PyTorch 2.x with plain `torch.nn`. The selective state-space (Mamba) block is
written by hand so the model runs on CPU at small state dimensions and does not
depend on the fused CUDA kernel. INT8 post-training quantisation is described
against a TensorRT calibration path for edge deployment (§III-C Phase IV), kept
as an optional backend; the released code provides a portable INT8 round-trip.
Source: §III-B (SSM block), Algorithm 1, §III-C.

## 5. venue

IEEE Journal of Biomedical and Health Informatics. Source: running header on
every page; "Manuscript submitted for review".

## 6. primary_datasets

1. TCIA Osteosarcoma Histopathology
   - name/version: Osteosarcoma-Tumor-Assessment (TCIA)
   - content: 1,144 H&E images, 50 patients, acquired 1995-2015 at UT
     Southwestern Medical Center and Children's Medical Center, Dallas, Texas, USA
   - classes (K=4): non-tumour (NT), non-viable tumour (NVT), viable tumour (VT),
     non-viable ratio (NVR)
   - split: five-fold stratified cross-validation, patient-level; ~229 images per
     fold held out
   - access: https://www.cancerimagingarchive.net/collection/osteosarcoma-tumor-assessment/
   - license: CC BY 3.0 per the TCIA collection page (confirm at source)
   - Source: §III-D ¶1, Table IV

2. BTXRD Bone Tumour Radiograph Dataset
   - name/version: BTXRD (Scientific Data)
   - content: 3,746 radiographs (1,879 normal, 1,867 tumour) from three Chinese
     hospitals; upper limb, lower limb, pelvis
   - classes (K=2): normal vs tumour
   - split: 80/10/10 stratified train/valid/test; ~374 test images
   - access: https://doi.org/10.1038/s41597-024-04311-y
   - license: CC BY 4.0 (Scientific Data default; confirm at source)
   - Source: §III-D ¶2

3. Figshare Bone Tumour Radiograph Dataset
   - name/version: Figshare bone tumour radiographs
   - content: 884 anonymised radiographs, nine histologically-confirmed bone
     tumour types including osteosarcoma
   - classes (K=9): nine tumour types
   - split: ~20% held out (~177 test images)
   - access: https://doi.org/10.6084/m9.figshare.27865398
   - license: CC BY 4.0 (Figshare default; confirm at source)
   - Source: §III-D ¶3

Real images are licensed/downloaded separately. The code defaults to a
boundary-concentrated multi-scale synthetic cohort (a planted, recoverable
discriminative signal at tissue boundaries, per the paper's boundary
concentration principle) and exposes a manifest loader for the real images.

## 7. compute_target

Training hardware is not reported (COMPUTE_NOT_REPORTED). Edge inference is
fully characterised (Table III, §IV-C):

| Platform                | TDP  | Latency  | Throughput | Memory | Energy   |
|-------------------------|------|----------|------------|--------|----------|
| NVIDIA Jetson Nano      | 10 W | 18.5 ms  | 54 img/s   | 156 MB | 0.185 J  |
| NVIDIA Jetson Orin Nano | 15 W | 7.2 ms   | 139 img/s  | —      | —        |
| Raspberry Pi 4 (INT8)   | 5 W  | 68 ms    | —          | —      | —        |
| Mobile ARM (Snapdragon 888) | —| 95 ms    | —          | —      | —        |

HiSSPS-Edge: 0.21 GFLOPs, 1.1M params. HiSSPS-Full (teacher): 0.86 GFLOPs,
3.2M params. Source: Table I, Table III, §IV-C.

## 8. hparams_reference

Reported in §III-C prose and equations (no single hyperparameter table):

- distillation temperature T = 4; logit-divergence weight α = 1.0; distillation
  weight β = 1.0; feature-alignment weight γ = 0.5; gate sparsity λ = 0.1 (Eq.4,
  §III-C)
- total epochs = 50 (Phase III); radiograph fine-tune batch size = 128 (Phase II)
- teacher state dims 64/48/32 (3.2M params); student state dims 32/24/16 (1.1M params)
- INT8 PTQ with 500 calibration images per partition; QAT for 10 epochs if the
  quantised model loses more than 1.0% accuracy
- augmentation: horizontal/vertical flip, rotation 0-360°, colour jitter
  (brightness 0.2, contrast 0.2, saturation 0.1, hue 0.05), random erasing p=0.1;
  Macenko stain normalisation for histology

Not reported by the manuscript, set to conventional engineering defaults and
logged in `deviations.md`:

- optimizer AdamW, learning rate 3e-4, cosine schedule with linear warmup,
  weight decay 0.05, gradient clip 1.0
- histopathology pre-training batch size 64
- seeds 0-4 for the five folds / five random seeds

These defaults do not contradict any reported value and are flagged as
non-paper-derived at their call sites' map entries.

## 9. Code-availability statement (verbatim, paper §"Code availability")

"Code will be made available upon reasonable request to the corresponding author
during peer review, and released publicly under an open-source license upon paper
acceptance."

(Recorded here per project convention; not reproduced in README.)
