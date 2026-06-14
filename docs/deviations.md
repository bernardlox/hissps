# Deviations — HiSSPS

Each entry links a deviation to its paper context and a justification.

## D1 — Unreported optimiser and training hyperparameters

Paper context: §III-C reports T=4, α=1.0, β=1.0, γ=0.5, λ=0.1, 50 epochs, and
the radiograph fine-tune batch size 128, but does not state the optimiser,
learning rate, learning-rate schedule, warmup, weight decay, gradient clipping,
the histopathology pre-training batch size, or the concrete seed values.

Deviation: conventional defaults are used and exposed in `configs/train/*.yaml` —
AdamW, learning rate 3e-4, cosine schedule with linear warmup, weight decay 0.05,
gradient clip 1.0, histopathology batch size 64, seeds 0-4.

Justification: these do not contradict any reported value; they are standard for
lightweight vision/state-space training and are overridable from the CLI.

## D2 — Selective scan implemented in plain torch

Paper context: §III-B, Fig.1 bottom describe a Mamba selective state-space block.

Deviation: the selective scan is written in plain `torch.nn` (sequential
recurrence over scan positions) rather than the fused CUDA kernel.

Justification: portability and CPU testability; the recurrence is mathematically
the same discretised input-dependent state update. The fused kernel can replace
`hissps/column/scan.py:SelectiveScan` without touching callers.

## D3 — INT8 quantisation backend

Paper context: §III-C Phase IV specifies INT8 PTQ with TensorRT calibration and
QAT fallback if accuracy drops more than 1%.

Deviation: the default quantisation path uses portable per-tensor symmetric INT8
fake-quantisation; the TensorRT calibration path is an optional backend.

Justification: TensorRT is hardware-specific and unavailable off-device; the
portable path preserves the PTQ/QAT control flow and the >1% trigger.

## D4 — Synthetic data substrate by default

Paper context: §III-D lists three licensed/external datasets.

Deviation: the default cohort is a boundary-concentrated multi-scale synthetic
generator with a recoverable discriminative signal at tissue boundaries; a
manifest loader reads the real images when provided.

Justification: the real datasets require download/licensing and cannot ship with
the code. The synthetic substrate encodes the paper's boundary concentration
principle so the architecture and training objective are exercised end to end.

## D5 — Edge telemetry as estimates

Paper context: Table III reports measured latency/throughput/memory/energy on
four edge platforms.

Deviation: `hissps/field/telemetry.py` produces analytic estimates (params,
FLOPs, precision, platform profile) rather than on-device measurements, and
records the paper's measured values as reference targets.

Justification: the target hardware is not present in the build/CI environment;
the estimator surfaces the same quantities for comparison.
