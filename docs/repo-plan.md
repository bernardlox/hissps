# Repo Plan — HiSSPS

Flat package `hissps/` (no `src/`). Organising metaphor: stratigraphy /
core-logging — three nested biological scales map to stratigraphic members,
boundary concentration to stratigraphic contacts, the selective scan gate to
sieving barren intervals, edge deployment to field operations.

## Directory tree

```
hissps/
  __init__.py
  legend/         schema.py        dataclass config schema (HiSSPSConfig tree)
                  presets.py       pyrallis YAML preset loading + CLI overrides
  cores/          boreholes.py     cohorts: synthetic boundary-concentrated + manifest
                  thin_section.py  Macenko stain normalisation
                  weathering.py    augmentation
                  splitting.py     loader, stratified patient folds, modality balance
  probes/         sonde.py         modality-adaptive patch embedding
                  calibration.py   modality token + modality-specific LayerNorm
  column/         scan.py          selective state-space block (bidirectional)
                  strata.py        three members + downsampling + complexity bound
  contacts/       aggradation.py   Eq.(1) bottom-up aggregation
                  overburden.py    Eq.(2) top-down modulation
  sieve/          gate.py          Eq.(3) selective scan gate (STE, sparsity)
  assay/          head.py          classification head MLP(192->96->K)
                  assemble.py      HiSSPS model + config + build_model
  reduction/      objective.py     L_total + cross-entropy
                  distillation.py  Eq.(4) KL + hierarchy feature alignment
                  sparsity.py      L_gate
  campaign/       driller.py       trainer loop
                  program.py       five-phase schedule
                  optimization.py  optimizer + cosine warmup schedule
                  checkpoint.py    atomic save/load with seed
                  seeding.py       set_seed
  interpretation/ metrics.py       accuracy / macro-AUC / macro-F1 / sens / spec
                  inference_stats.py BH / paired-t / bootstrap CI
                  assessment.py    evaluation loop
  field/          quantization.py  INT8 PTQ + QAT
                  export.py        ONNX export
                  telemetry.py     edge latency/throughput/memory/energy estimate
  datum/          journal.py       logging
                  hardware.py      device selection
                  notation.py      TypedDict / dataclass cross-module contracts
  wellsite/       __init__.py      verbs registry
                  __main__.py      entry
                  run.py           train / evaluate / infer / export / benchmark
configs/
  model/{teacher.yaml,student.yaml}
  data/{tcia.yaml,btxrd.yaml,figshare.yaml,synthetic.yaml}
  train/{distill.yaml,pretrain.yaml}
  experiment/{main.yaml,ablation_*.yaml,supplementary_*.yaml,_smoke.yaml}
tests/
docs/{project-context.md,implementation-map.md,deviations.md}
scripts/{prepare_cores.sh,launch_campaign.sh,launch_assessment.sh}
assets/
pyproject.toml requirements.txt environment.yml Dockerfile .gitignore
.pre-commit-config.yaml .github/workflows/ci.yml LICENSE Makefile README.md
```

## Dependencies (pinned in pyproject)

torch>=2.2, numpy>=1.26, pyrallis>=0.3, pyyaml>=6. Dev: ruff, black, isort,
mypy, pytest, pre-commit. Optional export extra: onnx.

## Module responsibilities

- legend: typed config tree; pyrallis decodes YAML presets + CLI dotted overrides.
- cores: data substrate (synthetic recoverable signal + manifest path), stain
  normalisation, augmentation, folds.
- probes: per-modality input encoder feeding a shared backbone.
- column: the three-level selective state-space backbone.
- contacts: cross-scale bottom-up aggregation and top-down gate modulation.
- sieve: the binary selective scan gate.
- assay: fusion head and full-model assembly (Algorithm 1).
- reduction: composite training objective with distillation.
- campaign: training loop, five-phase schedule, optim, checkpoint, seeding.
- interpretation: metrics and statistics, evaluation loop.
- field: quantisation, ONNX export, edge telemetry.
- datum: logging, device, typed contracts.
- wellsite: command-line entry (pyrallis verbs).

## Expected test coverage

tests/ spans: tensor shapes, boundary-signal recoverability, gate sparsity
fraction invariant, straight-through gradient flow, Eq.(1)/(2)/(3) closed-form
checks, single-batch overfit, metric-vs-reference, distillation reduces
divergence, determinism/seed, INT8↔FP32 round-trip parity, complexity bound,
AST+tokenize no-comment/no-docstring guard, forbidden-phrase/emoji scan, and an
end-to-end two-step training smoke on `_smoke.yaml`.
