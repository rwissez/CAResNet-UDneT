# Experiment 003 Staged Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an isolated `003/` experiment that trains a fair CAResNet baseline, reconstruction front-end, diagnosis gate, and full model in four stages with live terminal metrics and loss/F1/gate plots.

**Architecture:** The experiment imports the parent `windgear` package and shared dataset but owns all configuration, orchestration, checkpoints and reports. Pure stage-policy functions define which parameters train and which optimizer groups apply; a staged trainer executes them and reuses the existing calibration/evaluation stack for final test/OOD metrics.

**Tech Stack:** Python 3.14, PyTorch, pandas, matplotlib, pytest, tqdm.

**Spec:** `docs/superpowers/specs/2026-12-06-experiment-003-staged-training-design.md`

## Global Constraints

- All new executable code, configuration and output paths live under `003/`.
- Reuse `data/wt_5class`; do not duplicate the dataset.
- Do not alter the diagnosis-gate formula in this experiment.
- Select checkpoints only with calib macro-F1; test/OOD are final evaluation only.
- Print running loss/accuracy in the terminal and refresh a plot every epoch.
- The repository has no Git metadata, so commit steps are recorded as unavailable rather than fabricated.

## Review Focus

- A stage must not silently train parameters owned by another stage.
- Stage D must preserve separate learning rates for classifier and UDL/gate groups.
- Stage B must use measured clean windows as targets for synthetically corrupted inputs.
- A checkpoint must contain stage/config metadata and be loadable for final evaluation.
- Gate statistics must be finite for constant gates and small batches.

---

### Task 1: Stage Policy and Configuration

**Files:**
- Create: `003/config.json`
- Create: `003/staged_training.py`
- Create: `003/tests/test_staged_training.py`

**Interfaces:**
- Produces: `configure_stage(model, stage) -> list[str]`, `optimizer_groups(model, stage, cfg) -> list[dict]`, and `gate_statistics(values) -> dict[str, float]`.

- [ ] Write failing tests proving A trains only CAResNet, B only reconstruction modules, C only the gate, D all modules with two learning rates, and gate statistics return mean/std/P05/P50/P95.
- [ ] Run `pytest 003/tests/test_staged_training.py -q` and observe import/function failures.
- [ ] Implement the three interfaces and stage configuration.
- [ ] Run the focused tests and expect all to pass.

### Task 2: Four-Stage Trainer and Live Progress

**Files:**
- Modify: `003/staged_training.py`
- Create: `003/train_staged.py`
- Modify: `003/tests/test_staged_training.py`

**Interfaces:**
- Consumes: Task 1 stage policy.
- Produces: `run_stage(...) -> StageResult`, atomic per-stage checkpoints, `history.csv`, and `fig_training_live.png`.

- [ ] Write failing tests for loss selection per stage, atomic checkpoint payload, parameter-delta reporting, history persistence and live-plot output.
- [ ] Run focused tests and verify expected failures.
- [ ] Implement Stage A classification, Stage B reconstruction, Stage C gate classification, and Stage D joint loss loops with tqdm postfixes.
- [ ] Implement epoch validation, macro-F1 early stopping, immediate best-checkpoint save, CSV history, live loss/F1/gate plot and parameter-delta JSON.
- [ ] Run focused tests and expect all to pass.

### Task 3: Final Evaluation and User Entry Point

**Files:**
- Create: `003/evaluate.py`
- Create: `003/README.md`
- Modify: `003/train_staged.py`
- Modify: `003/tests/test_staged_training.py`

**Interfaces:**
- Consumes: Task 2 Stage D checkpoint.
- Produces: `003/outputs/seed0/metrics.json`, predictions, plots and `comparison.md`.

- [ ] Write failing tests that final metrics require both test and OOD blocks and that the comparison never substitutes calib metrics.
- [ ] Implement final calibration/evaluation using parent uncertainty utilities and emit gate distributions.
- [ ] Add CLI flags `--config`, `--device`, `--seed`, `--smoke`; make the default command run all stages then evaluation.
- [ ] Document the exact PowerShell command and output locations.
- [ ] Run `python 003/train_staged.py --config 003/config.json --device cuda --smoke` and require a complete tiny run.
- [ ] Run `pytest -q` and require the full project suite to pass.

## Self-Review

- Spec coverage: all four stages, isolation, terminal progress, plots, parameter diagnostics and final test/OOD are assigned.
- Interface consistency: Task 2 consumes Task 1 helpers; Task 3 consumes the Stage D checkpoint.
- Proportion: the plan fixes interfaces and evidence without transcribing implementation bodies.
