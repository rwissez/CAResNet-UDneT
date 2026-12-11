# Branch 027 Compilation and Runtime Readiness Verification (`COMPILATION_AND_RUNTIME_CHECK.md`)

**Verification Date**: 2026-12-10  
**Target Directory**: `windgear_ud/027/`  
**Formal Environment Verified**: `C:\Users\34748\anaconda3\python.exe` (`Python 3.14.6`, `PyTorch 2.11.0+cu128`, `NVIDIA GeForce RTX 5060 Laptop GPU`, `BypassSandbox: true`, `cwd = C:\Users\34748\Desktop\ai4engine\windgear_ud\windgear_ud`)

---

## 1. Executed Commands & Pass/Fail Summary

| Check | Exact Command Executed | Result | Evidence |
|---|---|---|---|
| **Syntax Compilation (`py_compile`)** | `py_compile.compile(...)` via `scratch/verify_027.py` on all 7 `.py` files under `027/` | **PASS (7/7)** | `finetune_waveform.py`, `hierarchical_fusion.py`, `physics_specialized.py`, `run_027.py`, `train_waveform.py`, `waveform_heads.py`, `tests/test_027.py` all compile cleanly |
| **Module Imports & Dependencies** | Imported all `027/*.py`, `windgear.models`, `024/routing_factorized.py`, `024/decision_024.py`, `021/train.py` | **PASS** | Zero missing package errors in `anaconda3` environment |
| **PyTorch & CUDA Compatibility** | `torch.cuda.is_available()`, `torch.cuda.get_device_name(0)` | **PASS** | `cuda_available = True` (`NVIDIA GeForce RTX 5060 Laptop GPU`) |
| **GPU Forward/Backward/Optimizer/Save-Load Smoke** | Tiny 4-window GPU batch (`[4, 1, 4096]`) initialized from `015/oof/fold_0/stage_a_best.pt` across strategies `A, B_last, B_full, C` | **PASS (4/4)** | Finite loss, exact tensor shapes `[4,5]` / `[4,2]`, all-`G1` batch `nog2_head2_max_grad = 0.0`, save/load round-trip clean |
| **Existing Unit Tests (`027/tests`)** | `Push-Location ...\windgear_ud\windgear_ud; C:\Users\34748\anaconda3\python.exe -m pytest 027/tests -q` | **PASS (6/6 in 3.35s)** | Passed when `cwd` is repo root; note running from parent directory without `PYTHONPATH` fails import `windgear` (`P2`) |

---

## 2. Parameter Freeze, Buffer & Optimizer Update Verification (GPU Verified)

Measured actual `max|theta_after - theta_before|` after 1 AdamW step (`lr=1e-3`) on GPU starting from `015/oof/fold_0/stage_a_best.pt`:

| Strategy | Trainable Params | `stem+stage1+stage2` Delta | `stage3[0..2]` Delta | `stage3[3]` (`last`) Delta | `fc_5` Delta | `W_head_2` (`gap_gmp`) Delta | All-G1 Batch `head2` Max Grad | Normalization Buffer Check |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`A`** (`frozen`) | `1,538` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.00101` | `0.0` | `ChannelNorm` uses `LayerNorm` (`has_batchnorm_running_stats = False`) |
| **`B_last`** | `63,493` | `0.0000` | `0.0000` | `0.00101` | `0.0000` | `0.00101` | `0.0` | `LayerNorm` only (stateless) |
| **`B_full`** | `123,176` | `0.0000` | `0.00101` | `0.00101` | `0.0000` | `0.00101` | `0.0` | `LayerNorm` only (stateless) |
| **`C`** (`MTL`) | `184,621` | `0.0000` | `0.00101` | `0.00101` | `0.00100` | `0.00101` | `0.0` | `LayerNorm` only (stateless) |

---

## 3. Root Cause & Resolution of Previous `RuntimeError: CUDA unavailable`

- **Observed Error (`027/outputs/formal_20261210/train.stderr.log` L11–39)**:
  `UserWarning: CUDA initialization: Unexpected error from cudaGetDeviceCount()... Error 1: invalid argument` followed by `RuntimeError: CUDA unavailable` when `run_027.py` spawned `finetune_waveform.py --strategy B_full --device cuda`.
- **Root Cause (`P0`, Execution Environment)**: That run was executed inside a sandboxed subprocess that blocked Windows NVIDIA CUDA driver device enumeration, causing `torch.cuda.is_available()` to return `False` intermittently across spawned subprocesses.
- **Resolution Verified**: Executing `C:\Users\34748\anaconda3\python.exe` with `BypassSandbox: true` cleanly enumerates `NVIDIA GeForce RTX 5060 Laptop GPU` and passes multi-strategy GPU forward/backward training checks without errors.
