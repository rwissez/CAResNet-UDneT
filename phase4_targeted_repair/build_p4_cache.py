"""Phase 4 Step 1: Build read-only cached waveform, 8-rev, and 16-rev feature bundle for 40-55 Hz.

Reuses frozen Phase 3 checkpoints (`W_full.pt`, `gapgmp_full.pt`) and already-cached 8-rev physics
(`phase3_unified_diagnosis/cache/holdout_per_file/*.npz`) without modifying any Phase 3 artifact.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import logit

P4_DIR = Path(__file__).resolve().parent
ROOT = P4_DIR.parent
P3_DIR = ROOT / "phase3_unified_diagnosis"
for p in (str(ROOT), str(P3_DIR), str(ROOT / "phase2_5_hier_soip"), str(ROOT / "phase1_study"), str(ROOT / "024")):
    if p not in sys.path:
        sys.path.insert(0, p)

from inference_pkg.preprocessing import PCOLS_60, extract_waveform_windows, load_raw_signal_and_metadata  # noqa: E402
from reassessment_16rev import _worker_16rev_mat  # noqa: E402
from routing_factorized import NAMES  # noqa: E402
from windgear.models import build_model  # noqa: E402
from inference_pkg.engine import _GAPGMPHead  # noqa: E402

CLS_TO_IDX = {n: i for i, n in enumerate(NAMES)}


def build_cache() -> None:
    t0 = time.time()
    cache_dir = P4_DIR / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_npz = cache_dir / "holdout_40_55_bundle.npz"
    out_meta = cache_dir / "holdout_40_55_meta.csv"
    out_16_meta = cache_dir / "holdout_40_55_phys16_meta.csv"
    if out_npz.exists() and out_meta.exists() and out_16_meta.exists():
        print(f"[build_p4_cache] Already cached at {out_npz}", flush=True)
        return

    manifest = json.loads((P3_DIR / "outputs/holdout_manifest.json").read_text(encoding="utf-8"))
    files_info = manifest["files"]
    holdout_root = P3_DIR / "data_holdout_40_55"
    p3_cache = P3_DIR / "cache/holdout_per_file"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = P3_DIR / "model_bundle/checkpoints"

    backbone = build_model("caresnet", in_channels=1, num_classes=5, length=4096).to(dev)
    obj_w = torch.load(ckpt_dir / "W_full.pt", map_location=dev, weights_only=False)
    backbone.load_state_dict(obj_w["state_dict"] if isinstance(obj_w, dict) and "state_dict" in obj_w else obj_w, strict=True)
    backbone.eval()

    head_g2 = _GAPGMPHead().to(dev)
    obj_h = torch.load(ckpt_dir / "gapgmp_full.pt", map_location=dev, weights_only=False)
    head_g2.load_state_dict(obj_h["head"] if isinstance(obj_h, dict) and "head" in obj_h else obj_h, strict=True)
    head_g2.eval()

    # Parallel 16-rev extraction for all 40 holdout .MAT files
    tasks_16 = [
        (
            str(holdout_root / e["rel_path"]),
            e["file"],
            "holdout_40_55",
            int(e["condition"]),
            float(e["speed_hz"]),
            CLS_TO_IDX[e["class"]],
            24,
        )
        for e in files_info
    ]
    print(f"[build_p4_cache] Extracting 16-rev segments for {len(tasks_16)} files on CPU pool...", flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        res16_list = list(pool.map(_worker_16rev_mat, tasks_16))

    meta16_rows, feat16_parts = [], []
    for r16 in res16_list:
        for s_idx in range(len(r16["feats"])):
            meta16_rows.append({
                "split": r16["split"],
                "file": r16["file"],
                "condition": r16["condition"],
                "speed": r16["speed"],
                "y_true": r16["y_true"],
                "seg_idx": s_idx,
            })
        feat16_parts.append(r16["feats"])
    phys16_all = np.concatenate(feat16_parts, axis=0).astype(np.float32)
    pd.DataFrame(meta16_rows).to_csv(out_16_meta, index=False)

    # Extract pooled [N, 384], w5_probs [N, 5], dz_det [N], and collect phys8 [N, 60]
    meta_parts, phys8_parts, pooled_parts, w5_parts, dz_parts = [], [], [], [], []
    print(f"[build_p4_cache] Running frozen CAResNet + GAPGMPHead on {dev} across 40 holdout files...", flush=True)
    with torch.inference_mode():
        for i, e in enumerate(files_info, 1):
            fname = e["file"]
            raw_2ch, _ = load_raw_signal_and_metadata(holdout_root / e["rel_path"], speed_hz=float(e["speed_hz"]))
            windows, win_starts = extract_waveform_windows(raw_2ch[:, 0])
            phys8 = np.load(p3_cache / f"{fname[:-4]}.npz", allow_pickle=False)["phys8"].astype(np.float32)
            n_w = len(windows)
            assert len(phys8) == n_w, f"Window mismatch in {fname}: {len(phys8)} != {n_w}"

            p_chunks, w5_chunks, dz_chunks = [], [], []
            for j0 in range(0, n_w, 1024):
                xb = torch.from_numpy(windows[j0 : j0 + 1024]).to(dev)
                fmap = backbone.forward_feature_map(xb)
                w5_l = backbone.fc(fmap.flatten(1)).float().cpu().numpy()
                w5_l -= w5_l.max(axis=1, keepdims=True)
                w5_p = np.exp(w5_l) / np.exp(w5_l).sum(axis=1, keepdims=True)

                pool_v = torch.cat([fmap.mean(-1), fmap.amax(-1)], dim=1)
                g2_l = head_g2.classifier(pool_v).double().cpu().numpy()
                g2_l -= g2_l.max(axis=1, keepdims=True)
                q2 = np.exp(g2_l) / np.exp(g2_l).sum(axis=1, keepdims=True)
                q2 = np.clip(q2, 1e-12, 1.0 - 1e-12)
                q2 /= q2.sum(axis=1, keepdims=True)

                p_chunks.append(pool_v.float().cpu().numpy())
                w5_chunks.append(w5_p.astype(np.float32))
                dz_chunks.append(logit(q2[:, 1]).astype(np.float64))

            pooled_parts.append(np.concatenate(p_chunks, axis=0))
            w5_parts.append(np.concatenate(w5_chunks, axis=0))
            dz_parts.append(np.concatenate(dz_chunks, axis=0))
            phys8_parts.append(phys8)
            meta_parts.append(pd.DataFrame({
                "file": fname,
                "class": e["class"],
                "condition": int(e["condition"]),
                "speed": float(e["speed_hz"]),
                "y_true": CLS_TO_IDX[e["class"]],
                "win_start": win_starts,
            }))
            if i % 10 == 0 or i == len(files_info):
                print(f"  [{i}/{len(files_info)}] {fname} cached ({n_w} win)", flush=True)

    pd.concat(meta_parts, ignore_index=True).to_csv(out_meta, index=False)
    np.savez_compressed(
        out_npz,
        phys8=np.concatenate(phys8_parts, axis=0),
        pooled_gapgmp=np.concatenate(pooled_parts, axis=0),
        w5_probs=np.concatenate(w5_parts, axis=0),
        dz_g2_det=np.concatenate(dz_parts, axis=0),
        phys16=phys16_all,
    )
    print(f"[build_p4_cache] Done in {time.time() - t0:.1f}s -> {out_npz}", flush=True)


if __name__ == "__main__":
    build_cache()
