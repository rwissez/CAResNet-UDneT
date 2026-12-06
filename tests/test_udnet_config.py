from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.audit_udnet_data import audit_project
from windgear.config import load_config
from windgear.data.dataset import make_loader
from windgear.data.windowing import WindowedSet
from windgear.models import build_model
from windgear.uncertainty.evaluator import forward_logits_with_details


ROOT = Path(__file__).resolve().parents[1]


def test_final_config_builds_model_and_audits_current_presplit_data():
    cfg = load_config(ROOT / "configs" / "wt_5class_udnet_caresnet.json")
    assert cfg["model"]["name"] == "udnet_caresnet"
    assert cfg["data"]["layout"] == "presplit"
    audit = audit_project(cfg, project_root=ROOT, run_forward=False)
    assert audit["files_total"] == 25
    assert audit["files_by_split"] == {"calib": 5, "test": 5, "test_ood": 5, "train": 10}
    assert audit["train_files_used_by_final_model"] == 10
    model = build_model(
        cfg["model"]["name"], in_channels=1, num_classes=5,
        length=64, ud_config={"feature_channels": 8, "num_udl_layers": 1, "fem_heads": 2},
    )
    assert model(torch.randn(1, 1, 64)).shape == (1, 5)


def test_detailed_forward_exports_one_uncertainty_row_per_classification_window():
    x = np.random.default_rng(2).normal(size=(3, 1, 64)).astype(np.float32)
    ds = WindowedSet(x, np.array([0, 1, 2]), pd.DataFrame(index=range(3)), split="test")
    model = build_model(
        "udnet_caresnet", in_channels=1, num_classes=5, length=64,
        ud_config={"feature_channels": 8, "num_udl_layers": 1, "fem_heads": 2,
                   "eval_mc_samples": 2},
    )
    logits, labels, details = forward_logits_with_details(
        model, make_loader(ds, 2, False), torch.device("cpu"),
    )
    assert logits.shape == (3, 5)
    assert labels.tolist() == [0, 1, 2]
    assert set(details) == {
        "reconstruction_aleatoric", "reconstruction_epistemic",
        "reconstruction_total", "diagnosis_raw_weight",
    }
    assert all(values.shape == (3,) for values in details.values())
    assert np.isfinite(np.column_stack(list(details.values()))).all()

