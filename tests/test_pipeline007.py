"""Behavioral contracts for the three-stage diagnostic pipeline."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "007"))
from pipeline_model import CorrectionBranch, LocalGate, envelope_descriptors, error_targets
from pipeline_data import speed_folds
from pipeline_eval import paired_transitions


def test_correction_starts_as_identity_and_can_receive_gradient():
    branch = CorrectionBranch(8, 10)
    raw = torch.randn(3, 8, 16)
    delta = branch(raw, torch.randn(3, 10))
    torch.testing.assert_close(raw + delta, raw)
    head = torch.nn.Linear(8 * 16, 5)
    torch.nn.functional.cross_entropy(head((raw + delta).flatten(1)), torch.tensor([0, 1, 2])).backward()
    assert branch.output.weight.grad.abs().sum() > 0


def test_gate_has_local_shape_and_real_gradients():
    gate = LocalGate(8)
    raw, delta = torch.randn(2, 8, 16), torch.randn(2, 8, 16)
    weights = gate(raw, delta, torch.tensor([0.1, 0.9]))
    assert weights.shape == raw.shape
    assert bool(((weights > 0) & (weights < 1)).all())
    (raw + weights * delta).square().mean().backward()
    assert gate.net[-1].weight.grad.abs().sum() > 0


def test_error_targets_flag_high_confidence_wrong_prediction():
    logits = torch.tensor([[10., -10.], [-10., 10.]])
    torch.testing.assert_close(error_targets(logits, torch.tensor([1, 1])), torch.tensor([1., 0.]))


def test_envelope_descriptor_detects_amplitude_modulation_and_ignores_gain():
    sample_rate, length, speed = 48000, 8192, 25.0
    t = torch.arange(length) / sample_rate
    x = ((1 + 0.8 * torch.cos(2 * torch.pi * 3 * speed * t)) *
         torch.cos(2 * torch.pi * 3000 * t))[None, None]
    d = envelope_descriptors(x, torch.tensor([speed]), sample_rate)
    assert d.shape == (1, 10)
    assert int(d[0, :8].argmax()) == 2
    torch.testing.assert_close(d, envelope_descriptors(x * 4, torch.tensor([speed]), sample_rate), atol=1e-5, rtol=1e-5)


def test_oof_splits_never_train_on_held_file():
    meta = pd.DataFrame({"file": ["a", "a", "b", "b"], "speed": [20, 20, 25, 25]})
    folds = speed_folds(meta)
    assert len(folds) == 2
    for train, held in folds:
        assert not set(meta.iloc[train].file) & set(meta.iloc[held].file)
    assert sorted(np.concatenate([held for _, held in folds]).tolist()) == [0, 1, 2, 3]


def test_paired_comparison_matches_ids_and_reports_harm():
    a = pd.DataFrame({"sample_id": ["a", "b"], "y_true": [0, 1], "pred": [1, 1]})
    b = pd.DataFrame({"sample_id": ["b", "a"], "y_true": [1, 0], "pred": [0, 0]})
    got = paired_transitions(a, b)
    assert got == {"wrong_to_right": 1, "right_to_wrong": 1, "both_right": 0, "both_wrong": 0}
    with pytest.raises(ValueError):
        paired_transitions(a, b.iloc[:1])
