import importlib.util
from pathlib import Path

import numpy as np
import torch


spec = importlib.util.spec_from_file_location("fusion027", Path(__file__).resolve().parents[1] / "hierarchical_fusion.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_soft_partition_and_hard_control():
    g = np.array([.42, .8])
    qt = np.array([[.05, .05, .9], [.2, .7, .1]])
    qw = np.array([[.55, .45], [.6, .4]])
    soft = mod.fuse_soft(g, qt, qw)
    hard = mod.fuse_hard(g, qt, qw)
    assert np.allclose(soft.sum(1), 1)
    assert np.allclose(soft[:, [1, 2, 4]].sum(1), g)
    assert soft[0].argmax() == 4
    assert hard[0].argmax() == 0
    assert mod.coarse_error_propagation_audit([4, 2], g, soft, hard)["soft_recovers_coarse_error"] == 1


def _load(name):
    path = Path(__file__).resolve().parents[1] / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_all_heads_shapes_attention_and_gradients():
    heads = _load("waveform_heads")
    x = torch.randn(2, 192, 64)
    for name, cls in heads.HEADS.items():
        model = cls()
        out = model(x)
        assert out.shape == (2, 2), name
        out.sum().backward()
        assert any(p.grad is not None for p in model.parameters())
    attn = heads.AttnPoolHead().weights(x)
    assert torch.allclose(attn.sum(-1), torch.ones(2, 1))


def test_group2_loss_masking():
    heads = _load("waveform_heads")
    logits = torch.randn(3, 2, requires_grad=True)
    loss = heads.group2_loss(logits, torch.tensor([1, 2, 4]))
    loss.backward()
    assert torch.equal(logits.grad, torch.zeros_like(logits))


def test_physics_specialization_labels_and_probs():
    physics = _load("physics_specialized")
    rng = np.random.default_rng(0)
    x = rng.random((30, 60))
    y = np.tile(np.arange(5), 6)
    coarse = physics.fit_coarse(x, y)
    tooth = physics.fit_tooth3(x, y)
    assert coarse.classes_.tolist() == [0, 1]
    assert tooth.classes_.tolist() == [1, 2, 4]
    assert np.allclose(tooth.predict_proba(physics.transform(x)).sum(1), 1)


def test_freeze_and_multitask_gradient():
    heads = _load("waveform_heads")
    from windgear.models import build_model
    backbone = build_model("caresnet", in_channels=1, num_classes=5, length=4096)
    model = heads.MultiTaskCAResNet(backbone, "gap")
    heads.configure_trainable(model, "B_last")
    assert all(not p.requires_grad for p in model.backbone.stem.parameters())
    assert all(not p.requires_grad for p in model.backbone.stage1.parameters())
    assert all(not p.requires_grad for p in model.backbone.stage2.parameters())
    assert any(p.requires_grad for p in model.backbone.stage3[-1].parameters())
    heads.configure_trainable(model, "C")
    model.eval()
    z5, z2 = model(torch.randn(2, 1, 4096))
    assert z5.shape == (2, 5) and z2.shape == (2, 2)
    loss = heads.multitask_loss(z5, z2, torch.tensor([1, 4]))
    loss.backward()
    assert model.backbone.fc.weight.grad is not None
    assert all(p.grad is None or torch.equal(p.grad, torch.zeros_like(p.grad)) for p in model.head2.parameters())


def test_real_fold_manifest_and_checkpoint():
    import json
    root = Path(__file__).resolve().parents[2]
    for fold, speed in enumerate([20, 25, 30, 35]):
        folder = root / f"015/b/outputs_40/pipeline/oof/fold_{fold}"
        m = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        assert len(m["train_files"]) == 15 and len(m["held_files"]) == 5
        assert not (set(m["train_files"]) & set(m["held_files"]))
        assert all(name.endswith(f"_{speed}.MAT") for name in m["held_files"])
        assert (folder / "stage_a_best.pt").exists()
