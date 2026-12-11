"""027 probability-preserving hierarchical fusion."""
import numpy as np


def fuse_soft(g1, q_tooth, q_w2):
    g1 = np.asarray(g1, dtype=float).reshape(-1)
    qt = np.asarray(q_tooth, dtype=float)
    qw = np.asarray(q_w2, dtype=float)
    if qt.shape != (len(g1), 3) or qw.shape != (len(g1), 2):
        raise ValueError("expected g1 [N], q_tooth [N,3], q_w2 [N,2]")
    if not np.isfinite(g1).all() or ((g1 < 0) | (g1 > 1)).any():
        raise ValueError("invalid coarse probabilities")
    for q in (qt, qw):
        if not np.isfinite(q).all() or (q < 0).any() or not np.allclose(q.sum(1), 1):
            raise ValueError("invalid conditional probabilities")
    p = np.zeros((len(g1), 5), dtype=float)
    p[:, [1, 2, 4]] = g1[:, None] * qt
    p[:, [0, 3]] = (1 - g1)[:, None] * qw
    return p


def fuse_hard(g1, q_tooth, q_w2):
    return fuse_soft((np.asarray(g1) >= .5).astype(float), q_tooth, q_w2)


def coarse_error_propagation_audit(y_true, g1, pred_soft, pred_hard):
    y = np.asarray(y_true)
    z = np.isin(y, [1, 2, 4])
    routed = np.asarray(g1) >= .5
    soft = np.asarray(pred_soft).argmax(1)
    hard = np.asarray(pred_hard).argmax(1)
    return {"g1_to_g2": int((z & ~routed).sum()),
            "g2_to_g1": int((~z & routed).sum()),
            "soft_recovers_coarse_error": int(((z != routed) & (soft == y)).sum()),
            "hard_recovers_coarse_error": int(((z != routed) & (hard == y)).sum())}
