"""不确定性层：概率、熵、校准、阈值与评价。"""
from windgear.uncertainty.scores import (
    softmax_np,
    entropy_from_probs,
    msp_from_probs,
    margin_from_probs,
    uncertainty_score,
    UNCERTAINTY_METHODS,
)
from windgear.uncertainty.temperature import TemperatureScaler, fit_temperature
from windgear.uncertainty.metrics import (
    classification_metrics,
    calibration_metrics,
    risk_coverage_curve,
    aurc,
    auroc_error,
    auprc_error,
    risk_at_coverages,
)
from windgear.uncertainty.decision import select_threshold, apply_threshold
from windgear.uncertainty.evaluator import evaluate_uncertainty

__all__ = [
    "softmax_np", "entropy_from_probs", "msp_from_probs", "margin_from_probs",
    "uncertainty_score", "UNCERTAINTY_METHODS",
    "TemperatureScaler", "fit_temperature",
    "classification_metrics", "calibration_metrics", "risk_coverage_curve",
    "aurc", "auroc_error", "auprc_error", "risk_at_coverages",
    "select_threshold", "apply_threshold", "evaluate_uncertainty",
]
