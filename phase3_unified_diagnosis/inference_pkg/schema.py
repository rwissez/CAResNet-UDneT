"""Versioned input/output schema (schema_v1.0.0) for frontend WindGear Agent integration."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = "1.0.0"
MODEL_ID = "hier-soip-unified-wt-planetary"
MODEL_VERSION = "1.0.0"
CLASS_ORDER = ("healthy", "broken", "missing_tooth", "root_crack", "wear")


@dataclass
class InferenceReport:
    schema_version: str
    run_id: str
    model_id: str
    model_version: str
    input_metadata: dict[str, Any]
    window_predictions: dict[str, Any]
    record_probabilities: dict[str, float]
    predicted_class: str
    predictive_uncertainty: dict[str, Any]
    parameter_uncertainty: dict[str, Any]
    branch_disagreement: dict[str, Any]
    record_risk: dict[str, Any]
    warnings: list[str]
    agent_action: str
    decision_evidence: dict[str, Any]
    processing_time: dict[str, float]
    limitations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
