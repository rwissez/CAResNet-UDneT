"""Load final_model.pt for all three inference stages without training labels."""
import sys
from pathlib import Path
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from windgear.models import build_model
from pipeline_model import CorrectionBranch, ReliabilityHead, LocalGate, envelope_descriptors, decision_features


class DiagnosticPipeline(nn.Module):
    def __init__(self, checkpoint, device="cpu"):
        super().__init__()
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        self.cfg = state["cfg"]
        self.backbone = build_model("caresnet", in_channels=1, num_classes=5, dropout=0., width_mult=1.,
                                    head="flatten", length=self.cfg["data"]["window_length"])
        self.correction, self.risk, self.gate = CorrectionBranch(), ReliabilityHead(), LocalGate()
        for key, module in (("backbone", self.backbone), ("correction", self.correction), ("risk", self.risk), ("gate", self.gate)):
            module.load_state_dict(state[key], strict=True)
        self.to(device).eval()

    @torch.no_grad()
    def forward(self, normalized_windows, nominal_speed_hz):
        """Input uses checkpoint normalization; speed must be known, not inferred from labels."""
        raw = self.backbone.forward_feature_map(normalized_windows)
        descriptor = envelope_descriptors(normalized_windows, nominal_speed_hz, self.cfg["data"]["sample_rate"])
        delta = self.correction(raw, descriptor)
        a = self.backbone.fc(raw.flatten(1))
        b = self.backbone.fc((raw+delta).flatten(1))
        risk = self.risk(decision_features(a, b, raw, delta)).sigmoid()
        gate = self.gate(raw, delta, risk)
        c = self.backbone.fc((raw+gate*delta).flatten(1))
        return {"logits_A": a, "logits_B": b, "logits_C": c, "estimated_base_error": risk,
                "gate": gate, "raw_features": raw, "correction": delta}
