"""Optional soft physical prior; caller must supply train-fitted boundary."""
import torch
from torch.nn import functional as F


def missing_tooth_prior_loss(logits, physical_response, boundary, class_index=2,
                             strength=0.1, softness=0.25):
    """Encourage consistency with measured fault-order evidence, never overwrite labels.

    `boundary` must be fitted only on training original files. This prior is binary
    missing-vs-rest and must not be interpreted as a wear classifier.
    """
    if logits.ndim != 2 or physical_response.shape != logits.shape[:1]:
        raise ValueError("one physical response per logit row is required")
    if softness <= 0 or strength < 0:
        raise ValueError("softness must be positive and strength nonnegative")
    if not bool(torch.isfinite(physical_response).all()):
        raise ValueError("nonfinite physical response")
    target = torch.sigmoid((physical_response - boundary) / softness).detach()
    binary_logits = logits[:, class_index] - torch.logsumexp(
        torch.cat((logits[:, :class_index], logits[:, class_index+1:]), 1), 1)
    return strength * F.binary_cross_entropy_with_logits(binary_logits, target)
