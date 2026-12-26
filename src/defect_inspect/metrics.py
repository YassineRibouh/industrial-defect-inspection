"""Image and localization metrics for validation at model-input resolution."""

import numpy as np
from scipy.ndimage import label
from sklearn.metrics import auc, roc_auc_score, roc_curve
from torch import Tensor


def validation_metrics(
    labels: Tensor, scores: Tensor, masks: Tensor, maps: Tensor
) -> dict[str, float]:
    """Compute AUROCs and normalized per-region overlap up to 30% background FPR."""
    if masks.ndim != 3 or masks.shape != maps.shape or len(labels) != len(masks):
        raise ValueError("Expected matching [B,H,W] masks and maps and B labels")
    target = masks.detach().cpu().numpy().astype(bool)
    heat = maps.detach().cpu().numpy().ravel()
    # Unit background weights measure global FPR. Each connected defect has
    # total weight one, so weighted TPR is mean per-region overlap.
    weights = np.ones(target.shape, dtype=np.float64)
    for mask, weight in zip(target, weights, strict=True):
        regions, _ = label(mask, structure=np.ones((3, 3)))
        areas = np.bincount(regions.ravel())
        weight[mask] = 1.0 / areas[regions[mask]]
    fpr, pro, _ = roc_curve(target.ravel(), heat, sample_weight=weights.ravel())
    limit = 0.30
    end = fpr.searchsorted(limit, side="right")
    x, y = fpr[:end], pro[:end]
    if x[-1] < limit:
        x = np.append(x, limit)
        y = np.append(y, np.interp(limit, fpr, pro))
    return {
        "image_auroc": float(
            roc_auc_score(labels.detach().cpu(), scores.detach().cpu())
        ),
        "pixel_auroc": float(roc_auc_score(target.ravel(), heat)),
        "aupro_30": float(auc(x, y) / limit),
    }
