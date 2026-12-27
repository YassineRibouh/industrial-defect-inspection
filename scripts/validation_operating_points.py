"""Verify frozen validation predictions and measure false rejects at full recall."""

import csv
import math
from pathlib import Path

from sklearn.metrics import roc_auc_score


def read(path: Path) -> list[dict[str, str]]:
    """Load CSV records without changing path or category order."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def operating_point(
    rows: list[dict[str, str]], field: str, *, allowed_misses: int = 0
) -> dict[str, float]:
    """Use the highest threshold within the miss budget, flagging scores on ties."""
    positives = [float(r[field]) for r in rows if r["label"] == "anomaly"]
    negatives = [float(r[field]) for r in rows if r["label"] == "normal"]
    if (
        not positives
        or not negatives
        or not all(map(math.isfinite, positives + negatives))
    ):
        raise ValueError("Missing class or nonfinite score")
    if not 0 <= allowed_misses < len(positives):
        raise ValueError("Allowed misses must leave at least one defect caught")
    threshold = sorted(positives)[allowed_misses]
    rejects = sum(x >= threshold for x in negatives)
    return dict(
        threshold=threshold,
        defects_caught=sum(x >= threshold for x in positives),
        defects=len(positives),
        false_rejects=rejects,
        normals=len(negatives),
        false_reject_rate=rejects / len(negatives),
        image_auroc=float(
            roc_auc_score(
                [r["label"] == "anomaly" for r in rows], [float(r[field]) for r in rows]
            )
        ),
    )
