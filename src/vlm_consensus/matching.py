"""Greedy one-to-one matching of predictions to ground truth (same class, IoU >= 0.5).

Predictions are visited in descending score order (unscored ones last, ties by input
order); each takes the unmatched same-class ground-truth box with the highest IoU, if that
IoU reaches the threshold. A second prediction on an already matched defect is a false
positive, so duplicates are penalised.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from vlm_consensus.domain import Box, DefectClass, GroundTruthDefect, iou

MATCH_IOU = 0.5


def match_predictions(
    predictions: Sequence[tuple[Box, DefectClass, float | None]],
    truths: Sequence[GroundTruthDefect],
    *,
    iou_threshold: float = MATCH_IOU,
) -> list[int | None]:
    """For each prediction, the index of the ground-truth defect it matched, or None."""

    def rank(i: int) -> tuple[float, int]:
        score = predictions[i][2]
        return (-score if score is not None else math.inf, i)

    order = sorted(range(len(predictions)), key=rank)
    taken: set[int] = set()
    matched: list[int | None] = [None] * len(predictions)
    for i in order:
        box, label, _ = predictions[i]
        best, best_iou = None, iou_threshold
        for j, truth in enumerate(truths):
            if j in taken or truth.label != label:
                continue
            overlap = iou(box, truth.box)
            if overlap >= best_iou:
                best, best_iou = j, overlap
        if best is not None:
            taken.add(best)
            matched[i] = best
    return matched
