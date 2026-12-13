"""Merge N detection runs and keep a vote fraction for each merged box.

Clustering is union-find over every same-class pair with IoU >= threshold, i.e. the
connected components of the "overlaps enough" graph. It was chosen over greedy
score-ordered matching because the result does not depend on the order of the runs or of
the boxes within a run, which the property tests check. The cost is chaining: A-B and B-C
overlapping enough joins A and C even if they barely overlap. Through a single intermediate
box, two disjoint boxes can only be joined at a threshold of 0.5 or below (a box cannot
share more than half its area with each of two disjoint boxes); longer chains of
overlapping boxes can join boxes that are far apart. The demo does not measure how often
that happens; the median box limits the damage when it does.

For each cluster:

* vote fraction = number of distinct runs with a member in the cluster / N;
* merged box = coordinate-wise median of the members;
* mean confidence = mean of member confidences (``math.fsum``, so order-independent).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from vlm_consensus.domain import Box, DefectClass, Detection, iou


@dataclass(frozen=True, slots=True)
class MergedDetection:
    box: Box
    label: DefectClass
    vote_fraction: float
    mean_confidence: float
    n_members: int

    def as_detection(self, confidence: float | None = None) -> Detection:
        value = self.mean_confidence if confidence is None else confidence
        return Detection(box=self.box, label=self.label, confidence=value)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> None:
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.parent[max(ri, rj)] = min(ri, rj)


def merge_runs(
    runs: Sequence[Sequence[Detection]], *, iou_threshold: float = 0.5
) -> list[MergedDetection]:
    """Cluster detections from ``len(runs)`` runs; output is sorted deterministically."""
    if not runs:
        raise ValueError("need at least one run")
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("iou_threshold must lie in (0, 1]")
    members = [(run_index, d) for run_index, run in enumerate(runs) for d in run]
    uf = _UnionFind(len(members))
    for i in range(len(members)):
        for j in range(i + 1, len(members)):
            a, b = members[i][1], members[j][1]
            if a.label == b.label and iou(a.box, b.box) >= iou_threshold:
                uf.union(i, j)
    clusters: dict[int, list[tuple[int, Detection]]] = {}
    for i, member in enumerate(members):
        clusters.setdefault(uf.find(i), []).append(member)
    merged = []
    for group in clusters.values():
        coords = np.median(np.array([d.box.as_tuple() for _, d in group]), axis=0)
        merged.append(
            MergedDetection(
                box=Box.clipped(*(float(c) for c in coords)),
                label=group[0][1].label,
                vote_fraction=len({run_index for run_index, _ in group}) / len(runs),
                mean_confidence=math.fsum(d.confidence for _, d in group) / len(group),
                n_members=len(group),
            )
        )
    return sorted(
        merged,
        key=lambda m: (m.label.value, m.box.as_tuple(), -m.vote_fraction, m.mean_confidence),
    )
