"""A hand-written stand-in for ``anthropic.Anthropic`` that records requests."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import httpx2
import numpy as np

from vlm_consensus.domain import InspectionImage
from vlm_consensus.providers.claude import BoxPrediction, DetectionList

REQUEST = httpx2.Request("POST", "https://example.invalid/v1/messages")


@dataclass
class FakeUsage:
    input_tokens: int
    output_tokens: int


@dataclass
class FakeResponse:
    parsed_output: object
    stop_reason: str = "end_turn"
    usage: FakeUsage = field(default_factory=lambda: FakeUsage(1000, 200))


class FakeMessages:
    def __init__(self, responses: list[object]) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    def parse(self, **kwargs: Any) -> object:
        self.requests.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class FakeClient:
    def __init__(self, *responses: object) -> None:
        self.messages = FakeMessages(list(responses))


def sample_image() -> InspectionImage:
    pixels = np.random.default_rng(4).random((24, 32, 3)).astype(np.float32)
    return InspectionImage("panel-1", pixels)


def detections(*preds: BoxPrediction) -> FakeResponse:
    return FakeResponse(DetectionList(detections=list(preds)))


def pred(x0: float, y0: float, x1: float, y1: float, conf: float = 0.8) -> BoxPrediction:
    return BoxPrediction(x_min=x0, y_min=y0, x_max=x1, y_max=y1, label="crack", confidence=conf)
