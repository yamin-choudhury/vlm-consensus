"""Claude adapter tests against a hand-written fake client (no network, no credentials)."""

from __future__ import annotations

import base64
from typing import Any

import anthropic
import httpx2
import numpy as np
import pytest

from tests.fake_claude import REQUEST, FakeClient, FakeResponse, detections, pred, sample_image
from vlm_consensus.cascade import VerifierCascade
from vlm_consensus.domain import Box, DefectClass, Detection
from vlm_consensus.pipeline import InspectionPipeline, PipelineConfig
from vlm_consensus.png import decode_png, png_dimensions, to_uint8
from vlm_consensus.providers.base import CostLedger, ProviderRefusal, RetryPolicy
from vlm_consensus.providers.claude import (
    ClaudeDetector,
    ClaudeVerifier,
    DetectionList,
    UnusableResponse,
    VerificationAnswer,
)
from vlm_consensus.routing import RoutingThresholds, route_image


def _decoded(block: dict[str, Any]) -> np.ndarray[Any, Any]:
    assert block["type"] == "image"
    assert block["source"]["type"] == "base64"
    assert block["source"]["media_type"] == "image/png"
    return decode_png(base64.b64decode(block["source"]["data"]))


def test_detect_request_shape_and_parsing() -> None:
    client = FakeClient(detections(pred(0.1, 0.2, 0.3, 0.4)))
    ledger = CostLedger()
    detector = ClaudeDetector(ledger, client=client)
    image = sample_image()
    (det,) = detector.detect(image, run_index=0)
    (request,) = client.messages.requests
    assert request["model"] == "claude-opus-5-5"
    assert request["max_tokens"] == 16000
    assert request["output_format"] is DetectionList
    assert not {"temperature", "top_p", "top_k"} & request.keys()
    (message,) = request["messages"]
    assert message["role"] == "user"
    image_block, text_block = message["content"]
    assert np.array_equal(_decoded(image_block), to_uint8(image.pixels))
    assert text_block["type"] == "text"
    assert "solar panel" in text_block["text"]
    assert det == Detection(Box(0.1, 0.2, 0.3, 0.4), DefectClass.CRACK, 0.8)


@pytest.mark.parametrize(
    ("run_index", "expected"),
    [
        (1, (0.7, 0.2, 0.9, 0.4)),
        (2, (0.1, 0.6, 0.3, 0.8)),
        (3, (0.7, 0.6, 0.9, 0.8)),
        (4, (0.1, 0.2, 0.3, 0.4)),
    ],
)
def test_runs_use_mirrored_views_and_map_boxes_back(
    run_index: int, expected: tuple[float, ...]
) -> None:
    client = FakeClient(detections(pred(0.1, 0.2, 0.3, 0.4)))
    image = sample_image()
    (det,) = ClaudeDetector(CostLedger(), client=client).detect(image, run_index=run_index)
    assert det.box.as_tuple() == pytest.approx(expected)
    sent = _decoded(client.messages.requests[0]["messages"][0]["content"][0])
    flipped = image.pixels
    if run_index % 4 in (1, 3):
        flipped = flipped[:, ::-1]
    if run_index % 4 in (2, 3):
        flipped = flipped[::-1]
    assert np.array_equal(sent, to_uint8(np.ascontiguousarray(flipped)))


def test_model_output_is_sanitised() -> None:
    client = FakeClient(detections(pred(0.4, 0.5, -0.2, 1.3, conf=1.4), pred(0.5, 0.5, 0.5, 0.9)))
    (det,) = ClaudeDetector(CostLedger(), client=client).detect(sample_image(), run_index=0)
    assert det.box.as_tuple() == (0.0, 0.5, 0.4, 1.0)
    assert det.confidence == 1.0


def test_cost_comes_from_usage_and_the_price_table() -> None:
    ledger = CostLedger()
    ClaudeDetector(ledger, client=FakeClient(detections())).detect(sample_image(), run_index=0)
    (record,) = ledger.records
    assert record.provider == "claude-opus-5-5/detect"
    assert (record.input_tokens, record.output_tokens) == (1000, 200)
    assert record.cost_usd == pytest.approx(1000 * 4 / 1e6 + 200 * 20 / 1e6)
    assert record.image_id == "panel-1"


def test_refusal_raises_and_is_still_billed() -> None:
    ledger = CostLedger()
    client = FakeClient(FakeResponse(parsed_output=None, stop_reason="refusal"))
    with pytest.raises(ProviderRefusal, match="refused"):
        ClaudeDetector(ledger, client=client).detect(sample_image(), run_index=0)
    assert ledger.calls() == 1


def test_missing_structured_output_is_unusable() -> None:
    client = FakeClient(FakeResponse(parsed_output=None, stop_reason="max_tokens"))
    with pytest.raises(UnusableResponse, match="max_tokens"):
        ClaudeDetector(CostLedger(), client=client).detect(sample_image(), run_index=0)


def test_transient_errors_are_retried_and_others_are_not() -> None:
    overloaded = anthropic.APIStatusError(
        "overloaded", response=httpx2.Response(529, request=REQUEST), body=None
    )
    client = FakeClient(
        anthropic.APIConnectionError(request=REQUEST), overloaded, detections(pred(0, 0, 1, 1))
    )
    sleeps: list[float] = []
    detector = ClaudeDetector(
        CostLedger(), client=client, retry=RetryPolicy(max_attempts=3), sleep=sleeps.append
    )
    assert len(detector.detect(sample_image(), run_index=0)) == 1
    assert len(sleeps) == 2
    bad = anthropic.APIStatusError(
        "bad request", response=httpx2.Response(400, request=REQUEST), body=None
    )
    failing = ClaudeDetector(CostLedger(), client=FakeClient(bad), sleep=sleeps.append)
    with pytest.raises(anthropic.APIStatusError):
        failing.detect(sample_image(), run_index=0)
    assert len(sleeps) == 2


def test_unknown_model_needs_explicit_prices() -> None:
    with pytest.raises(ValueError, match="no price"):
        ClaudeDetector(CostLedger(), client=FakeClient(), model="some-other-model")
    detector = ClaudeDetector(
        CostLedger(), client=FakeClient(), model="some-other-model", prices_per_mtok=(1.0, 2.0)
    )
    assert detector.name == "some-other-model/detect"


def test_verifier_sends_image_and_crop_and_returns_confidence() -> None:
    client = FakeClient(FakeResponse(VerificationAnswer(confidence=1.7)))
    ledger = CostLedger()
    verifier = ClaudeVerifier(ledger, client=client)
    detection = Detection(Box(0.25, 0.25, 0.5, 0.5), DefectClass.SOILING, 0.6)
    assert verifier.verify(sample_image(), detection).confidence == 1.0
    (request,) = client.messages.requests
    assert request["output_format"] is VerificationAnswer
    full, crop, text = request["messages"][0]["content"]
    assert _decoded(full).shape == (24, 32, 3)
    width, height = png_dimensions(base64.b64decode(crop["source"]["data"]))
    assert (width, height) == (16, 12)
    assert "soiling" in text["text"]
    assert ledger.records[0].provider == "claude-opus-5-5/verify"


def test_detector_refusal_routes_the_image_to_human_review() -> None:
    client = FakeClient(FakeResponse(parsed_output=None, stop_reason="refusal"))
    pipeline = InspectionPipeline(
        PipelineConfig(name="claude", n_runs=3), ClaudeDetector(CostLedger(), client=client)
    )
    scored = pipeline.score_image(sample_image())
    routed = route_image(scored, RoutingThresholds.review_everything())
    assert routed.refused
    assert routed.route.value == "human_review"


def test_verifier_refusal_routes_the_detection_to_human_review() -> None:
    symmetric = pred(0.3, 0.1, 0.7, 0.4, 0.9)  # unchanged by the horizontal flip of run 1
    detector_client = FakeClient(*[detections(symmetric)] * 2)
    verifier_client = FakeClient(FakeResponse(parsed_output=None, stop_reason="refusal"))
    ledger = CostLedger()
    pipeline = InspectionPipeline(
        PipelineConfig(name="claude", n_runs=2, use_cascade=True),
        ClaudeDetector(ledger, client=detector_client),
        cascade=VerifierCascade(ClaudeVerifier(ledger, client=verifier_client), None),
    )
    scored = pipeline.score_image(sample_image())
    (det,) = scored.detections
    assert det.score is None
    thresholds = RoutingThresholds.model_validate(
        {
            "target_precision": 0.9,
            "per_class": {c.value: {"accept": 0.0, "reject": 0.0} for c in DefectClass},
        }
    )
    assert route_image(scored, thresholds).detections[0].route.value == "human_review"
