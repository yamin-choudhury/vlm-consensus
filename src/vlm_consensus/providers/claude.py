"""Claude adapters for detection and verification (optional ``claude`` extra).

The ``anthropic`` package is imported lazily, so the base install and the offline demo do
not need it. Structured output uses ``client.messages.parse(..., output_format=Model)``;
the SDK turns the Pydantic model into a JSON schema and validates the reply against it.

Ensemble runs cannot vary sampling temperature on current models, so run ``i`` uses
test-time augmentation instead: the image is mirrored (none, horizontal, vertical, both,
cycling with ``i``) and the returned boxes are mapped back. Disagreement between mirrored
views is a useful signal in its own right.

A refusal, or any reply without a usable structured answer, raises ``ProviderRefusal`` and
the pipeline routes the image (or the detection, for the verifier) to human review.
"""

from __future__ import annotations

import base64
import time
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field

from vlm_consensus.domain import Box, DefectClass, Detection, FloatImage, InspectionImage
from vlm_consensus.png import encode_png, to_uint8
from vlm_consensus.providers.base import (
    CallRecord,
    CostLedger,
    ProviderRefusal,
    RetryableError,
    RetryPolicy,
    VerifierVerdict,
    call_with_retry,
    cost_usd,
)

DEFAULT_MODEL = "claude-opus-5-5"
CLAUDE_PRICES_PER_MTOK: dict[str, tuple[float, float]] = {"claude-opus-5-5": (4.0, 20.0)}
RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504, 529})
_FLIPS = ((False, False), (True, False), (False, True), (True, True))

DETECT_INSTRUCTION = (
    "This is a photograph of a solar panel. Find every visible defect of these classes: "
    "crack (a thin line fracture across a cell), hotspot (a localised bright or discoloured "
    "spot), soiling (a patch of dirt, dust or droppings). For each defect give a tight "
    "bounding box as fractions of the image width and height (0 is the left or top edge, "
    "1 the right or bottom edge), its class, and your confidence from 0 to 1 that it is a "
    "real defect of that class. Ignore specular reflections. Return an empty list if the "
    "panel looks clean."
)


class BoxPrediction(BaseModel):
    x_min: float = Field(description="Left edge as a fraction of image width, 0 to 1")
    y_min: float = Field(description="Top edge as a fraction of image height, 0 to 1")
    x_max: float = Field(description="Right edge as a fraction of image width, 0 to 1")
    y_max: float = Field(description="Bottom edge as a fraction of image height, 0 to 1")
    label: Literal["crack", "hotspot", "soiling"]
    confidence: float = Field(description="Probability from 0 to 1 that the defect is real")


class DetectionList(BaseModel):
    detections: list[BoxPrediction]


class VerificationAnswer(BaseModel):
    confidence: float = Field(
        description="Probability from 0 to 1 that the boxed region shows the named defect"
    )


class UnusableResponse(ProviderRefusal):
    """The reply had no parsed answer (for example it was truncated); treated as a refusal."""


def _image_block(pixels: FloatImage) -> dict[str, Any]:
    data = base64.b64encode(encode_png(to_uint8(pixels))).decode("ascii")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


def _crop(image: InspectionImage, box: Box, pad: float = 0.5) -> FloatImage:
    height, width = image.pixels.shape[:2]
    padded = Box.clipped(
        box.x_min - pad * box.width,
        box.y_min - pad * box.height,
        box.x_max + pad * box.width,
        box.y_max + pad * box.height,
    )
    x0, x1 = (
        int(padded.x_min * width),
        max(int(padded.x_min * width) + 1, int(padded.x_max * width)),
    )
    y0, y1 = (
        int(padded.y_min * height),
        max(int(padded.y_min * height) + 1, int(padded.y_max * height)),
    )
    return image.pixels[y0:y1, x0:x1]


class _ClaudeCaller:
    """Shared request, retry, refusal and accounting logic."""

    def __init__(
        self,
        ledger: CostLedger,
        role: str,
        *,
        client: Any = None,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 16000,
        retry: RetryPolicy | None = None,
        prices_per_mtok: tuple[float, float] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if prices_per_mtok is None:
            if model not in CLAUDE_PRICES_PER_MTOK:
                raise ValueError(f"no price known for {model!r}; pass prices_per_mtok")
            prices_per_mtok = CLAUDE_PRICES_PER_MTOK[model]
        if client is None:
            import anthropic

            client = anthropic.Anthropic(max_retries=0)
        self._client = client
        self._ledger = ledger
        self._prices = prices_per_mtok
        self._retry = retry or RetryPolicy()
        self._sleep = sleep
        self.model = model
        self.max_tokens = max_tokens
        self.name = f"{model}/{role}"

    def _request(self, content: list[dict[str, Any]], output_format: type[BaseModel]) -> Any:
        import anthropic

        try:
            return self._client.messages.parse(
                model=self.model,
                max_tokens=self.max_tokens,
                messages=[{"role": "user", "content": content}],
                output_format=output_format,
            )
        except anthropic.APIConnectionError as exc:
            raise RetryableError(str(exc)) from exc
        except anthropic.APIStatusError as exc:
            if exc.status_code in RETRYABLE_STATUS:
                raise RetryableError(str(exc)) from exc
            raise

    def call(
        self, image_id: str, content: list[dict[str, Any]], output_format: type[BaseModel]
    ) -> Any:
        start = time.perf_counter()
        response = call_with_retry(
            lambda: self._request(content, output_format), self._retry, sleep=self._sleep
        )
        latency = time.perf_counter() - start
        usage = response.usage
        self._ledger.record(
            CallRecord(
                provider=self.name,
                latency_s=latency,
                input_tokens=int(usage.input_tokens),
                output_tokens=int(usage.output_tokens),
                cost_usd=cost_usd(int(usage.input_tokens), int(usage.output_tokens), self._prices),
                image_id=image_id,
            )
        )
        if response.stop_reason == "refusal":
            raise ProviderRefusal(f"{self.model} refused image {image_id}")
        parsed = response.parsed_output
        if not isinstance(parsed, output_format):
            raise UnusableResponse(
                f"{self.model} returned no structured answer for image {image_id} "
                f"(stop reason {response.stop_reason!r})"
            )
        return parsed


class ClaudeDetector:
    """Detection provider backed by Claude. Not exercised in CI; tested with a fake client."""

    def __init__(self, ledger: CostLedger, **kwargs: Any) -> None:
        self._caller = _ClaudeCaller(ledger, "detect", **kwargs)
        self.name = self._caller.name

    def detect(self, image: InspectionImage, *, run_index: int) -> list[Detection]:
        horizontal, vertical = _FLIPS[run_index % len(_FLIPS)]
        pixels = image.pixels
        if horizontal:
            pixels = pixels[:, ::-1]
        if vertical:
            pixels = pixels[::-1]
        content = [_image_block(pixels), {"type": "text", "text": DETECT_INSTRUCTION}]
        answer: DetectionList = self._caller.call(image.image_id, content, DetectionList)
        detections = []
        for p in answer.detections:
            box = Box.clipped(p.x_min, p.y_min, p.x_max, p.y_max)
            if box.area <= 0.0:
                continue
            detections.append(
                Detection(
                    box=box.flipped(horizontal=horizontal, vertical=vertical),
                    label=DefectClass(p.label),
                    confidence=min(1.0, max(0.0, p.confidence)),
                )
            )
        return detections


class ClaudeVerifier:
    """Verifier backed by Claude: sees the full image and a padded crop of the candidate."""

    def __init__(self, ledger: CostLedger, **kwargs: Any) -> None:
        self._caller = _ClaudeCaller(ledger, "verify", **kwargs)
        self.name = self._caller.name

    def verify(self, image: InspectionImage, detection: Detection) -> VerifierVerdict:
        b = detection.box
        text = (
            "The first image is a photograph of a solar panel; the second is a close-up crop "
            f"around a candidate region. Does the box x {b.x_min:.3f}-{b.x_max:.3f}, "
            f"y {b.y_min:.3f}-{b.y_max:.3f} (fractions of width and height) contain a "
            f"{detection.label.value} defect? Give your confidence from 0 to 1."
        )
        content = [
            _image_block(image.pixels),
            _image_block(_crop(image, b)),
            {"type": "text", "text": text},
        ]
        answer: VerificationAnswer = self._caller.call(image.image_id, content, VerificationAnswer)
        return VerifierVerdict(confidence=min(1.0, max(0.0, answer.confidence)))
