"""Provider protocols, call accounting, retries and bounded concurrency.

Every provider call, simulated or real, appends a ``CallRecord`` to a ``CostLedger``. The
evaluation reads cost and latency only from the ledger, so simulated and real runs are
accounted for in exactly the same way.
"""

from __future__ import annotations

import asyncio
import random
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from vlm_consensus.domain import Detection, InspectionImage


class ProviderRefusal(Exception):  # noqa: N818 - a refusal is an outcome, not a programming error
    """The model declined to answer; the caller routes the image to human review."""


class RetryableError(Exception):
    """A transient failure (rate limit, overload, timeout) worth retrying."""


@dataclass(frozen=True, slots=True)
class CallRecord:
    provider: str
    latency_s: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    image_id: str


def cost_usd(input_tokens: int, output_tokens: int, prices_per_mtok: tuple[float, float]) -> float:
    """Cost of one call given (input, output) prices in USD per million tokens."""
    price_in, price_out = prices_per_mtok
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


class CostLedger:
    """Thread-safe append-only record of provider calls."""

    def __init__(self) -> None:
        self._records: list[CallRecord] = []
        self._lock = threading.Lock()

    def record(self, record: CallRecord) -> None:
        with self._lock:
            self._records.append(record)

    @property
    def records(self) -> tuple[CallRecord, ...]:
        with self._lock:
            return tuple(self._records)

    def total_cost(self, provider: str | None = None) -> float:
        return sum(r.cost_usd for r in self.records if provider is None or r.provider == provider)

    def calls(self, provider: str | None = None) -> int:
        return sum(1 for r in self.records if provider is None or r.provider == provider)

    def critical_path_latency(self) -> dict[str, float]:
        """Simulated or measured latency per image id if same-provider calls run in parallel.

        Ensemble runs are independent and so are per-detection verifications, so each
        provider stage costs its slowest call; stages run one after another.
        """
        slowest: dict[str, dict[str, float]] = {}
        for r in self.records:
            stages = slowest.setdefault(r.image_id, {})
            stages[r.provider] = max(stages.get(r.provider, 0.0), r.latency_s)
        return {image_id: sum(stages.values()) for image_id, stages in slowest.items()}


@dataclass(frozen=True, slots=True)
class VerifierVerdict:
    confidence: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must lie in [0, 1]: {self.confidence}")


class DetectionProvider(Protocol):
    name: str

    def detect(self, image: InspectionImage, *, run_index: int) -> list[Detection]: ...


class Verifier(Protocol):
    name: str

    def verify(self, image: InspectionImage, detection: Detection) -> VerifierVerdict: ...


class RetryPolicy(BaseModel):
    """Exponential backoff with equal jitter: delay is uniform in [cap/2, cap]."""

    model_config = ConfigDict(frozen=True)

    max_attempts: int = Field(default=4, ge=1)
    base_delay_s: float = Field(default=0.5, gt=0)
    max_delay_s: float = Field(default=8.0, gt=0)

    def delay(self, attempt: int, rng: random.Random) -> float:
        """Sleep before retry number ``attempt`` (0-based)."""
        cap = min(self.max_delay_s, self.base_delay_s * 2.0**attempt)
        return cap / 2.0 + rng.uniform(0.0, cap / 2.0)


def call_with_retry[T](
    fn: Callable[[], T],
    policy: RetryPolicy,
    *,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
) -> T:
    """Call ``fn``, retrying only ``RetryableError`` up to ``policy.max_attempts`` times."""
    jitter = rng or random.Random()
    for attempt in range(policy.max_attempts - 1):
        try:
            return fn()
        except RetryableError:
            sleep(policy.delay(attempt, jitter))
    return fn()


async def map_bounded[T, U](
    items: Sequence[T], fn: Callable[[T], U], *, max_concurrency: int
) -> list[U]:
    """Apply a blocking ``fn`` to every item in worker threads, at most N at a time.

    Results keep the input order. If a call raises, the exception propagates to the caller;
    calls already running in threads are not interrupted.
    """
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be at least 1")
    semaphore = asyncio.Semaphore(max_concurrency)

    async def one(item: T) -> U:
        async with semaphore:
            return await asyncio.to_thread(fn, item)

    tasks: list[Awaitable[U]] = [one(item) for item in items]
    return list(await asyncio.gather(*tasks))
