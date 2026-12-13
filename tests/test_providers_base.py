from __future__ import annotations

import asyncio
import random
import threading
import time

import pytest
from hypothesis import given
from hypothesis import strategies as st

from vlm_consensus.providers.base import (
    CallRecord,
    CostLedger,
    RetryableError,
    RetryPolicy,
    VerifierVerdict,
    call_with_retry,
    cost_usd,
    map_bounded,
)


class Flaky:
    def __init__(self, failures: int, error: type[Exception] = RetryableError) -> None:
        self.failures = failures
        self.error = error
        self.calls = 0

    def __call__(self) -> str:
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error("transient")
        return "ok"


def test_retry_succeeds_after_transient_failures_with_growing_delays() -> None:
    sleeps: list[float] = []
    policy = RetryPolicy(max_attempts=5, base_delay_s=1.0, max_delay_s=100.0)
    fn = Flaky(failures=3)
    assert call_with_retry(fn, policy, sleep=sleeps.append, rng=random.Random(0)) == "ok"
    assert fn.calls == 4
    assert len(sleeps) == 3
    for attempt, delay in enumerate(sleeps):
        cap = 2.0**attempt
        assert cap / 2 <= delay <= cap


def test_retry_gives_up_after_max_attempts() -> None:
    sleeps: list[float] = []
    fn = Flaky(failures=10)
    with pytest.raises(RetryableError):
        call_with_retry(fn, RetryPolicy(max_attempts=3), sleep=sleeps.append)
    assert fn.calls == 3
    assert len(sleeps) == 2


def test_non_retryable_errors_propagate_immediately() -> None:
    sleeps: list[float] = []
    fn = Flaky(failures=1, error=KeyError)
    with pytest.raises(KeyError):
        call_with_retry(fn, RetryPolicy(), sleep=sleeps.append)
    assert fn.calls == 1
    assert sleeps == []


@given(st.integers(0, 20), st.integers(0, 2**32))
def test_backoff_delay_is_jittered_within_the_capped_window(attempt: int, seed: int) -> None:
    policy = RetryPolicy(base_delay_s=0.5, max_delay_s=8.0)
    cap = min(8.0, 0.5 * 2.0**attempt)
    assert cap / 2 <= policy.delay(attempt, random.Random(seed)) <= cap


def test_map_bounded_caps_concurrency_and_keeps_order() -> None:
    active = peak = 0
    lock = threading.Lock()

    def work(x: int) -> int:
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.01)
        with lock:
            active -= 1
        return x * x

    out = asyncio.run(map_bounded(list(range(12)), work, max_concurrency=3))
    assert out == [x * x for x in range(12)]
    assert 1 <= peak <= 3


def test_map_bounded_propagates_errors_and_validates_cap() -> None:
    def boom(x: int) -> int:
        raise RuntimeError(str(x))

    with pytest.raises(RuntimeError):
        asyncio.run(map_bounded([1, 2], boom, max_concurrency=2))
    with pytest.raises(ValueError, match="at least 1"):
        asyncio.run(map_bounded([1], boom, max_concurrency=0))


def _record(provider: str, image: str, latency: float, cost: float = 0.01) -> CallRecord:
    return CallRecord(provider, latency, 100, 10, cost, image)


def test_ledger_totals_and_critical_path() -> None:
    ledger = CostLedger()
    ledger.record(_record("det", "a", 2.0))
    ledger.record(_record("det", "a", 3.0))
    ledger.record(_record("ver", "a", 0.5))
    ledger.record(_record("det", "b", 1.0, cost=0.02))
    assert ledger.calls() == 4
    assert ledger.calls("det") == 3
    assert ledger.total_cost() == pytest.approx(0.05)
    assert ledger.total_cost("det") == pytest.approx(0.04)
    assert ledger.critical_path_latency() == {"a": 3.5, "b": 1.0}


def test_ledger_is_thread_safe() -> None:
    ledger = CostLedger()

    def add() -> None:
        for _ in range(500):
            ledger.record(_record("p", "x", 0.1))

    threads = [threading.Thread(target=add) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert ledger.calls() == 4000


def test_cost_and_verdict_validation() -> None:
    assert cost_usd(1_000_000, 500_000, (4.0, 20.0)) == pytest.approx(14.0)
    with pytest.raises(ValueError, match="confidence"):
        VerifierVerdict(confidence=-0.1)
