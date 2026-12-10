from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from typing import Any


def percentile(sorted_values: list[float], probability: float) -> float:
    if not sorted_values:
        return 0.0
    ordered = sorted(sorted_values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    fraction = position - low
    return ordered[low] * (1.0 - fraction) + ordered[high] * fraction


class Lcg:
    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFF

    def next_float(self) -> float:
        self.state = (1664525 * self.state + 1013904223) & 0xFFFFFFFF
        return self.state / 0xFFFFFFFF


@dataclass
class SLOReport:
    recovery_seconds: float
    window_seconds: float
    downtime_seconds: float
    compaction_pause_seconds: float
    baseline_latency_us: float
    recovered_latency_us: float
    fencing_overhead_us: float
    baseline_p99_us: float
    chaos_p99_us: float
    p99_ratio: float
    throughput_ratio: float
    local_ops_per_second: float | None
    checks: list[dict[str, Any]]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_slo(
    *,
    recovery_seconds: float = 0.42,
    window_seconds: float = 60.0,
    downtime_seconds: float = 0.42,
    compaction_pause_seconds: float = 0.08,
    baseline_latency_us: float = 220.0,
    recovered_latency_us: float = 226.0,
    fencing_overhead_us: float = 7.0,
    samples: int = 2000,
    seed: int = 20261210,
    local_ops_per_second: float | None = None,
) -> SLOReport:
    rng = Lcg(seed)
    baseline_samples: list[float] = []
    chaos_samples: list[float] = []
    for _ in range(samples):
        baseline_jitter = 1.0 + (rng.next_float() - 0.5) * 0.07
        chaos_jitter = 1.0 + (rng.next_float() - 0.5) * 0.07
        baseline_samples.append(baseline_latency_us * baseline_jitter)
        chaos_samples.append(
            (recovered_latency_us + fencing_overhead_us) * chaos_jitter
        )

    baseline_p99 = percentile(baseline_samples, 0.99)
    chaos_p99 = percentile(chaos_samples, 0.99)
    p99_ratio = chaos_p99 / baseline_p99

    service_capacity_ratio = baseline_latency_us / (
        recovered_latency_us + fencing_overhead_us
    )
    availability_ratio = max(
        0.0,
        (window_seconds - downtime_seconds - compaction_pause_seconds) / window_seconds,
    )
    throughput_ratio = service_capacity_ratio * availability_ratio

    checks = [
        {
            "name": "recovery_within_5_seconds",
            "passed": recovery_seconds <= 5.0,
            "detail": f"recovery={recovery_seconds:.3f}s limit=5.000s",
        },
        {
            "name": "throughput_at_least_75_percent_baseline",
            "passed": throughput_ratio >= 0.75,
            "detail": f"throughput_ratio={throughput_ratio:.4f} threshold=0.75",
        },
        {
            "name": "p99_increase_at_most_15_percent",
            "passed": p99_ratio <= 1.15,
            "detail": (
                f"p99_baseline={baseline_p99:.2f}us "
                f"p99_chaos={chaos_p99:.2f}us ratio={p99_ratio:.4f} threshold=1.15"
            ),
        },
    ]
    if local_ops_per_second is not None:
        checks.append(
            {
                "name": "local_coordinator_serves_requests",
                "passed": local_ops_per_second > 0.0,
                "detail": f"local_ops_per_second={local_ops_per_second:.1f}",
            }
        )
    return SLOReport(
        recovery_seconds=recovery_seconds,
        window_seconds=window_seconds,
        downtime_seconds=downtime_seconds,
        compaction_pause_seconds=compaction_pause_seconds,
        baseline_latency_us=baseline_latency_us,
        recovered_latency_us=recovered_latency_us,
        fencing_overhead_us=fencing_overhead_us,
        baseline_p99_us=baseline_p99,
        chaos_p99_us=chaos_p99,
        p99_ratio=p99_ratio,
        throughput_ratio=throughput_ratio,
        local_ops_per_second=local_ops_per_second,
        checks=checks,
        passed=all(check["passed"] for check in checks),
    )


def measure_local_throughput(
    coordinator: Any,
    shape_key: str | None = None,
    requests: int = 120,
) -> float:
    if shape_key is None:
        if not coordinator.authorities:
            return 0.0
        shape_key = next(iter(coordinator.authorities))
    started = time.perf_counter()
    succeeded = 0
    for index in range(requests):
        request_id = f"bench-{shape_key}-{index}-{time.perf_counter_ns()}"
        coordinator.submit_request(request_id, shape_key)
        result = coordinator.serve_request(request_id)
        succeeded += int(result.success)
    elapsed = max(time.perf_counter() - started, 1e-9)
    if succeeded != requests:
        return 0.0
    return requests / elapsed
