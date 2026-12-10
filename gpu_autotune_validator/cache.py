from __future__ import annotations

from dataclasses import dataclass

from .bounded import BoundedMap
from .models import KernelConfig, ShapeIdentity


@dataclass(frozen=True)
class CachedPlanRecord:
    cache_key: str
    env_digest: str
    shape_digest: str
    shape_key: str
    shape: ShapeIdentity
    config: KernelConfig
    plan_id: str
    generation_id: str
    validation_digest: str
    accepted_tick: int

    @property
    def memory_bytes(self) -> int:
        return 512 + self.config.artifact_bytes


class PlanCache:
    """Bounded on-disk-style cache of accepted plans.

    The cache itself never decides validity. A restored record is usable only
    when environment and shape digests match the current tenure exactly.
    """

    def __init__(self, max_entries: int = 128, max_bytes: int = 8 * 1024 * 1024) -> None:
        self.records_map = BoundedMap[CachedPlanRecord](
            "persistent-plan-cache", max_entries, max_bytes
        )

    def put(self, record: CachedPlanRecord) -> None:
        self.records_map.put(record.cache_key, record, byte_size=record.memory_bytes)

    def records(self) -> list[CachedPlanRecord]:
        return list(self.records_map.values())

    def matching(self, env_digest: str, shape_digest: str) -> list[CachedPlanRecord]:
        return [
            record
            for record in self.records()
            if record.env_digest == env_digest and record.shape_digest == shape_digest
        ]

    def prune_mismatch(self, env_digest: str) -> int:
        removed = 0
        for key in list(self.records_map):
            record = self.records_map[key]
            if record.env_digest != env_digest:
                del self.records_map[key]
                removed += 1
        return removed

    def clear(self) -> None:
        self.records_map.clear()

    def __len__(self) -> int:
        return len(self.records_map)

    def usage(self) -> dict[str, int]:
        return {"entries": len(self.records_map), "bytes": self.records_map.total_bytes}
