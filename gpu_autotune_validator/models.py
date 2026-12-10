from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=_json_default,
    )


def _json_default(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    if isinstance(value, tuple):
        return list(value)
    return str(value)


def short_digest(value: Any, length: int = 16) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()[:length]


class GenerationStatus(str, Enum):
    ACTIVE = "active"
    REVOKED = "revoked"
    CLOSED = "closed"


class JobState(str, Enum):
    QUEUED = "queued"
    COMPILING = "compiling"
    VALIDATING = "validating"
    DONE = "done"
    CANCELED = "canceled"
    FAILED = "failed"


class RequestStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    REJECTED = "rejected"


@dataclass(frozen=True)
class MemoryContract:
    version: int
    pool_generation: int
    alignment_bytes: int = 256
    max_workspace_bytes: int = 64 * 1024 * 1024

    @property
    def digest(self) -> str:
        return short_digest(asdict(self), 12)


@dataclass(frozen=True)
class EnvironmentFingerprint:
    device_instance_id: str
    device_incarnation: int
    driver_generation: int
    driver_version: str
    model_id: str
    model_version: str
    memory: MemoryContract

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["memory"] = asdict(self.memory)
        return data

    @property
    def digest(self) -> str:
        return short_digest(self.to_dict(), 16)

    def fence_material(self) -> dict[str, Any]:
        return {
            "device_instance_id": self.device_instance_id,
            "device_incarnation": self.device_incarnation,
            "driver_generation": self.driver_generation,
            "driver_version": self.driver_version,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "memory_contract": self.memory.version,
            "memory_pool_generation": self.memory.pool_generation,
        }


@dataclass(frozen=True)
class ShapeIdentity:
    name: str
    shape: tuple[int, ...]
    dtype: str = "float16"
    strides: tuple[int, ...] = ()
    alignment_bytes: int = 16
    operation: str = "affine"

    def __post_init__(self) -> None:
        if not self.shape or any(dim <= 0 for dim in self.shape):
            raise ValueError("shape dimensions must be positive")
        if not self.strides:
            strides: list[int] = []
            stride = 1
            for dim in reversed(self.shape):
                strides.append(stride)
                stride *= dim
            object.__setattr__(self, "strides", tuple(reversed(strides)))
        if len(self.strides) != len(self.shape):
            raise ValueError("strides must match shape rank")

    @property
    def num_elements(self) -> int:
        result = 1
        for dim in self.shape:
            result *= dim
        return result

    @property
    def key(self) -> str:
        return f"{self.operation}:{self.name}:{self.shape}:{self.dtype}:{self.strides}"

    @property
    def digest(self) -> str:
        return short_digest(
            {
                "operation": self.operation,
                "name": self.name,
                "shape": list(self.shape),
                "dtype": self.dtype,
                "strides": list(self.strides),
                "alignment": self.alignment_bytes,
            },
            16,
        )


@dataclass(frozen=True)
class KernelConfig:
    kernel_name: str
    tile_elements: int = 32
    vector_width: int = 4
    tail_guard: bool = True
    stride_aware: bool = True
    low_precision_accum: bool = False
    fast_math: bool = False
    latency_us: float = 220.0
    artifact_bytes: int = 4096
    workspace_bytes: int = 8192

    def __post_init__(self) -> None:
        if self.tile_elements < 1 or self.vector_width < 1:
            raise ValueError("tile and vector widths must be positive")
        if self.artifact_bytes < 0 or self.workspace_bytes < 0:
            raise ValueError("byte sizes must be non-negative")

    @property
    def digest(self) -> str:
        return short_digest(asdict(self), 16)

    def label(self) -> str:
        flags = []
        if not self.tail_guard:
            flags.append("no-tail-guard")
        if not self.stride_aware:
            flags.append("contiguous-only")
        if self.low_precision_accum:
            flags.append("low-precision-accum")
        if self.fast_math:
            flags.append("fast-math")
        suffix = "-" + "_".join(flags) if flags else "safe"
        return f"{self.kernel_name}/t{self.tile_elements}/v{self.vector_width}/{suffix}"


@dataclass
class DomainCheck:
    domain_id: str
    passed: bool
    max_abs_error: float
    max_rel_error: float
    missing_elements: int
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationReport:
    candidate_id: str
    candidate_digest: str
    completed: bool
    coverage_complete: bool
    passed: bool
    required_domain_ids: tuple[str, ...]
    run_domain_ids: tuple[str, ...]
    checks: list[DomainCheck] = field(default_factory=list)
    failure_reasons: list[str] = field(default_factory=list)
    started_tick: int = 0
    finished_tick: int = 0

    @property
    def digest(self) -> str:
        return short_digest(
            {
                "candidate_id": self.candidate_id,
                "candidate_digest": self.candidate_digest,
                "completed": self.completed,
                "coverage_complete": self.coverage_complete,
                "passed": self.passed,
                "required": list(self.required_domain_ids),
                "run": list(self.run_domain_ids),
                "checks": [check.to_dict() for check in self.checks],
            },
            16,
        )

    def gate_ok(self) -> bool:
        return (
            self.completed
            and self.coverage_complete
            and self.passed
            and bool(self.required_domain_ids)
            and set(self.required_domain_ids).issubset(set(self.run_domain_ids))
            and all(check.passed for check in self.checks)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "candidate_digest": self.candidate_digest,
            "report_digest": self.digest,
            "completed": self.completed,
            "coverage_complete": self.coverage_complete,
            "passed": self.passed,
            "gate_ok": self.gate_ok(),
            "required_domain_ids": list(self.required_domain_ids),
            "run_domain_ids": list(self.run_domain_ids),
            "checks": [check.to_dict() for check in self.checks],
            "failure_reasons": list(self.failure_reasons),
            "started_tick": self.started_tick,
            "finished_tick": self.finished_tick,
        }


@dataclass
class KernelCandidate:
    candidate_id: str
    shape_key: str
    config: KernelConfig
    created_tick: int
    source_digest: str = ""
    artifact: bytes | None = None
    compiled: bool = False
    validation: ValidationReport | None = None

    def __post_init__(self) -> None:
        if not self.source_digest:
            self.source_digest = self.config.digest

    @property
    def content_digest(self) -> str:
        return short_digest(
            {
                "candidate_id": self.candidate_id,
                "shape_key": self.shape_key,
                "config": self.config.digest,
                "source": self.source_digest,
            },
            16,
        )

    @property
    def memory_bytes(self) -> int:
        return 256 + (len(self.artifact) if self.artifact else 0)


@dataclass(frozen=True)
class ExecutionPlan:
    plan_id: str
    generation_id: str
    shape_key: str
    candidate_id: str
    config: KernelConfig
    environment_digest: str
    shape_digest: str
    validation_digest: str
    kernel_digest: str
    required_domains: tuple[str, ...]
    latency_us: float
    throughput_rps: float
    workspace_bytes: int
    memory_contract_version: int
    created_tick: int
    status: GenerationStatus = GenerationStatus.ACTIVE

    @property
    def cache_key(self) -> str:
        return f"{self.environment_digest}:{self.shape_digest}:{self.config.digest}"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["required_domains"] = list(self.required_domains)
        return data


@dataclass
class EnvironmentEpoch:
    epoch_id: int
    fingerprint: EnvironmentFingerprint
    fence_token: str
    created_tick: int
    status: GenerationStatus = GenerationStatus.ACTIVE
    reason: str = "initial"

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "fence_token": self.fence_token,
            "created_tick": self.created_tick,
            "status": self.status.value,
            "reason": self.reason,
            "fingerprint": self.fingerprint.to_dict(),
            "fingerprint_digest": self.fingerprint.digest,
        }


@dataclass
class ShapeAuthority:
    shape: ShapeIdentity
    env_epoch_id: int
    revision: int
    fence_token: str
    current_generation_id: str | None
    updated_tick: int
    status: GenerationStatus = GenerationStatus.ACTIVE


@dataclass
class ExecutionGeneration:
    generation_id: str
    shape_key: str
    env_epoch_id: int
    env_digest: str
    shape_digest: str
    revision: int
    fence_token: str
    candidate_id: str
    plan_id: str
    graph_id: str
    created_tick: int
    status: GenerationStatus = GenerationStatus.ACTIVE
    revoked_tick: int | None = None
    revoke_reason: str = ""

    def belongs_to(self, fingerprint: EnvironmentFingerprint, shape: ShapeIdentity) -> bool:
        return (
            self.env_digest == fingerprint.digest
            and self.shape_digest == shape.digest
        )


@dataclass
class TuningJob:
    job_id: str
    shape_key: str
    worker_id: str
    process_term: int
    worker_term: int
    env_epoch_id: int
    revision: int
    fence_token: str
    candidate_id: str
    config: KernelConfig
    started_tick: int
    state: JobState = JobState.QUEUED
    finished_tick: int | None = None
    cancel_reason: str = ""
    candidate: KernelCandidate | None = None


@dataclass
class CandidatePublication:
    job_id: str
    worker_id: str
    process_term: int
    worker_term: int
    shape_key: str
    env_epoch_id: int
    revision: int
    fence_token: str
    candidate: KernelCandidate
    report: ValidationReport
    published_tick: int


@dataclass
class PublishReceipt:
    accepted: bool
    action: str
    reason: str
    candidate_id: str
    generation_id: str | None = None
    plan_id: str | None = None
    graph_id: str | None = None
    old_generation_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WaitingRequest:
    request_id: str
    shape_key: str
    values: list[float]
    dtype: str = "float16"
    payload_bytes: int = 0
    enqueued_tick: int = 0
    attempts: int = 1
    status: RequestStatus = RequestStatus.QUEUED


@dataclass
class RunTicket:
    ticket_id: str
    request_id: str
    generation_id: str
    plan_id: str
    graph_id: str
    fence_token: str
    env_epoch_id: int
    revision: int
    shape_key: str
    input_buffer_id: str
    output_buffer_id: str
    started_tick: int
    status: str = "running"
    output_values: list[float] | None = None
    elapsed_us: float = 0.0


@dataclass
class RequestResult:
    request_id: str
    ticket_id: str
    generation_id: str
    plan_id: str
    graph_id: str
    output_buffer_id: str
    values: list[float]
    checksum: str
    elapsed_us: float
    success: bool = True
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "ticket_id": self.ticket_id,
            "generation_id": self.generation_id,
            "plan_id": self.plan_id,
            "graph_id": self.graph_id,
            "output_buffer_id": self.output_buffer_id,
            "checksum": self.checksum,
            "elapsed_us": self.elapsed_us,
            "success": self.success,
            "error": self.error,
            "value_count": len(self.values),
        }


@dataclass(frozen=True)
class ResourceLimits:
    max_tuning_jobs: int = 64
    max_candidates: int = 256
    max_plans: int = 128
    max_graphs: int = 64
    max_waiting_requests: int = 512
    max_request_records: int = 2048
    max_active_tickets: int = 128
    max_generation_records: int = 64
    max_audit_events: int = 1024
    max_candidate_bytes: int = 16 * 1024 * 1024
    max_plan_bytes: int = 4 * 1024 * 1024
    max_graph_bytes: int = 1 * 1024 * 1024
    max_queued_bytes: int = 16 * 1024 * 1024
    max_result_bytes: int = 32 * 1024 * 1024
    max_gpu_memory_bytes: int = 256 * 1024 * 1024
