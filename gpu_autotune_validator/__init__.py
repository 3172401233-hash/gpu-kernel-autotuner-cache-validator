"""Deterministic validator for generation-fenced GPU kernel autotuning."""

from .bounded import BoundedMap, BoundedQueue, RingLog
from .coordinator import AutotuneCoordinator, NodeRecoveryReport
from .errors import (
    AutotuneError,
    CapacityExceeded,
    FenceViolation,
    MemoryPressureError,
    ResourceLimitError,
    ValidationGateError,
)
from .models import (
    CandidatePublication,
    EnvironmentFingerprint,
    KernelConfig,
    MemoryContract,
    ResourceLimits,
    ShapeIdentity,
)
from .numeric import ValidationReport, validate_candidate
from .scenarios import run_adversarial_scenario, run_chaos_seed

__version__ = "0.1.0"

__all__ = [
    "AutotuneCoordinator",
    "NodeRecoveryReport",
    "BoundedMap",
    "BoundedQueue",
    "RingLog",
    "AutotuneError",
    "CapacityExceeded",
    "FenceViolation",
    "MemoryPressureError",
    "ResourceLimitError",
    "ValidationGateError",
    "CandidatePublication",
    "EnvironmentFingerprint",
    "KernelConfig",
    "MemoryContract",
    "ResourceLimits",
    "ShapeIdentity",
    "ValidationReport",
    "validate_candidate",
    "run_adversarial_scenario",
    "run_chaos_seed",
    "__version__",
]
