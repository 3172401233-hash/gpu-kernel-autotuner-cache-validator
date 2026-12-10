from __future__ import annotations


class AutotuneError(Exception):
    """Base class for validator runtime failures."""

    code = "autotune_error"


class CapacityExceeded(AutotuneError):
    """A bounded registry or queue refused another item."""

    code = "capacity_exceeded"


class ResourceLimitError(CapacityExceeded):
    """A configured count or byte budget was reached."""

    code = "resource_limit"


class FenceViolation(AutotuneError):
    """An operation used a stale, revoked, or mixed generation fence."""

    code = "fence_violation"


class ValidationGateError(AutotuneError):
    """A candidate or plan tried to enter execution without a full passing report."""

    code = "validation_gate"


class MemoryPressureError(AutotuneError):
    """The simulated GPU memory pool could not satisfy a bounded allocation."""

    code = "memory_pressure"
