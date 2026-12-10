from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Sequence

from .models import DomainCheck, KernelCandidate, KernelConfig, ShapeIdentity, ValidationReport

DTYPE_ITEMSIZE = {"float16": 2, "float32": 4, "int32": 4}

TOLERANCE = {
    "float16": (2.5e-3, 2.5e-3),
    "float32": (1.0e-5, 1.0e-6),
    "int32": (0.0, 0.0),
}


@dataclass(frozen=True)
class ValidationDomain:
    domain_id: str
    description: str
    shape: tuple[int, ...]
    dtype: str
    strides: tuple[int, ...]
    values: tuple[float, ...]

    @property
    def storage_size(self) -> int:
        if not self.strides:
            return len(self.values)
        max_offset = sum((dim - 1) * stride for dim, stride in zip(self.shape, self.strides))
        return max(max_offset + 1, len(self.values))


def round_dtype(value: float, dtype: str) -> float:
    if dtype == "float16":
        return struct.unpack("e", struct.pack("e", value))[0]
    if dtype == "float32":
        return struct.unpack("f", struct.pack("f", value))[0]
    if dtype == "int32":
        return float(int(round(value)))
    return value


def unravel_index(index: int, shape: Sequence[int]) -> tuple[int, ...]:
    coords: list[int] = []
    remaining = index
    for dim in reversed(shape):
        coords.append(remaining % dim)
        remaining //= dim
    return tuple(reversed(coords))


def compact_strides(shape: Sequence[int]) -> tuple[int, ...]:
    strides: list[int] = []
    stride = 1
    for dim in reversed(shape):
        strides.append(stride)
        stride *= dim
    return tuple(reversed(strides))


def storage_element_count(shape: ShapeIdentity) -> int:
    logical_count = shape.num_elements
    if not shape.strides:
        return logical_count
    max_offset = sum(
        (dim - 1) * stride
        for dim, stride in zip(shape.shape, shape.strides)
    )
    return max(max_offset + 1, logical_count)


def reference_affine(
    shape: Sequence[int],
    strides: Sequence[int],
    values: Sequence[float],
    dtype: str = "float16",
    scale: float = 1.0,
    bias: float = 0.0,
) -> list[float]:
    """Exact oracle for the simulated tiled affine kernel."""

    result: list[float] = []
    for index in range(math.prod(shape)):
        coords = unravel_index(index, shape)
        offset = sum(coord * stride for coord, stride in zip(coords, strides))
        source = values[offset] if 0 <= offset < len(values) else 0.0
        value = source * scale + bias
        result.append(round_dtype(value, dtype))
    return result


def run_candidate_kernel(
    config: KernelConfig,
    domain: ValidationDomain | ShapeIdentity,
    values: Sequence[float] | None = None,
    *,
    scale: float = 1.0,
    bias: float = 0.0,
) -> list[float | None]:
    """Execute the candidate's simulated tiling and layout decisions.

    The simulator deliberately models the two failure classes in the task:
    a missing tail tile and a non-stride-aware contiguous assumption.
    """

    shape = tuple(domain.shape)
    dtype = domain.dtype
    strides = tuple(domain.strides) if domain.strides else compact_strides(shape)
    if values is None:
        if isinstance(domain, ValidationDomain):
            values = domain.values
        else:
            values = [0.0] * domain.num_elements

    element_count = math.prod(shape)
    output: list[float | None] = [None] * element_count

    if config.tail_guard:
        tile_starts = range(0, element_count, config.tile_elements)
        tiles = [(start, min(start + config.tile_elements, element_count)) for start in tile_starts]
    else:
        # A faulty launch grid uses only whole tiles and drops the remainder.
        full_elements = (element_count // config.tile_elements) * config.tile_elements
        tiles = [(start, min(start + config.tile_elements, full_elements))
                 for start in range(0, full_elements, config.tile_elements)]

    for start, end in tiles:
        for logical_index in range(start, end):
            if config.stride_aware:
                coords = unravel_index(logical_index, shape)
                offset = sum(coord * stride for coord, stride in zip(coords, strides))
            else:
                offset = logical_index
            if offset < 0 or offset >= len(values):
                raise IndexError(
                    f"{config.kernel_name} accessed offset {offset} with storage {len(values)}"
                )
            value = float(values[offset]) * scale + bias
            if config.low_precision_accum:
                value = round_dtype(value, dtype)
            if config.fast_math:
                # Deterministic fast-math rounding, still inside normal tolerance.
                value = round_dtype(value, "float32")
            output[logical_index] = round_dtype(value, dtype)
    return output


def check_outputs(
    actual: Sequence[float | None],
    expected: Sequence[float],
    dtype: str,
) -> DomainCheck:
    rtol, atol = TOLERANCE.get(dtype, (1.0e-4, 1.0e-5))
    missing = sum(value is None for value in actual)
    max_abs = 0.0
    max_rel = 0.0
    first_error = ""
    for index, (got, want) in enumerate(zip(actual, expected)):
        if got is None:
            continue
        abs_error = abs(float(got) - float(want))
        rel_error = abs_error / max(abs(float(want)), 1.0e-12)
        if abs_error > max_abs:
            max_abs = abs_error
            first_error = f"index={index} got={got!r} expected={want!r}"
        max_rel = max(max_rel, rel_error)

    passed = (
        missing == 0
        and max_abs <= atol + rtol * max((abs(value) for value in expected), default=0.0)
    )
    detail = first_error
    if missing:
        detail = f"{missing} uncomputed tail elements; {detail}".strip("; ")
    if not passed and not detail:
        detail = f"tolerance exceeded max_abs={max_abs:.6g}"
    return DomainCheck(
        domain_id="",
        passed=passed,
        max_abs_error=max_abs,
        max_rel_error=max_rel,
        missing_elements=missing,
        detail=detail,
    )


def deterministic_values(shape: Sequence[int], domain_id: str) -> list[float]:
    count = math.prod(shape)
    values: list[float] = []
    for index in range(count):
        if domain_id == "zeros":
            value = 0.0
        elif domain_id == "ones":
            value = 1.0
        elif domain_id == "small_mixed":
            value = ((index * 37 + 11) % 101 - 50) / 100.0
        elif domain_id == "large_values":
            value = float((index % 7) - 3) * 1000.0
        elif domain_id == "negative_mixed":
            value = (1.0 if index % 2 == 0 else -1.0) * ((index % 17) + 1) * 0.25
        else:
            value = math.sin(index * 0.37)
        values.append(value)
    return values


def make_value_domains(
    shape: ShapeIdentity | tuple[int, ...],
    *,
    dtype: str | None = None,
    strides: tuple[int, ...] | None = None,
) -> list[ValidationDomain]:
    if isinstance(shape, ShapeIdentity):
        shape_tuple = shape.shape
        use_dtype = shape.dtype
        use_strides = shape.strides
    else:
        shape_tuple = tuple(shape)
        use_dtype = dtype or "float16"
        use_strides = strides or compact_strides(shape_tuple)

    domain_specs = [
        ("zeros", "zero-filled inputs"),
        ("ones", "one-filled inputs"),
        ("small_mixed", "bounded mixed values"),
        ("large_values", "large dtype-boundary values"),
        ("negative_mixed", "negative and alternating values"),
    ]
    element_count = math.prod(shape_tuple)
    storage_count = element_count
    if use_strides and isinstance(shape, ShapeIdentity):
        storage_count = storage_element_count(shape)
    elif use_strides:
        storage_count = max(
            sum((dim - 1) * stride for dim, stride in zip(shape_tuple, use_strides)) + 1,
            element_count,
        )

    domains: list[ValidationDomain] = []
    for domain_id, description in domain_specs:
        values = tuple(deterministic_values((storage_count,), domain_id))
        domains.append(
            ValidationDomain(
                domain_id=domain_id,
                description=description,
                shape=shape_tuple,
                dtype=use_dtype,
                strides=tuple(use_strides),
                values=values,
            )
        )
    return domains


def make_strided_domain(shape: ShapeIdentity) -> ValidationDomain:
    """A different tensor layout for explicit layout-change tests."""

    if len(shape.shape) != 1:
        raise ValueError("the deterministic strided fixture currently uses 1D shapes")
    logical_count = shape.shape[0]
    strides = (2,)
    storage = tuple(deterministic_values((logical_count * 2 - 1,), "small_mixed"))
    return ValidationDomain(
        domain_id="strided_view",
        description="every second storage element",
        shape=shape.shape,
        dtype=shape.dtype,
        strides=strides,
        values=storage,
    )


def validate_candidate(
    candidate: KernelCandidate,
    domains: Sequence[ValidationDomain],
    *,
    interrupted: bool = False,
    run_domain_ids: Sequence[str] | None = None,
    started_tick: int = 0,
    finished_tick: int = 0,
) -> ValidationReport:
    """Run the full required domain suite unless the caller simulates interruption."""

    required_ids = tuple(domain.domain_id for domain in domains)
    if run_domain_ids is None:
        selected = list(domains)
    else:
        wanted = set(run_domain_ids)
        selected = [domain for domain in domains if domain.domain_id in wanted]

    checks: list[DomainCheck] = []
    reasons: list[str] = []
    for domain in selected:
        try:
            actual = run_candidate_kernel(candidate.config, domain)
            expected = reference_affine(
                domain.shape,
                domain.strides,
                domain.values,
                domain.dtype,
            )
            check = check_outputs(actual, expected, domain.dtype)
        except Exception as exc:  # validation must record failure, never promote
            check = DomainCheck(
                domain_id=domain.domain_id,
                passed=False,
                max_abs_error=math.inf,
                max_rel_error=math.inf,
                missing_elements=-1,
                detail=f"{type(exc).__name__}: {exc}",
            )
        check.domain_id = domain.domain_id
        checks.append(check)
        if not check.passed:
            reasons.append(f"{domain.domain_id}: {check.detail}")

    run_ids = tuple(domain.domain_id for domain in selected)
    coverage_complete = (
        not interrupted
        and len(selected) == len(domains)
        and set(required_ids).issubset(set(run_ids))
    )
    passed = coverage_complete and all(check.passed for check in checks)
    if interrupted:
        reasons.append("numerical validation was interrupted before the full domain suite")
    elif not coverage_complete:
        reasons.append("validation did not cover every required input domain")
    if not passed and not reasons:
        reasons.append("one or more numerical checks failed")

    return ValidationReport(
        candidate_id=candidate.candidate_id,
        candidate_digest=candidate.content_digest,
        completed=not interrupted,
        coverage_complete=coverage_complete,
        passed=passed,
        required_domain_ids=required_ids,
        run_domain_ids=run_ids,
        checks=checks,
        failure_reasons=reasons,
        started_tick=started_tick,
        finished_tick=finished_tick,
    )


def gate_report(report: ValidationReport) -> None:
    from .errors import ValidationGateError

    if not report.gate_ok():
        raise ValidationGateError(
            "candidate failed the full numerical gate: " + "; ".join(report.failure_reasons[:4])
        )
