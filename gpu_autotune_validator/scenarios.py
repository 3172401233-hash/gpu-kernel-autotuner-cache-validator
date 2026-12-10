from __future__ import annotations

import dataclasses
import itertools
import threading
import time
from collections import Counter
from typing import Any

from .cache import PlanCache
from .coordinator import AutotuneCoordinator, baseline_kernel_config
from .errors import AutotuneError
from .models import (
    EnvironmentFingerprint,
    KernelCandidate,
    KernelConfig,
    MemoryContract,
    ResourceLimits,
    ShapeIdentity,
    CandidatePublication,
    short_digest,
)
from .numeric import (
    make_value_domains,
    reference_affine,
    validate_candidate,
)
from .performance import Lcg, evaluate_slo, measure_local_throughput


def target_fingerprint_v1() -> EnvironmentFingerprint:
    return EnvironmentFingerprint(
        device_instance_id="gpu-instance-0",
        device_incarnation=1,
        driver_generation=550001,
        driver_version="550.54.14",
        model_id="llm-target",
        model_version="v1.0",
        memory=MemoryContract(version=1, pool_generation=1, alignment_bytes=256),
    )


def target_shape() -> ShapeIdentity:
    return ShapeIdentity(
        operation="affine",
        name="tail-129",
        shape=(129,),
        dtype="float16",
        strides=(1,),
        alignment_bytes=16,
    )


def stable_fingerprint() -> EnvironmentFingerprint:
    return EnvironmentFingerprint(
        device_instance_id="gpu-instance-1",
        device_incarnation=1,
        driver_generation=550001,
        driver_version="550.54.14",
        model_id="embed-model",
        model_version="v3.2.0",
        memory=MemoryContract(version=1, pool_generation=1, alignment_bytes=256),
    )


def stable_shape() -> ShapeIdentity:
    return ShapeIdentity(
        operation="affine",
        name="embed-64",
        shape=(64,),
        dtype="float16",
        strides=(1,),
        alignment_bytes=16,
    )


def fast_config(latency_us: float = 150.0) -> KernelConfig:
    return KernelConfig(
        kernel_name="autotuned_tile64",
        tile_elements=64,
        vector_width=8,
        tail_guard=True,
        stride_aware=True,
        latency_us=latency_us,
        artifact_bytes=8192,
        workspace_bytes=16384,
    )


def old_long_config() -> KernelConfig:
    return KernelConfig(
        kernel_name="legacy_tile16",
        tile_elements=16,
        vector_width=2,
        tail_guard=True,
        stride_aware=True,
        latency_us=184.0,
        artifact_bytes=12288,
        workspace_bytes=12288,
    )


def ancient_config() -> KernelConfig:
    return KernelConfig(
        kernel_name="ancient_long_compile_tile8",
        tile_elements=8,
        vector_width=1,
        tail_guard=True,
        stride_aware=True,
        latency_us=172.0,
        artifact_bytes=20480,
        workspace_bytes=20480,
    )


def tail_bug_config() -> KernelConfig:
    return KernelConfig(
        kernel_name="tail_bug_tile128",
        tile_elements=128,
        vector_width=4,
        tail_guard=False,
        stride_aware=True,
        latency_us=121.0,
        artifact_bytes=4096,
        workspace_bytes=8192,
    )


def new_model_fast_config() -> KernelConfig:
    return KernelConfig(
        kernel_name="model_v2_tile96",
        tile_elements=96,
        vector_width=8,
        tail_guard=True,
        stride_aware=True,
        latency_us=164.0,
        artifact_bytes=10240,
        workspace_bytes=16384,
    )


def expected_result_checksum(shape: ShapeIdentity, values: list[float]) -> str:
    expected = reference_affine(shape.shape, shape.strides, values, shape.dtype)
    return short_digest(expected, 16)


class CheckRecorder:
    def __init__(self) -> None:
        self.checks: list[dict[str, Any]] = []
        self.failures: list[str] = []

    def check(self, name: str, passed: bool, detail: Any = "") -> bool:
        record = {
            "name": name,
            "passed": bool(passed),
            "detail": str(detail),
        }
        self.checks.append(record)
        if not passed:
            self.failures.append(name)
        return bool(passed)


def run_adversarial_scenario() -> dict[str, Any]:
    recorder = CheckRecorder()
    check = recorder.check
    limits = ResourceLimits()
    disk_cache = PlanCache(max_entries=128, max_bytes=16 * 1024 * 1024)

    fingerprint_v1 = target_fingerprint_v1()
    shape = target_shape()
    coordinator = AutotuneCoordinator(
        fingerprint_v1,
        limits=limits,
        cache=disk_cache,
        process_id="node-B",
        process_term=1,
        clock=itertools.count(1).__next__,
    )
    baseline_generation = coordinator.bootstrap_shape(
        shape, baseline_kernel_config(), make_value_domains(shape), reason="initial_baseline"
    )
    check(
        "initial_baseline_accepted",
        baseline_generation.status.value == "active"
        and coordinator.assert_invariants() == [],
        f"generation={baseline_generation.generation_id}",
    )

    stable_fp = stable_fingerprint()
    stable_identity = stable_shape()
    stable = AutotuneCoordinator(
        stable_fp,
        limits=limits,
        cache=PlanCache(),
        process_id="node-B",
        process_term=1,
        clock=itertools.count(1).__next__,
    )
    stable_generation = stable.bootstrap_shape(stable_identity)
    stable_before: dict[str, str] = {}
    for index in range(40):
        request_id = f"stable-before-{index}"
        stable.submit_request(request_id, stable_identity.key)
        result = stable.serve_request(request_id)
        stable_before[request_id] = result.checksum
    check("unaffected_model_baseline_consistent", len(set(stable_before.values())) == 1)

    baseline_results: list[Any] = []
    for index in range(10):
        request_id = f"target-baseline-{index}"
        coordinator.submit_request(request_id, shape.key)
        baseline_results.append(coordinator.serve_request(request_id))
    baseline_checksum = baseline_results[0].checksum
    check(
        "baseline_requests_use_one_generation",
        all(
            result.success
            and result.generation_id == baseline_generation.generation_id
            and result.checksum == baseline_checksum
            for result in baseline_results
        ),
    )

    job_fast = coordinator.start_tuning(shape.key, "worker-fast", fast_config())
    job_old = coordinator.start_tuning(shape.key, "worker-old-long", old_long_config())
    job_partial = coordinator.start_tuning(shape.key, "worker-partial", tail_bug_config())
    job_incomplete = coordinator.start_tuning(
        shape.key, "worker-incomplete", fast_config(latency_us=148.0)
    )
    job_ancient = coordinator.start_tuning(shape.key, "worker-ancient-long", ancient_config())
    check("same_shape_has_multiple_concurrent_jobs", len(coordinator.jobs) >= 5)

    partial_candidate = coordinator.compile_job(job_partial.job_id)
    partial_report = coordinator.run_job_validation(job_partial.job_id)
    check(
        "partial_domain_candidate_fails_full_gate",
        not partial_report.gate_ok()
        and partial_report.coverage_complete
        and any("uncomputed" in check_detail.detail or "tail" in check_detail.detail
                for check_detail in partial_report.checks),
        partial_report.failure_reasons[:2],
    )
    partial_receipt = coordinator.publish_job(job_partial.job_id)
    check(
        "partial_scheme_cannot_enter_formal_path",
        not partial_receipt.accepted
        and partial_receipt.action == "rejected_invalid"
        and coordinator.authorities[shape.key].current_generation_id
        == baseline_generation.generation_id
        and all(plan.candidate_id != partial_candidate.candidate_id
                for plan in coordinator.plans.values()),
        partial_receipt.reason[:220],
    )

    coordinator.compile_job(job_incomplete.job_id)
    incomplete_report = coordinator.run_job_validation(
        job_incomplete.job_id,
        interrupted=True,
        run_domain_ids=["zeros", "ones"],
    )
    incomplete_receipt = coordinator.publish_job(job_incomplete.job_id)
    check(
        "interrupted_numeric_check_is_rejected",
        incomplete_report.completed is False
        and incomplete_report.coverage_complete is False
        and not incomplete_receipt.accepted
        and incomplete_receipt.action == "rejected_invalid",
        incomplete_report.failure_reasons,
    )

    fast_candidate = coordinator.compile_job(job_fast.job_id)
    fast_report = coordinator.run_job_validation(job_fast.job_id)
    fast_receipt = coordinator.publish_job(job_fast.job_id)
    check(
        "fully_validated_new_candidate_is_promoted",
        fast_report.gate_ok()
        and fast_receipt.accepted
        and fast_receipt.action == "promoted"
        and fast_receipt.generation_id != baseline_generation.generation_id
        and coordinator.authorities[shape.key].current_generation_id
        == fast_receipt.generation_id,
        fast_receipt.to_dict(),
    )
    fast_generation_id = fast_receipt.generation_id or ""

    fast_results: list[Any] = []
    for index in range(30):
        request_id = f"fast-{index}"
        coordinator.submit_request(request_id, shape.key)
        result = coordinator.serve_request(request_id)
        fast_results.append(result)
    fast_expected_checksum = expected_result_checksum(shape, coordinator.requests[f"fast-0"].values)
    check(
        "new_authority_serves_consistent_correct_results",
        all(
            result.success
            and result.generation_id == fast_generation_id
            and result.checksum == fast_expected_checksum
            for result in fast_results
        ),
        {"expected": fast_expected_checksum, "observed": fast_results[0].checksum},
    )

    isolated_values: list[list[float]] = []
    isolated_results: list[Any] = []
    for index in range(20):
        values = [((index * 17 + element * 3) % 97) / 100.0 for element in range(shape.num_elements)]
        isolated_values.append(values)
        request_id = f"isolated-{index}"
        coordinator.submit_request(request_id, shape.key, values)
        isolated_results.append(coordinator.serve_request(request_id))
    check(
        "per_request_outputs_are_not_cross_written",
        all(
            result.success
            and result.checksum == expected_result_checksum(shape, values)
            for result, values in zip(isolated_results, isolated_values)
        )
        and len({result.output_buffer_id for result in isolated_results}) == len(isolated_results),
    )

    old_candidate = coordinator.compile_job(job_old.job_id)
    old_report = coordinator.run_job_validation(job_old.job_id)
    old_late_receipt = coordinator.publish_job(job_old.job_id)
    check(
        "late_old_worker_after_new_promotion_is_dropped",
        old_report.gate_ok()
        and not old_late_receipt.accepted
        and old_late_receipt.action == "dropped_stale"
        and "authority_revision_superseded" in old_late_receipt.reason
        and coordinator.authorities[shape.key].current_generation_id == fast_generation_id
        and all(generation.candidate_id != old_candidate.candidate_id
                for generation in coordinator.generations.values()
                if generation.generation_id == coordinator.authorities[shape.key].current_generation_id),
        old_late_receipt.reason,
    )

    fingerprint_v2 = dataclasses.replace(fingerprint_v1, model_version="v2.0")
    epoch_v2 = coordinator.switch_environment(fingerprint_v2, "model_hot_switch")
    check(
        "model_hot_switch_revokes_previous_generation",
        epoch_v2.epoch_id == 2
        and coordinator.generations[fast_generation_id].status.value == "revoked"
        and coordinator.authorities == {}
        and job_incomplete.state.value == "canceled",
    )
    e2_baseline = coordinator.bootstrap_shape(
        shape, baseline_kernel_config(), make_value_domains(shape), reason="model_v2_baseline"
    )
    job_new_model = coordinator.start_tuning(
        shape.key, "worker-new-model-v2", new_model_fast_config()
    )
    coordinator.compile_job(job_new_model.job_id)
    coordinator.run_job_validation(job_new_model.job_id)
    new_model_receipt = coordinator.publish_job(job_new_model.job_id)
    active_after_model_switch = new_model_receipt.generation_id or ""
    check(
        "model_v2_accepts_only_new_fingerprint_generation",
        new_model_receipt.action == "promoted"
        and coordinator.generations[active_after_model_switch].env_digest == fingerprint_v2.digest
        and coordinator.plans[new_model_receipt.plan_id or ""].environment_digest
        == fingerprint_v2.digest,
    )

    ancient_candidate = KernelCandidate(
        candidate_id="cand-ancient-late",
        shape_key=shape.key,
        config=ancient_config(),
        created_tick=1,
        artifact=b"ancient-kernel-blob" * 512,
        compiled=True,
    )
    ancient_report = validate_candidate(ancient_candidate, make_value_domains(shape))
    ancient_publication = CandidatePublication(
        job_id=job_ancient.job_id,
        worker_id=job_ancient.worker_id,
        process_term=job_ancient.process_term,
        worker_term=job_ancient.worker_term,
        shape_key=shape.key,
        env_epoch_id=job_ancient.env_epoch_id,
        revision=job_ancient.revision,
        fence_token=job_ancient.fence_token,
        candidate=ancient_candidate,
        report=ancient_report,
        published_tick=9999,
    )
    ancient_receipt = coordinator.publish_candidate(ancient_publication)
    check(
        "ancient_compile_after_authoritative_model_switch_is_discarded",
        ancient_report.gate_ok()
        and not ancient_receipt.accepted
        and ancient_receipt.action == "dropped_stale"
        and "environment_epoch_1_revoked" in ancient_receipt.reason
        and coordinator.authorities[shape.key].current_generation_id
        == active_after_model_switch
        and ancient_candidate.candidate_id not in coordinator.candidates,
        ancient_receipt.reason,
    )

    fingerprint_v3 = EnvironmentFingerprint(
        device_instance_id="gpu-instance-0",
        device_incarnation=2,
        driver_generation=550002,
        driver_version="550.54.15",
        model_id="llm-target",
        model_version="v2.0",
        memory=MemoryContract(version=2, pool_generation=7, alignment_bytes=512),
    )
    recovered = AutotuneCoordinator(
        fingerprint_v3,
        limits=limits,
        cache=disk_cache,
        process_id="node-B-recovered",
        process_term=2,
        clock=itertools.count(1).__next__,
    )
    recovery = recovered.recover_from_disk([shape])
    recovered_generation = recovered.authorities[shape.key].current_generation_id or ""
    check(
        "device_recovery_discards_previous_tenure_cache",
        recovery.discarded_cache_records >= 4
        and recovery.restored_shapes == []
        and recovery.baseline_shapes == [shape.key]
        and recovered.generations[recovered_generation].env_digest == fingerprint_v3.digest
        and all(record.env_digest == fingerprint_v3.digest for record in disk_cache.records()),
        recovery.to_dict(),
    )

    old_process_publication = dataclasses.replace(
        ancient_publication,
        process_term=1,
        env_epoch_id=1,
    )
    recovered_receipt = recovered.publish_candidate(old_process_publication)
    check(
        "old_process_publication_rejected_by_recovered_process",
        not recovered_receipt.accepted
        and recovered_receipt.action == "dropped_stale"
        and "process_term_mismatch" in recovered_receipt.reason
        and recovered.authorities[shape.key].current_generation_id == recovered_generation,
        recovered_receipt.reason,
    )

    recovery_results = []
    for index in range(24):
        request_id = f"recovered-{index}"
        recovered.submit_request(request_id, shape.key)
        recovery_results.append(recovered.serve_request(request_id))
    check(
        "recovered_device_serves_after_cache_invalidation",
        all(
            result.success and result.generation_id == recovered_generation
            for result in recovery_results
        ),
    )

    active_graph = recovered.graphs[
        recovered.generations[recovered_generation].graph_id
    ]
    graph_fingerprint_before = active_graph.address_fingerprint()
    workspace_buffer_id = active_graph.bindings["workspace"].buffer_id
    reclamation_blocked = False
    try:
        recovered.pool.reclaim(workspace_buffer_id)
    except AutotuneError:
        reclamation_blocked = True
    pressure_buffers = []
    for index in range(24):
        buffer = recovered.pool.alloc(4096, f"memory-pressure-{index}")
        pressure_buffers.append(buffer)
        recovered.pool.release(buffer.buffer_id, f"memory-pressure-{index}")
    compaction = recovered.pool.compact()
    active_graph.verify_bindings(recovered.pool)
    check(
        "pool_compaction_preserves_capture_graph_buffers",
        reclamation_blocked
        and compaction["addresses_stable"] is True
        and active_graph.address_fingerprint() == graph_fingerprint_before
        and workspace_buffer_id in recovered.pool._buffers,  # noqa: SLF001
        {"blocked": reclamation_blocked, "compaction": compaction},
    )

    stable_after: dict[str, str] = {}
    for index in range(40):
        request_id = f"stable-after-{index}"
        stable.submit_request(request_id, stable_identity.key)
        result = stable.serve_request(request_id)
        stable_after[request_id] = result.checksum
    check(
        "unaffected_model_remains_consistent_after_target_recovery",
        len(set(stable_after.values())) == 1
        and set(stable_after.values()) == set(stable_before.values())
        and stable.authorities[stable_identity.key].current_generation_id
        == stable_generation.generation_id,
    )

    violations = (
        coordinator.assert_invariants()
        + recovered.assert_invariants()
        + stable.assert_invariants()
    )
    check("all_coordinators_satisfy_invariants", violations == [], violations[:10])

    local_ops = measure_local_throughput(recovered, shape_key=shape.key, requests=120)
    slo = evaluate_slo(local_ops_per_second=local_ops)
    check("slo_thresholds_pass", slo.passed, slo.to_dict()["checks"])

    chaos_seeds = [run_chaos_seed(seed) for seed in range(1, 17)]
    chaos_violations = [
        item
        for item in chaos_seeds
        if item["violation_count"] or item["unexpected_error_count"]
    ]
    check(
        "deterministic_chaos_seeds_have_no_violations",
        not chaos_violations,
        [{"seed": item["seed"], "violations": item["violations"],
          "unexpected": item["unexpected_errors"]} for item in chaos_violations[:3]],
    )

    threaded = run_threaded_stress()
    check(
        "threaded_concurrency_has_no_invariant_violations",
        not threaded["violations"] and threaded["unexpected_error_count"] == 0,
        threaded,
    )

    return {
        "passed": not recorder.failures and not violations and slo.passed and not chaos_violations,
        "checks": recorder.checks,
        "failures": recorder.failures,
        "coordinator_summary": coordinator.summary(),
        "recovered_summary": recovered.summary(),
        "stable_summary": stable.summary(),
        "recovery": recovery.to_dict(),
        "slo": slo.to_dict(),
        "chaos_seed_count": len(chaos_seeds),
        "chaos_failures": chaos_violations,
        "threaded_stress": threaded,
        "resource_usage": {
            "target": coordinator.summary()["memory_bytes"],
            "recovered": recovered.summary()["memory_bytes"],
            "stable": stable.summary()["memory_bytes"],
        },
    }


def random_chaos_config(rng: Lcg, step: int) -> KernelConfig:
    mode = rng.next_float()
    if mode < 0.18:
        return tail_bug_config()
    if mode < 0.34:
        return KernelConfig(
            kernel_name=f"chaos_low_precision_{step}",
            tile_elements=int(rng.next_float() * 64) + 1,
            low_precision_accum=True,
            latency_us=120.0 + rng.next_float() * 60,
            artifact_bytes=1024,
            workspace_bytes=4096,
        )
    return KernelConfig(
        kernel_name=f"chaos_safe_{step}",
        tile_elements=[8, 16, 32, 64, 96, 128][int(rng.next_float() * 6)],
        vector_width=[1, 2, 4, 8][int(rng.next_float() * 4)],
        tail_guard=True,
        stride_aware=True,
        latency_us=130.0 + rng.next_float() * 90,
        artifact_bytes=1024 + int(rng.next_float() * 4) * 1024,
        workspace_bytes=4096 + int(rng.next_float() * 8) * 1024,
    )


def run_chaos_seed(seed: int, steps: int = 100) -> dict[str, Any]:
    rng = Lcg(seed * 7919 + 17)
    limits = ResourceLimits(
        max_tuning_jobs=256,
        max_candidates=512,
        max_plans=512,
        max_graphs=512,
        max_generation_records=512,
        max_request_records=4096,
        max_audit_events=4096,
        max_candidate_bytes=32 * 1024 * 1024,
    )
    device = f"gpu-chaos-{seed % 8}"
    fingerprint = EnvironmentFingerprint(
        device_instance_id=device,
        device_incarnation=1,
        driver_generation=550000 + seed % 10,
        driver_version=f"550.{seed % 20}.1",
        model_id=f"model-{seed % 3}",
        model_version="v1.0",
        memory=MemoryContract(version=1, pool_generation=1),
    )
    shape = ShapeIdentity(
        operation="affine",
        name=f"chaos-shape-{seed}",
        shape=(64 + (seed % 5) * 7,),
        dtype="float16",
        strides=(1,),
    )
    coordinator = AutotuneCoordinator(
        fingerprint,
        limits=limits,
        cache=PlanCache(max_entries=256, max_bytes=16 * 1024 * 1024),
        clock=itertools.count(1).__next__,
    )
    coordinator.bootstrap_shape(shape)
    stats: Counter[str] = Counter()
    violations: list[str] = []
    unexpected: list[str] = []

    for step in range(steps):
        operation = rng.next_float()
        try:
            if operation < 0.45:
                values = [rng.next_float() * 2.0 - 1.0 for _ in range(shape.num_elements)]
                request_id = f"chaos-{seed}-request-{step}"
                coordinator.submit_request(request_id, shape.key, values)
                result = coordinator.serve_request(request_id)
                stats["requests"] += 1
                if not result.success:
                    unexpected.append(f"request {request_id} failed: {result.error}")
            elif operation < 0.76:
                config = random_chaos_config(rng, step)
                job = coordinator.start_tuning(
                    shape.key,
                    f"worker-{seed}-{step}",
                    config,
                    worker_term=1 + step % 3,
                )
                stats["jobs"] += 1
                if rng.next_float() < 0.82:
                    coordinator.compile_job(job.job_id)
                    if rng.next_float() < 0.16:
                        coordinator.run_job_validation(
                            job.job_id,
                            interrupted=True,
                            run_domain_ids=["zeros", "ones"],
                        )
                    else:
                        coordinator.run_job_validation(job.job_id)
                    receipt = coordinator.publish_job(job.job_id)
                    stats[f"receipt_{receipt.action}"] += 1
            elif operation < 0.91:
                switched_fp = EnvironmentFingerprint(
                    device_instance_id=device,
                    device_incarnation=1 + step // 12,
                    driver_generation=550000 + step,
                    driver_version=f"550.{step % 30}.2",
                    model_id=f"model-{seed % 3}",
                    model_version=f"v{1 + step % 4}.0",
                    memory=MemoryContract(version=1 + step % 2, pool_generation=step),
                )
                coordinator.switch_environment(switched_fp, "chaos_cutover")
                coordinator.bootstrap_shape(shape, baseline_kernel_config())
                stats["switches"] += 1
            else:
                coordinator.pool.compact()
                stats["compactions"] += 1
            if step % 20 == 19:
                violations.extend(coordinator.assert_invariants())
        except AutotuneError as exc:
            stats["expected_autotune_errors"] += 1
            stats[f"error_{type(exc).__name__}"] += 1
        except Exception as exc:  # chaos must surface any non-fenced defect
            unexpected.append(f"step {step}: {type(exc).__name__}: {exc}")

    violations.extend(coordinator.assert_invariants())
    return {
        "seed": seed,
        "steps": steps,
        "violations": violations[:20],
        "violation_count": len(violations),
        "unexpected_errors": unexpected[:20],
        "unexpected_error_count": len(unexpected),
        "stats": dict(stats),
        "summary": coordinator.summary(),
    }


def run_chaos_suite(cases: int = 32) -> dict[str, Any]:
    seeds = [run_chaos_seed(seed) for seed in range(1, cases + 1)]
    failed = [
        seed
        for seed in seeds
        if seed["violation_count"] or seed["unexpected_error_count"]
    ]
    return {
        "cases": cases,
        "passed": not failed,
        "failed_seeds": [seed["seed"] for seed in failed],
        "seeds": seeds,
    }


def run_threaded_stress(requests_per_worker: int = 36, cutovers: int = 6) -> dict[str, Any]:
    limits = ResourceLimits(
        max_tuning_jobs=256,
        max_candidates=512,
        max_plans=512,
        max_graphs=512,
        max_generation_records=256,
        max_request_records=4096,
        max_audit_events=4096,
    )
    fingerprint = target_fingerprint_v1()
    shape = target_shape()
    coordinator = AutotuneCoordinator(
        fingerprint,
        limits=limits,
        cache=PlanCache(max_entries=256, max_bytes=16 * 1024 * 1024),
    )
    coordinator.bootstrap_shape(shape)
    barrier = threading.Barrier(4)
    unexpected: list[str] = []
    expected_errors = Counter()
    completed_requests = 0
    counter_lock = threading.Lock()

    def request_worker(worker_id: int) -> None:
        nonlocal completed_requests
        barrier.wait()
        for index in range(requests_per_worker):
            request_id = f"thread-request-{worker_id}-{index}-{threading.get_ident()}"
            try:
                coordinator.submit_request(request_id, shape.key)
                result = coordinator.serve_request(request_id)
                if not result.success:
                    unexpected.append(f"unsuccessful result {request_id}: {result.error}")
                with counter_lock:
                    completed_requests += 1
            except AutotuneError as exc:
                expected_errors[type(exc).__name__] += 1
            except Exception as exc:
                unexpected.append(f"request worker {worker_id}: {type(exc).__name__}: {exc}")

    def tuning_worker(worker_id: int) -> None:
        barrier.wait()
        for index in range(requests_per_worker):
            try:
                config = fast_config(latency_us=145.0 + (index % 20))
                job = coordinator.start_tuning(
                    shape.key, f"thread-worker-{worker_id}-{index}", config
                )
                coordinator.compile_job(job.job_id)
                coordinator.run_job_validation(job.job_id)
                coordinator.publish_job(job.job_id)
            except AutotuneError as exc:
                expected_errors[type(exc).__name__] += 1
            except Exception as exc:
                unexpected.append(f"tuning worker {worker_id}: {type(exc).__name__}: {exc}")

    def cutover_worker() -> None:
        barrier.wait()
        for index in range(cutovers):
            try:
                next_fp = dataclasses.replace(
                    fingerprint,
                    model_version=f"thread-v{index + 1}.0",
                    memory=MemoryContract(version=1 + index % 2, pool_generation=index),
                )
                coordinator.switch_environment(next_fp, "threaded_cutover")
                coordinator.bootstrap_shape(shape, baseline_kernel_config())
                time.sleep(0.001)
            except Exception as exc:
                unexpected.append(f"cutover worker: {type(exc).__name__}: {exc}")

    def memory_worker() -> None:
        barrier.wait()
        for index in range(24):
            try:
                buffer = coordinator.pool.alloc(4096, f"thread-pressure-{index}")
                coordinator.pool.release_and_reclaim(buffer.buffer_id, f"thread-pressure-{index}")
                coordinator.pool.compact()
            except AutotuneError as exc:
                expected_errors[type(exc).__name__] += 1
            except Exception as exc:
                unexpected.append(f"memory worker: {type(exc).__name__}: {exc}")

    threads = [
        threading.Thread(target=request_worker, args=(0,)),
        threading.Thread(target=tuning_worker, args=(1,)),
        threading.Thread(target=cutover_worker),
        threading.Thread(target=memory_worker),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    alive = [thread.is_alive() for thread in threads]
    violations = coordinator.assert_invariants()
    return {
        "request_operations": requests_per_worker,
        "completed_requests": completed_requests,
        "expected_fence_errors": dict(expected_errors),
        "unexpected_errors": unexpected[:20],
        "unexpected_error_count": len(unexpected),
        "threads_still_alive": any(alive),
        "violations": violations[:20],
        "violation_count": len(violations),
        "summary": coordinator.summary(),
    }
