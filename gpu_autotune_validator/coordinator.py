from __future__ import annotations

import itertools
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from .bounded import BoundedMap, BoundedQueue, RingLog
from .cache import CachedPlanRecord, PlanCache
from .errors import (
    AutotuneError,
    CapacityExceeded,
    FenceViolation,
    ResourceLimitError,
    ValidationGateError,
)
from .memory import BufferPool, CaptureGraph, GraphBinding
from .models import (
    CandidatePublication,
    EnvironmentEpoch,
    EnvironmentFingerprint,
    ExecutionGeneration,
    ExecutionPlan,
    JobState,
    KernelCandidate,
    KernelConfig,
    PublishReceipt,
    RequestResult,
    RequestStatus,
    ResourceLimits,
    RunTicket,
    ShapeAuthority,
    ShapeIdentity,
    TuningJob,
    WaitingRequest,
    GenerationStatus,
    short_digest,
)
from .numeric import (
    DTYPE_ITEMSIZE,
    check_outputs,
    deterministic_values,
    make_value_domains,
    reference_affine,
    run_candidate_kernel,
    storage_element_count,
    validate_candidate,
)


def baseline_kernel_config() -> KernelConfig:
    return KernelConfig(
        kernel_name="baseline_tiled_affine",
        tile_elements=32,
        vector_width=4,
        tail_guard=True,
        stride_aware=True,
        latency_us=220.0,
        artifact_bytes=4096,
        workspace_bytes=8192,
    )


@dataclass
class NodeRecoveryReport:
    epoch_id: int
    fingerprint_digest: str
    restored_shapes: list[str] = field(default_factory=list)
    baseline_shapes: list[str] = field(default_factory=list)
    discarded_cache_records: int = 0
    recovery_tick: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_id": self.epoch_id,
            "fingerprint_digest": self.fingerprint_digest,
            "restored_shapes": self.restored_shapes,
            "baseline_shapes": self.baseline_shapes,
            "discarded_cache_records": self.discarded_cache_records,
            "recovery_tick": self.recovery_tick,
        }


class AutotuneCoordinator:
    """Central authority for fenced tuning generations and request execution."""

    def __init__(
        self,
        fingerprint: EnvironmentFingerprint,
        *,
        limits: ResourceLimits | None = None,
        cache: PlanCache | None = None,
        pool: BufferPool | None = None,
        clock: Callable[[], int] | None = None,
        process_id: str = "process-node",
        process_term: int = 1,
    ) -> None:
        self.limits = limits or ResourceLimits()
        self.fingerprint = fingerprint
        self.clock = clock or itertools.count(1).__next__
        self._lock = threading.RLock()
        self.process_id = process_id
        self.process_term = process_term

        self.pool = pool or BufferPool(
            budget_bytes=self.limits.max_gpu_memory_bytes,
            contract_version=fingerprint.memory.version,
            clock=self.clock,
        )
        self.cache = cache if cache is not None else PlanCache(
            max_entries=self.limits.max_plans,
            max_bytes=self.limits.max_plan_bytes,
        )

        self.epochs = BoundedMap[EnvironmentEpoch](
            "environment-epochs", self.limits.max_generation_records
        )
        first_epoch = EnvironmentEpoch(
            epoch_id=1,
            fingerprint=fingerprint,
            fence_token=self._fence_token("env", fingerprint.device_instance_id, 1, fingerprint.digest),
            created_tick=int(self.clock()),
            status=GenerationStatus.ACTIVE,
            reason="initial",
        )
        self.epochs.put("1", first_epoch, byte_size=512)
        self.current_epoch = first_epoch

        self.authorities: dict[str, ShapeAuthority] = {}
        self.shapes: dict[str, ShapeIdentity] = {}
        self.shape_domains: dict[str, list[Any]] = {}

        self.jobs = BoundedMap[TuningJob]("tuning-jobs", self.limits.max_tuning_jobs)
        self.candidates = BoundedMap[KernelCandidate](
            "candidate-artifacts",
            self.limits.max_candidates,
            self.limits.max_candidate_bytes,
        )
        self.plans = BoundedMap[ExecutionPlan](
            "execution-plans", self.limits.max_plans, self.limits.max_plan_bytes
        )
        self.graphs = BoundedMap[CaptureGraph](
            "capture-graphs", self.limits.max_graphs, self.limits.max_graph_bytes
        )
        self.generations = BoundedMap[ExecutionGeneration](
            "tuning-generations", self.limits.max_generation_records
        )
        self.waiting = BoundedQueue[WaitingRequest](
            "waiting-requests",
            self.limits.max_waiting_requests,
            self.limits.max_queued_bytes,
        )
        self.requests = BoundedMap[WaitingRequest](
            "request-records", self.limits.max_request_records
        )
        self.tickets = BoundedMap[RunTicket](
            "active-tickets", self.limits.max_active_tickets
        )
        self.results = BoundedMap[RequestResult](
            "request-results", 1024, self.limits.max_result_bytes
        )
        self.audit = RingLog(self.limits.max_audit_events)

        self.metrics: dict[str, int] = {
            "publications_total": 0,
            "publications_promoted": 0,
            "publications_accepted_not_selected": 0,
            "publications_rejected_invalid": 0,
            "publications_dropped_stale": 0,
            "tuning_jobs_started": 0,
            "candidates_compiled": 0,
            "requests_submitted": 0,
            "requests_succeeded": 0,
            "requests_failed": 0,
            "requests_retried": 0,
            "cache_records_restored": 0,
            "cache_records_discarded": 0,
            "memory_rejections": 0,
            "graph_verifications": 0,
        }
        self._sequence = itertools.count(1)

    def new_id(self, prefix: str) -> str:
        return f"{prefix}-{next(self._sequence):05d}"

    @staticmethod
    def _fence_token(*parts: Any) -> str:
        return "fence-" + short_digest(parts, 16)

    def _audit(self, event_type: str, **details: Any) -> dict[str, Any]:
        event = {"tick": int(self.clock()), "type": event_type, **details}
        return self.audit.append(event)

    # ------------------------------------------------------------------
    # Shape bootstrap and accepted generation installation
    # ------------------------------------------------------------------

    def register_shape(self, shape: ShapeIdentity, domains: Sequence[Any] | None = None) -> None:
        with self._lock:
            self.shapes[shape.key] = shape
            self.shape_domains[shape.key] = list(domains or make_value_domains(shape))

    def bootstrap_shape(
        self,
        shape: ShapeIdentity,
        config: KernelConfig | None = None,
        domains: Sequence[Any] | None = None,
        *,
        reason: str = "baseline_accepted",
    ) -> ExecutionGeneration:
        with self._lock:
            self.register_shape(shape, domains)
            selected_domains = self.shape_domains[shape.key]
            kernel_config = config or baseline_kernel_config()
            candidate = self._make_candidate(shape.key, kernel_config)
            self._store_candidate(candidate)
            report = validate_candidate(
                candidate,
                selected_domains,
                started_tick=candidate.created_tick,
                finished_tick=int(self.clock()),
            )
            candidate.validation = report
            if not report.gate_ok():
                raise ValidationGateError(
                    "baseline candidate failed gate: "
                    + "; ".join(report.failure_reasons[:4])
                )
            return self._install_generation_locked(
                shape, candidate, report, reason=reason, supersede_current=False
            )

    def _make_candidate(
        self,
        shape_key: str,
        config: KernelConfig,
        *,
        tick: int | None = None,
        candidate_id: str | None = None,
        include_artifact: bool = True,
    ) -> KernelCandidate:
        created_tick = int(self.clock()) if tick is None else tick
        artifact = bytes(config.artifact_bytes) if include_artifact else None
        return KernelCandidate(
            candidate_id=candidate_id or self.new_id("cand"),
            shape_key=shape_key,
            config=config,
            created_tick=created_tick,
            artifact=artifact,
            compiled=include_artifact,
        )

    def _store_candidate(self, candidate: KernelCandidate) -> None:
        try:
            self.candidates.put(
                candidate.candidate_id,
                candidate,
                byte_size=candidate.memory_bytes,
            )
        except CapacityExceeded:
            self.metrics["memory_rejections"] += 1
            raise

    def _install_generation_locked(
        self,
        shape: ShapeIdentity,
        candidate: KernelCandidate,
        report: Any,
        *,
        reason: str,
        supersede_current: bool,
    ) -> ExecutionGeneration:
        tick = int(self.clock())
        authority = self.authorities.get(shape.key)
        if authority is None or authority.env_epoch_id != self.current_epoch.epoch_id:
            revision = 1
            fence_token = self._fence_token(
                "authority", shape.key, self.current_epoch.epoch_id, revision
            )
            authority = ShapeAuthority(
                shape=shape,
                env_epoch_id=self.current_epoch.epoch_id,
                revision=revision,
                fence_token=fence_token,
                current_generation_id=None,
                updated_tick=tick,
                status=GenerationStatus.ACTIVE,
            )
            self.authorities[shape.key] = authority

        old_generation_id = authority.current_generation_id
        old_generation = (
            self.generations.get(old_generation_id) if old_generation_id else None
        )
        if supersede_current and old_generation is not None:
            revision = authority.revision + 1
            fence_token = self._fence_token(
                "authority", shape.key, self.current_epoch.epoch_id, revision
            )
        else:
            revision = authority.revision
            fence_token = authority.fence_token

        generation_id = self.new_id("gen")
        plan_id = self.new_id("plan")
        graph_id = self.new_id("graph")
        workspace = self.pool.alloc(
            candidate.config.workspace_bytes,
            graph_id,
            generation_id=generation_id,
            contract_version=self.fingerprint.memory.version,
        )
        binding = GraphBinding(
            slot="graph_workspace",
            buffer_id=workspace.buffer_id,
            address=workspace.address,
            size=workspace.size,
            contract_version=workspace.contract_version,
        )
        graph = CaptureGraph(
            graph_id,
            generation_id=generation_id,
            shape_key=shape.key,
            candidate_id=candidate.candidate_id,
            plan_id=plan_id,
            fence_token=fence_token,
            bindings={"workspace": binding},
            captured_tick=tick,
            status="active",
        )
        plan = ExecutionPlan(
            plan_id=plan_id,
            generation_id=generation_id,
            shape_key=shape.key,
            candidate_id=candidate.candidate_id,
            config=candidate.config,
            environment_digest=self.fingerprint.digest,
            shape_digest=shape.digest,
            validation_digest=report.digest,
            kernel_digest=candidate.content_digest,
            required_domains=tuple(report.required_domain_ids),
            latency_us=candidate.config.latency_us,
            throughput_rps=1_000_000.0 / max(candidate.config.latency_us, 1e-9),
            workspace_bytes=candidate.config.workspace_bytes,
            memory_contract_version=self.fingerprint.memory.version,
            created_tick=tick,
            status=GenerationStatus.ACTIVE,
        )
        generation = ExecutionGeneration(
            generation_id=generation_id,
            shape_key=shape.key,
            env_epoch_id=self.current_epoch.epoch_id,
            env_digest=self.fingerprint.digest,
            shape_digest=shape.digest,
            revision=revision,
            fence_token=fence_token,
            candidate_id=candidate.candidate_id,
            plan_id=plan_id,
            graph_id=graph_id,
            created_tick=tick,
            status=GenerationStatus.ACTIVE,
        )

        self.plans.put(plan_id, plan, byte_size=512 + candidate.config.artifact_bytes)
        self.graphs.put(graph_id, graph, byte_size=512)
        self.generations.put(generation_id, generation, byte_size=512)

        authority.revision = revision
        authority.fence_token = fence_token
        authority.current_generation_id = generation_id
        authority.updated_tick = tick
        authority.status = GenerationStatus.ACTIVE

        cache_record = CachedPlanRecord(
            cache_key=plan.cache_key,
            env_digest=self.fingerprint.digest,
            shape_digest=shape.digest,
            shape_key=shape.key,
            shape=shape,
            config=candidate.config,
            plan_id=plan_id,
            generation_id=generation_id,
            validation_digest=report.digest,
            accepted_tick=tick,
        )
        self.cache.put(cache_record)

        if old_generation is not None and supersede_current:
            old_generation.status = GenerationStatus.REVOKED
            old_generation.revoked_tick = tick
            old_generation.revoke_reason = f"superseded_by:{generation_id}"
            old_graph = self.graphs.get(old_generation.graph_id)
            if old_graph is not None:
                old_graph.status = "revoked"
            self._reap_generation_if_idle_locked(old_generation.generation_id)

        self._audit(
            "generation_installed",
            reason=reason,
            shape_key=shape.key,
            generation_id=generation_id,
            revision=revision,
            plan_id=plan_id,
            graph_id=graph_id,
            candidate_id=candidate.candidate_id,
            old_generation_id=old_generation.generation_id if old_generation else None,
        )
        return generation

    def _reap_generation_if_idle_locked(self, generation_id: str) -> bool:
        active_tickets = [
            ticket
            for ticket in self.tickets.values()
            if ticket.generation_id == generation_id and ticket.status == "running"
        ]
        if active_tickets:
            return False
        generation = self.generations.get(generation_id)
        if generation is None:
            return True
        if generation.status != GenerationStatus.REVOKED:
            return True
        graph = self.graphs.get(generation.graph_id)
        if graph is not None and graph.status != "closed":
            graph.close(self.pool)
            graph.status = "closed"
            self.pool.reclaim_generation(generation_id)
        return True

    # ------------------------------------------------------------------
    # Tuning jobs and fenced publication
    # ------------------------------------------------------------------

    def start_tuning(
        self,
        shape_key: str,
        worker_id: str,
        config: KernelConfig,
        *,
        worker_term: int = 1,
        process_term: int | None = None,
    ) -> TuningJob:
        with self._lock:
            authority = self.authorities.get(shape_key)
            if authority is None:
                raise FenceViolation(f"no accepted authority for shape {shape_key}")
            if authority.status != GenerationStatus.ACTIVE:
                raise FenceViolation(f"authority for {shape_key} is not active")
            tick = int(self.clock())
            job_id = self.new_id("job")
            candidate = self._make_candidate(
                shape_key, config, tick=tick, candidate_id=self.new_id("cand"),
                include_artifact=False,
            )
            job = TuningJob(
                job_id=job_id,
                shape_key=shape_key,
                worker_id=worker_id,
                process_term=self.process_term if process_term is None else process_term,
                worker_term=worker_term,
                env_epoch_id=self.current_epoch.epoch_id,
                revision=authority.revision,
                fence_token=authority.fence_token,
                candidate_id=candidate.candidate_id,
                config=config,
                started_tick=tick,
                state=JobState.COMPILING,
                candidate=candidate,
            )
            try:
                self.jobs.put(job_id, job)
            except CapacityExceeded:
                self.metrics["memory_rejections"] += 1
                raise
            self.metrics["tuning_jobs_started"] += 1
            self._audit(
                "tuning_started",
                job_id=job_id,
                shape_key=shape_key,
                worker_id=worker_id,
                revision=authority.revision,
                fence_token=authority.fence_token,
                config=config.label(),
            )
            return job

    def compile_job(self, job_id: str, *, artifact_bytes: int | None = None) -> KernelCandidate:
        with self._lock:
            job = self.jobs[job_id]
            if job.state == JobState.CANCELED:
                raise FenceViolation(f"job {job_id} was canceled before compilation finished")
            candidate = job.candidate
            if candidate is None:
                candidate = self.candidates[job.candidate_id]
                job.candidate = candidate
            size = job.config.artifact_bytes if artifact_bytes is None else artifact_bytes
            candidate.artifact = bytes(size)
            candidate.compiled = True
            self._store_candidate(candidate)
            self.metrics["candidates_compiled"] += 1
            self._audit("candidate_compiled", job_id=job_id, candidate_id=candidate.candidate_id)
            return candidate

    def run_job_validation(
        self,
        job_id: str,
        *,
        interrupted: bool = False,
        run_domain_ids: Sequence[str] | None = None,
    ) -> Any:
        with self._lock:
            job = self.jobs[job_id]
            candidate = job.candidate or self.candidates[job.candidate_id]
            shape = self.shapes[job.shape_key]
            domains = self.shape_domains.get(job.shape_key) or make_value_domains(shape)
            report = validate_candidate(
                candidate,
                domains,
                interrupted=interrupted,
                run_domain_ids=run_domain_ids,
                started_tick=job.started_tick,
                finished_tick=int(self.clock()),
            )
            candidate.validation = report
            job.state = JobState.DONE if report.completed else JobState.VALIDATING
            self._audit(
                "validation_finished",
                job_id=job_id,
                candidate_id=candidate.candidate_id,
                gate_ok=report.gate_ok(),
                completed=report.completed,
                coverage_complete=report.coverage_complete,
                run_domains=list(report.run_domain_ids),
            )
            return report

    def publish_job(
        self,
        job_id: str,
        *,
        candidate: KernelCandidate | None = None,
        report: Any | None = None,
        published_tick: int | None = None,
    ) -> PublishReceipt:
        with self._lock:
            job = self.jobs[job_id]
            resolved_candidate = candidate or job.candidate or self.candidates[job.candidate_id]
            resolved_report = report or resolved_candidate.validation
            if resolved_report is None:
                raise ValidationGateError(f"job {job_id} has no validation report")
            publication = CandidatePublication(
                job_id=job.job_id,
                worker_id=job.worker_id,
                process_term=job.process_term,
                worker_term=job.worker_term,
                shape_key=job.shape_key,
                env_epoch_id=job.env_epoch_id,
                revision=job.revision,
                fence_token=job.fence_token,
                candidate=resolved_candidate,
                report=resolved_report,
                published_tick=int(self.clock()) if published_tick is None else published_tick,
            )
            return self.publish_candidate(publication)

    def _drop_publication_locked(
        self,
        publication: CandidatePublication,
        reason: str,
        *,
        action: str = "dropped_stale",
    ) -> PublishReceipt:
        if action == "dropped_stale":
            self.metrics["publications_dropped_stale"] += 1
        self._audit(
            "publication_rejected",
            action=action,
            reason=reason,
            job_id=publication.job_id,
            candidate_id=publication.candidate.candidate_id,
            shape_key=publication.shape_key,
            env_epoch_id=publication.env_epoch_id,
            revision=publication.revision,
            worker_id=publication.worker_id,
            process_term=publication.process_term,
            worker_term=publication.worker_term,
        )
        return PublishReceipt(
            accepted=False,
            action=action,
            reason=reason,
            candidate_id=publication.candidate.candidate_id,
        )

    def publish_candidate(self, publication: CandidatePublication) -> PublishReceipt:
        with self._lock:
            self.metrics["publications_total"] += 1
            epoch = self.epochs.get(str(publication.env_epoch_id))
            if epoch is None:
                return self._drop_publication_locked(
                    publication, "unknown_environment_epoch"
                )
            if epoch.status != GenerationStatus.ACTIVE:
                return self._drop_publication_locked(
                    publication,
                    f"environment_epoch_{epoch.epoch_id}_revoked:{epoch.reason}",
                )
            if publication.process_term != self.process_term:
                return self._drop_publication_locked(
                    publication,
                    f"process_term_mismatch:publication={publication.process_term}_"
                    f"current={self.process_term}",
                )

            authority = self.authorities.get(publication.shape_key)
            if authority is None or authority.env_epoch_id != publication.env_epoch_id:
                return self._drop_publication_locked(
                    publication, "shape_authority_not_in_environment_epoch"
                )
            if authority.revision != publication.revision:
                return self._drop_publication_locked(
                    publication,
                    f"authority_revision_superseded:publication={publication.revision}_"
                    f"current={authority.revision}",
                )
            if authority.fence_token != publication.fence_token:
                return self._drop_publication_locked(
                    publication, "authority_fence_token_mismatch"
                )

            job = self.jobs.get(publication.job_id)
            if job is None:
                return self._drop_publication_locked(publication, "unknown_tuning_job")
            if job.state == JobState.CANCELED:
                return self._drop_publication_locked(publication, "tuning_job_canceled")
            if (
                job.worker_id != publication.worker_id
                or job.process_term != publication.process_term
                or job.worker_term != publication.worker_term
                or job.revision != publication.revision
                or job.fence_token != publication.fence_token
            ):
                return self._drop_publication_locked(publication, "job_fence_binding_mismatch")
            if publication.candidate.candidate_id != job.candidate_id:
                return self._drop_publication_locked(
                    publication, "candidate_is_not_bound_to_job"
                )
            if publication.report.candidate_digest != publication.candidate.content_digest:
                return self._drop_publication_locked(
                    publication, "validation_report_does_not_bind_candidate"
                )

            if not publication.report.gate_ok():
                self.metrics["publications_rejected_invalid"] += 1
                reasons = "; ".join(publication.report.failure_reasons[:4])
                return self._drop_publication_locked(
                    publication,
                    "validation_gate_failed:" + reasons,
                    action="rejected_invalid",
                )

            try:
                self.candidates.put(
                    publication.candidate.candidate_id,
                    publication.candidate,
                    byte_size=publication.candidate.memory_bytes,
                )
            except CapacityExceeded as exc:
                self.metrics["memory_rejections"] += 1
                return self._drop_publication_locked(
                    publication, f"resource_limit:{exc}", action="rejected_resource_limit"
                )

            current_generation = self.generations.get(authority.current_generation_id or "")
            current_plan = (
                self.plans.get(current_generation.plan_id) if current_generation else None
            )
            if (
                current_plan is not None
                and publication.candidate.config.latency_us
                >= current_plan.config.latency_us * 0.98
            ):
                self.metrics["publications_accepted_not_selected"] += 1
                self._audit(
                    "candidate_accepted_not_selected",
                    candidate_id=publication.candidate.candidate_id,
                    shape_key=publication.shape_key,
                    latency_us=publication.candidate.config.latency_us,
                    current_latency_us=current_plan.config.latency_us,
                )
                return PublishReceipt(
                    accepted=True,
                    action="accepted_not_selected",
                    reason="valid but not faster than current authoritative plan",
                    candidate_id=publication.candidate.candidate_id,
                    generation_id=current_generation.generation_id if current_generation else None,
                )

            return self._promote_publication_locked(publication)

    def _promote_publication_locked(
        self, publication: CandidatePublication
    ) -> PublishReceipt:
        authority = self.authorities[publication.shape_key]
        shape = self.shapes[publication.shape_key]
        generation = self._install_generation_locked(
            shape,
            publication.candidate,
            publication.report,
            reason="validated_candidate_promoted",
            supersede_current=True,
        )
        self.metrics["publications_promoted"] += 1
        return PublishReceipt(
            accepted=True,
            action="promoted",
            reason="candidate passed full gate and became the sole authority",
            candidate_id=publication.candidate.candidate_id,
            generation_id=generation.generation_id,
            plan_id=generation.plan_id,
            graph_id=generation.graph_id,
            old_generation_id=authority.current_generation_id
            if authority.current_generation_id != generation.generation_id
            else None,
        )

    # ------------------------------------------------------------------
    # Environment / process / device recovery
    # ------------------------------------------------------------------

    def switch_environment(
        self,
        fingerprint: EnvironmentFingerprint,
        reason: str,
    ) -> EnvironmentEpoch:
        with self._lock:
            tick = int(self.clock())
            old_epoch = self.current_epoch
            old_epoch.status = GenerationStatus.REVOKED
            new_epoch_id = old_epoch.epoch_id + 1
            token = self._fence_token(
                "env",
                fingerprint.device_instance_id,
                fingerprint.device_incarnation,
                fingerprint.driver_generation,
                fingerprint.model_id,
                fingerprint.model_version,
                fingerprint.memory.version,
                new_epoch_id,
            )
            epoch = EnvironmentEpoch(
                epoch_id=new_epoch_id,
                fingerprint=fingerprint,
                fence_token=token,
                created_tick=tick,
                status=GenerationStatus.ACTIVE,
                reason=reason,
            )
            self.epochs.put(str(new_epoch_id), epoch, byte_size=512)
            self.current_epoch = epoch
            self.fingerprint = fingerprint
            self.pool.contract_version = fingerprint.memory.version

            for authority in list(self.authorities.values()):
                generation = (
                    self.generations.get(authority.current_generation_id or "")
                    if authority.current_generation_id
                    else None
                )
                if generation is not None:
                    generation.status = GenerationStatus.REVOKED
                    generation.revoked_tick = tick
                    generation.revoke_reason = f"environment_changed:{reason}"
                    graph = self.graphs.get(generation.graph_id)
                    if graph is not None:
                        graph.status = "revoked"
                    self._reap_generation_if_idle_locked(generation.generation_id)
                authority.status = GenerationStatus.REVOKED

            for job in self.jobs.values():
                if job.env_epoch_id == old_epoch.epoch_id and job.state not in {
                    JobState.DONE,
                    JobState.CANCELED,
                    JobState.FAILED,
                }:
                    job.state = JobState.CANCELED
                    job.finished_tick = tick
                    job.cancel_reason = f"environment_changed:{reason}"

            self.authorities.clear()
            self._audit(
                "environment_switched",
                reason=reason,
                old_epoch_id=old_epoch.epoch_id,
                new_epoch_id=new_epoch_id,
                fingerprint_digest=fingerprint.digest,
            )
            return epoch

    def change_shape_layout(
        self,
        old_shape_key: str,
        new_shape: ShapeIdentity,
        *,
        config: KernelConfig | None = None,
        domains: Sequence[Any] | None = None,
        reason: str = "tensor_layout_change",
    ) -> ExecutionGeneration:
        with self._lock:
            tick = int(self.clock())
            old_authority = self.authorities.get(old_shape_key)
            if old_authority is not None and old_authority.current_generation_id:
                generation = self.generations.get(old_authority.current_generation_id)
                if generation is not None:
                    generation.status = GenerationStatus.REVOKED
                    generation.revoked_tick = tick
                    generation.revoke_reason = reason
                    graph = self.graphs.get(generation.graph_id)
                    if graph is not None:
                        graph.status = "revoked"
                    self._reap_generation_if_idle_locked(generation.generation_id)
                old_authority.status = GenerationStatus.REVOKED

            for job in self.jobs.values():
                if job.shape_key == old_shape_key and job.state not in {
                    JobState.DONE,
                    JobState.CANCELED,
                    JobState.FAILED,
                }:
                    job.state = JobState.CANCELED
                    job.finished_tick = tick
                    job.cancel_reason = reason

            self._audit(
                "shape_layout_changed",
                reason=reason,
                old_shape_key=old_shape_key,
                new_shape_key=new_shape.key,
                new_shape_digest=new_shape.digest,
            )
            return self.bootstrap_shape(
                new_shape,
                config or baseline_kernel_config(),
                domains,
                reason=reason,
            )

    def roll_process(self, process_term: int | None = None) -> int:
        with self._lock:
            self.process_term = self.process_term + 1 if process_term is None else process_term
            for job in self.jobs.values():
                if job.state in {JobState.QUEUED, JobState.COMPILING, JobState.VALIDATING}:
                    job.state = JobState.CANCELED
                    job.finished_tick = int(self.clock())
                    job.cancel_reason = "process_replacement"
            self._audit("process_rolled", process_term=self.process_term)
            return self.process_term

    def recover_from_disk(
        self,
        known_shapes: Sequence[ShapeIdentity] | None = None,
    ) -> NodeRecoveryReport:
        with self._lock:
            tick = int(self.clock())
            env_digest = self.fingerprint.digest
            records = self.cache.records()
            candidates_by_shape: dict[str, CachedPlanRecord] = {}
            for record in records:
                if record.env_digest != env_digest:
                    continue
                if record.shape_key not in candidates_by_shape or (
                    record.config.latency_us
                    < candidates_by_shape[record.shape_key].config.latency_us
                ):
                    candidates_by_shape[record.shape_key] = record

            discarded = self.cache.prune_mismatch(env_digest)
            self.metrics["cache_records_discarded"] += discarded

            shapes = list(known_shapes or [])
            for record in candidates_by_shape.values():
                if record.shape not in shapes:
                    shapes.append(record.shape)

            restored: list[str] = []
            baselines: list[str] = []
            for shape in shapes:
                self.register_shape(shape)
                record = candidates_by_shape.get(shape.key)
                if record is None:
                    self.bootstrap_shape(shape, reason="device_recovery_baseline")
                    baselines.append(shape.key)
                    continue
                candidate = self._make_candidate(
                    shape.key,
                    record.config,
                    tick=tick,
                    candidate_id=self.new_id("cand"),
                )
                self._store_candidate(candidate)
                domains = make_value_domains(shape)
                report = validate_candidate(candidate, domains, finished_tick=tick)
                candidate.validation = report
                if not report.gate_ok():
                    self.bootstrap_shape(shape, reason="device_recovery_baseline")
                    baselines.append(shape.key)
                    continue
                self._install_generation_locked(
                    shape,
                    candidate,
                    report,
                    reason="persistent_cache_restore",
                    supersede_current=False,
                )
                restored.append(shape.key)
                self.metrics["cache_records_restored"] += 1

            report = NodeRecoveryReport(
                epoch_id=self.current_epoch.epoch_id,
                fingerprint_digest=env_digest,
                restored_shapes=restored,
                baseline_shapes=baselines,
                discarded_cache_records=discarded,
                recovery_tick=tick,
            )
            self._audit("device_recovered", **report.to_dict())
            return report

    # ------------------------------------------------------------------
    # Request path: every ticket is pinned to one immutable generation
    # ------------------------------------------------------------------

    def submit_request(
        self,
        request_id: str,
        shape_key: str,
        values: Sequence[float] | None = None,
        *,
        dtype: str | None = None,
        payload_bytes: int | None = None,
    ) -> WaitingRequest:
        with self._lock:
            existing = self.requests.get(request_id)
            if existing is not None:
                return existing
            shape = self.shapes.get(shape_key)
            if shape is None:
                raise FenceViolation(f"unknown shape {shape_key}")
            request_values = list(values) if values is not None else deterministic_values(
                (storage_element_count(shape),), "small_mixed"
            )
            use_dtype = dtype or shape.dtype
            byte_size = payload_bytes or (
                len(request_values) * DTYPE_ITEMSIZE.get(use_dtype, 4)
            )
            request = WaitingRequest(
                request_id=request_id,
                shape_key=shape_key,
                values=request_values,
                dtype=use_dtype,
                payload_bytes=byte_size,
                enqueued_tick=int(self.clock()),
            )
            self.waiting.put(
                request_id,
                request,
                byte_size=256 + len(request_values) * 8 + byte_size,
            )
            self.requests.put(
                request_id,
                request,
                byte_size=256 + len(request_values) * 8,
            )
            self.metrics["requests_submitted"] += 1
            self._audit("request_queued", request_id=request_id, shape_key=shape_key)
            return request

    def _queued_request(self, request_id: str) -> WaitingRequest:
        for request in self.waiting.items():
            if request.request_id == request_id:
                return request
        raise KeyError(f"request {request_id} is not waiting")

    def begin_request(self, request_id: str) -> RunTicket:
        with self._lock:
            request = self._queued_request(request_id)
            authority = self.authorities.get(request.shape_key)
            if authority is None or authority.current_generation_id is None:
                raise FenceViolation(f"no accepted generation for {request.shape_key}")
            generation = self.generations.get(authority.current_generation_id)
            if generation is None or generation.status != GenerationStatus.ACTIVE:
                raise FenceViolation(
                    f"authority generation for {request.shape_key} is not active"
                )
            if generation.fence_token != authority.fence_token:
                raise FenceViolation("authority fence and generation fence diverged")
            plan = self.plans[generation.plan_id]
            graph = self.graphs[generation.graph_id]
            graph.verify_bindings(self.pool)
            self.metrics["graph_verifications"] += 1

            ticket_id = self.new_id("ticket")
            item_size = DTYPE_ITEMSIZE.get(request.dtype, 4)
            input_buffer = self.pool.alloc(
                len(request.values) * item_size,
                ticket_id,
                generation_id=generation.generation_id,
                contract_version=plan.memory_contract_version,
            )
            output_buffer = self.pool.alloc(
                len(request.values) * item_size,
                ticket_id,
                generation_id=generation.generation_id,
                contract_version=plan.memory_contract_version,
            )
            ticket = RunTicket(
                ticket_id=ticket_id,
                request_id=request_id,
                generation_id=generation.generation_id,
                plan_id=plan.plan_id,
                graph_id=graph.graph_id,
                fence_token=generation.fence_token,
                env_epoch_id=generation.env_epoch_id,
                revision=generation.revision,
                shape_key=request.shape_key,
                input_buffer_id=input_buffer.buffer_id,
                output_buffer_id=output_buffer.buffer_id,
                started_tick=int(self.clock()),
            )
            self.tickets.put(ticket_id, ticket)
            self.waiting.pop(request_id)
            request.status = RequestStatus.RUNNING
            self._audit(
                "request_begun",
                request_id=request_id,
                ticket_id=ticket_id,
                generation_id=generation.generation_id,
                revision=generation.revision,
                graph_id=graph.graph_id,
                output_buffer_id=output_buffer.buffer_id,
            )
            return ticket

    def execute_ticket(
        self,
        ticket: RunTicket,
        *,
        scale: float = 1.0,
        bias: float = 0.0,
    ) -> RequestResult:
        with self._lock:
            if self.tickets.get(ticket.ticket_id) is None:
                raise FenceViolation(f"ticket {ticket.ticket_id} is not active")
            generation = self.generations[ticket.generation_id]
            plan = self.plans[ticket.plan_id]
            graph = self.graphs[ticket.graph_id]
            if generation.fence_token != ticket.fence_token:
                raise FenceViolation("ticket fence does not match its generation")
            if plan.generation_id != generation.generation_id or graph.generation_id != generation.generation_id:
                raise FenceViolation("ticket mixes plan or graph from another generation")
            graph.verify_bindings(self.pool)
            self.metrics["graph_verifications"] += 1
            input_buffer = self.pool.get(ticket.input_buffer_id)
            output_buffer = self.pool.get(ticket.output_buffer_id)
            if ticket.ticket_id not in input_buffer.pins or ticket.ticket_id not in output_buffer.pins:
                raise FenceViolation("request buffers lost their ticket pins")

            request = self.requests[ticket.request_id]
            shape = self.shapes[ticket.shape_key]
            actual = run_candidate_kernel(
                plan.config, shape, request.values, scale=scale, bias=bias
            )
            expected = reference_affine(
                shape.shape, shape.strides, request.values, request.dtype, scale, bias
            )
            check = check_outputs(actual, expected, request.dtype)
            if not check.passed:
                self._fail_ticket_locked(ticket, f"numeric check failed: {check.detail}")
                raise ValidationGateError(f"request {ticket.request_id} produced invalid output")

            values = [float(value) for value in actual if value is not None]
            checksum = short_digest(values, 16)
            result = RequestResult(
                request_id=ticket.request_id,
                ticket_id=ticket.ticket_id,
                generation_id=ticket.generation_id,
                plan_id=ticket.plan_id,
                graph_id=ticket.graph_id,
                output_buffer_id=ticket.output_buffer_id,
                values=values,
                checksum=checksum,
                elapsed_us=plan.latency_us,
                success=True,
            )
            self.results.put(
                request.request_id,
                result,
                byte_size=256 + len(values) * 8,
            )
            ticket.output_values = values
            ticket.status = "succeeded"
            ticket.elapsed_us = plan.latency_us
            self.tickets.pop(ticket.ticket_id)
            self.pool.release_and_reclaim(ticket.input_buffer_id, ticket.ticket_id)
            self.pool.release_and_reclaim(ticket.output_buffer_id, ticket.ticket_id)
            request.status = RequestStatus.SUCCEEDED
            self.metrics["requests_succeeded"] += 1
            self._reap_generation_if_idle_locked(ticket.generation_id)
            self._audit(
                "request_succeeded",
                request_id=request.request_id,
                ticket_id=ticket.ticket_id,
                generation_id=ticket.generation_id,
                checksum=checksum,
                output_buffer_id=ticket.output_buffer_id,
            )
            return result

    def serve_request(self, request_id: str, **kwargs: Any) -> RequestResult:
        ticket = self.begin_request(request_id)
        return self.execute_ticket(ticket, **kwargs)

    def serve_next(self, **kwargs: Any) -> RequestResult | None:
        request = self.waiting.peek()
        if request is None:
            return None
        return self.serve_request(request.request_id, **kwargs)

    def _fail_ticket_locked(self, ticket: RunTicket, error: str) -> None:
        self.tickets.pop(ticket.ticket_id)
        ticket.status = "failed"
        for buffer_id in (ticket.input_buffer_id, ticket.output_buffer_id):
            try:
                self.pool.release_and_reclaim(buffer_id, ticket.ticket_id)
            except KeyError:
                pass
        request = self.requests.get(ticket.request_id)
        if request is not None:
            request.status = RequestStatus.FAILED
        self.metrics["requests_failed"] += 1
        self._audit(
            "request_failed",
            request_id=ticket.request_id,
            ticket_id=ticket.ticket_id,
            generation_id=ticket.generation_id,
            error=error,
        )

    def fail_ticket(self, ticket_id: str, error: str = "injected_device_error") -> None:
        with self._lock:
            ticket = self.tickets[ticket_id]
            self._fail_ticket_locked(ticket, error)

    def retry_request(self, request_id: str) -> WaitingRequest:
        with self._lock:
            request = self.requests[request_id]
            if request.status == RequestStatus.SUCCEEDED:
                raise AutotuneError(f"request {request_id} already succeeded")
            request.attempts += 1
            request.status = RequestStatus.QUEUED
            self.waiting.put(
                request_id,
                request,
                byte_size=256 + len(request.values) * 8 + request.payload_bytes,
            )
            self.metrics["requests_retried"] += 1
            self._audit("request_retried", request_id=request_id, attempts=request.attempts)
            return request

    # ------------------------------------------------------------------
    # Verification and reporting
    # ------------------------------------------------------------------

    def assert_invariants(self) -> list[str]:
        violations: list[str] = []
        with self._lock:
            limits = self.limits
            if len(self.jobs) > limits.max_tuning_jobs:
                violations.append("tuning job map exceeded count limit")
            if len(self.candidates) > limits.max_candidates:
                violations.append("candidate map exceeded count limit")
            if len(self.plans) > limits.max_plans:
                violations.append("plan map exceeded count limit")
            if len(self.graphs) > limits.max_graphs:
                violations.append("graph map exceeded count limit")
            if len(self.waiting) > limits.max_waiting_requests:
                violations.append("waiting queue exceeded count limit")
            if len(self.tickets) > limits.max_active_tickets:
                violations.append("active ticket map exceeded limit")
            if self.candidates.total_bytes > limits.max_candidate_bytes:
                violations.append("candidate byte budget exceeded")
            if self.plans.total_bytes > limits.max_plan_bytes:
                violations.append("plan byte budget exceeded")
            if self.graphs.total_bytes > limits.max_graph_bytes:
                violations.append("graph byte budget exceeded")
            if self.waiting.total_bytes > limits.max_queued_bytes:
                violations.append("waiting byte budget exceeded")
            if self.pool.resident_bytes > limits.max_gpu_memory_bytes:
                violations.append("GPU memory budget exceeded")

            seen_addresses: dict[int, str] = {}
            for buffer in self.pool._buffers.values():  # noqa: SLF001 - validator invariant
                if buffer.address in seen_addresses:
                    violations.append(
                        f"buffer address collision {buffer.address:#x}: "
                        f"{seen_addresses[buffer.address]} and {buffer.buffer_id}"
                    )
                seen_addresses[buffer.address] = buffer.buffer_id
                if buffer.state == "allocated" and not buffer.pins:
                    violations.append(f"allocated buffer {buffer.buffer_id} has no owner pin")

            for shape_key, authority in self.authorities.items():
                if authority.status != GenerationStatus.ACTIVE or not authority.current_generation_id:
                    continue
                generation = self.generations.get(authority.current_generation_id)
                if generation is None:
                    violations.append(f"authority {shape_key} points to missing generation")
                    continue
                if generation.status != GenerationStatus.ACTIVE:
                    violations.append(f"authority {shape_key} points to revoked generation")
                if generation.fence_token != authority.fence_token:
                    violations.append(f"authority {shape_key} fence divergence")
                try:
                    plan = self.plans[generation.plan_id]
                    graph = self.graphs[generation.graph_id]
                except KeyError as exc:
                    violations.append(f"authority {shape_key} missing plan/graph: {exc}")
                    continue
                if plan.generation_id != generation.generation_id:
                    violations.append(f"plan {plan.plan_id} belongs to another generation")
                if graph.generation_id != generation.generation_id:
                    violations.append(f"graph {graph.graph_id} belongs to another generation")
                try:
                    graph.verify_bindings(self.pool)
                except Exception as exc:  # invariant collector reports all failures
                    violations.append(f"graph {graph.graph_id} binding invalid: {exc}")

            for result in self.results.values():
                if result.success:
                    expected_checksum = short_digest(result.values, 16)
                    if expected_checksum != result.checksum:
                        violations.append(f"result {result.request_id} checksum mismatch")
        return violations

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "process_id": self.process_id,
                "process_term": self.process_term,
                "current_epoch_id": self.current_epoch.epoch_id,
                "fingerprint_digest": self.fingerprint.digest,
                "counts": {
                    "epochs": len(self.epochs),
                    "authorities": len(self.authorities),
                    "shapes": len(self.shapes),
                    "jobs": len(self.jobs),
                    "candidates": len(self.candidates),
                    "plans": len(self.plans),
                    "graphs": len(self.graphs),
                    "generations": len(self.generations),
                    "waiting": len(self.waiting),
                    "active_tickets": len(self.tickets),
                    "results": len(self.results),
                    "cache_records": len(self.cache),
                    "audit_events": len(self.audit),
                },
                "memory_bytes": {
                    "pool_resident": self.pool.resident_bytes,
                    "candidates": self.candidates.total_bytes,
                    "plans": self.plans.total_bytes,
                    "graphs": self.graphs.total_bytes,
                    "waiting": self.waiting.total_bytes,
                    "results": self.results.total_bytes,
                    "cache": self.cache.usage()["bytes"],
                },
                "limits": {
                    "max_tuning_jobs": self.limits.max_tuning_jobs,
                    "max_candidates": self.limits.max_candidates,
                    "max_plans": self.limits.max_plans,
                    "max_graphs": self.limits.max_graphs,
                    "max_waiting_requests": self.limits.max_waiting_requests,
                    "max_active_tickets": self.limits.max_active_tickets,
                    "max_candidate_bytes": self.limits.max_candidate_bytes,
                    "max_plan_bytes": self.limits.max_plan_bytes,
                    "max_graph_bytes": self.limits.max_graph_bytes,
                    "max_queued_bytes": self.limits.max_queued_bytes,
                    "max_gpu_memory_bytes": self.limits.max_gpu_memory_bytes,
                },
                "metrics": dict(self.metrics),
                "pool": {
                    "allocations": self.pool.allocations,
                    "reclaims": self.pool.reclaims,
                    "compactions": self.pool.compactions,
                    "moved_live_buffers": self.pool.moved_live_buffers,
                },
                "authorities": {
                    key: {
                        "env_epoch_id": authority.env_epoch_id,
                        "revision": authority.revision,
                        "generation_id": authority.current_generation_id,
                        "status": authority.status.value,
                    }
                    for key, authority in self.authorities.items()
                },
                "audit_tail": self.audit.events()[-30:],
            }
