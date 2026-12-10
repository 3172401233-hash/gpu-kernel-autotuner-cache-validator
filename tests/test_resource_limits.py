import unittest

from gpu_autotune_validator import AutotuneCoordinator
from gpu_autotune_validator.errors import CapacityExceeded
from gpu_autotune_validator.models import KernelConfig, ResourceLimits
from gpu_autotune_validator.scenarios import (
    baseline_kernel_config,
    run_chaos_seed,
    target_fingerprint_v1,
    target_shape,
)


class ResourceLimitsTest(unittest.TestCase):
    def test_tuning_job_and_waiting_queue_caps_are_hard(self):
        limits = ResourceLimits(
            max_tuning_jobs=2,
            max_waiting_requests=2,
            max_request_records=10,
        )
        coordinator = AutotuneCoordinator(target_fingerprint_v1(), limits=limits)
        shape = target_shape()
        coordinator.bootstrap_shape(shape)

        coordinator.start_tuning(shape.key, "worker-1", baseline_kernel_config())
        coordinator.start_tuning(shape.key, "worker-2", baseline_kernel_config())
        with self.assertRaises(CapacityExceeded):
            coordinator.start_tuning(shape.key, "worker-3", baseline_kernel_config())

        coordinator.submit_request("queue-1", shape.key)
        coordinator.submit_request("queue-2", shape.key)
        with self.assertRaises(CapacityExceeded):
            coordinator.submit_request("queue-3", shape.key)

    def test_candidate_artifact_count_cap(self):
        limits = ResourceLimits(max_candidates=1, max_candidate_bytes=10**9)
        coordinator = AutotuneCoordinator(target_fingerprint_v1(), limits=limits)
        shape = target_shape()
        coordinator.bootstrap_shape(shape)
        job = coordinator.start_tuning(shape.key, "worker-cap", baseline_kernel_config())
        with self.assertRaises(CapacityExceeded):
            coordinator.compile_job(job.job_id)

    def _fast_job(self, coordinator, shape):
        config = KernelConfig(
            kernel_name="capacity-fast",
            tile_elements=32,
            tail_guard=True,
            stride_aware=True,
            latency_us=100.0,
            artifact_bytes=1024,
            workspace_bytes=4096,
        )
        job = coordinator.start_tuning(shape.key, "worker-capacity", config)
        coordinator.compile_job(job.job_id)
        coordinator.run_job_validation(job.job_id)
        return job

    def test_plan_count_cap(self):
        limits = ResourceLimits(max_plans=1, max_graphs=8, max_generation_records=8)
        coordinator = AutotuneCoordinator(target_fingerprint_v1(), limits=limits)
        shape = target_shape()
        coordinator.bootstrap_shape(shape)
        job = self._fast_job(coordinator, shape)
        with self.assertRaises(CapacityExceeded):
            coordinator.publish_job(job.job_id)

    def test_graph_count_cap(self):
        limits = ResourceLimits(max_plans=8, max_graphs=1, max_generation_records=8)
        coordinator = AutotuneCoordinator(target_fingerprint_v1(), limits=limits)
        shape = target_shape()
        coordinator.bootstrap_shape(shape)
        job = self._fast_job(coordinator, shape)
        with self.assertRaises(CapacityExceeded):
            coordinator.publish_job(job.job_id)

    def test_chaos_seed_stays_within_accounted_limits(self):
        result = run_chaos_seed(42, steps=60)
        self.assertEqual(result["violation_count"], 0, result["violations"])
        self.assertEqual(result["unexpected_error_count"], 0, result["unexpected_errors"])
        summary = result["summary"]
        limits = summary["limits"]
        memory = summary["memory_bytes"]
        self.assertLessEqual(memory["candidates"], limits["max_candidate_bytes"])
        self.assertLessEqual(memory["plans"], limits["max_plan_bytes"])
        self.assertLessEqual(memory["graphs"], limits["max_graph_bytes"])
        self.assertLessEqual(memory["waiting"], limits["max_queued_bytes"])
        self.assertLessEqual(memory["pool_resident"], limits["max_gpu_memory_bytes"])
        self.assertLessEqual(summary["counts"]["jobs"], limits["max_tuning_jobs"])
        self.assertLessEqual(summary["counts"]["waiting"], limits["max_waiting_requests"])


if __name__ == "__main__":
    unittest.main()
