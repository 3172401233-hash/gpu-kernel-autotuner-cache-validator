import unittest

from gpu_autotune_validator import AutotuneCoordinator
from gpu_autotune_validator.errors import MemoryPressureError
from gpu_autotune_validator.memory import BufferInUse, BufferPool
from gpu_autotune_validator.scenarios import target_fingerprint_v1, target_shape


class MemoryGraphTest(unittest.TestCase):
    def setUp(self):
        self.fingerprint = target_fingerprint_v1()
        self.shape = target_shape()
        self.coordinator = AutotuneCoordinator(self.fingerprint)
        self.generation = self.coordinator.bootstrap_shape(self.shape)
        self.graph = self.coordinator.graphs[self.generation.graph_id]
        self.workspace_id = self.graph.bindings["workspace"].buffer_id

    def test_graph_buffer_is_pinned_against_reclaim(self):
        with self.assertRaises(BufferInUse):
            self.coordinator.pool.reclaim(self.workspace_id)
        self.graph.verify_bindings(self.coordinator.pool)

    def test_compaction_reclaims_free_blocks_but_not_graph_addresses(self):
        before = self.graph.address_fingerprint()
        temporary = self.coordinator.pool.alloc(4096, "temporary-owner")
        self.coordinator.pool.release(temporary.buffer_id, "temporary-owner")

        result = self.coordinator.pool.compact()

        self.assertIn(temporary.buffer_id, result["reclaimed_buffers"])
        self.assertTrue(result["addresses_stable"])
        self.assertEqual(self.graph.address_fingerprint(), before)
        self.graph.verify_bindings(self.coordinator.pool)
        self.assertIn(self.workspace_id, self.coordinator.pool._buffers)

    def test_pool_budget_is_hard(self):
        pool = BufferPool(budget_bytes=1024, contract_version=1)
        pool.alloc(512, "owner-a")
        with self.assertRaises(MemoryPressureError):
            pool.alloc(2048, "owner-b")

    def test_contract_change_is_detected_by_captured_graph(self):
        buffer = self.coordinator.pool.get(self.workspace_id)
        buffer.contract_version = 99
        with self.assertRaises(Exception):
            self.graph.verify_bindings(self.coordinator.pool)

    def test_revoked_generation_graph_is_closed_after_inflight_drains(self):
        request_id = "drain-request"
        self.coordinator.submit_request(request_id, self.shape.key)
        result = self.coordinator.serve_request(request_id)
        self.assertEqual(result.generation_id, self.generation.generation_id)

        next_fingerprint = self.fingerprint.__class__(
            device_instance_id=self.fingerprint.device_instance_id,
            device_incarnation=2,
            driver_generation=self.fingerprint.driver_generation,
            driver_version=self.fingerprint.driver_version,
            model_id=self.fingerprint.model_id,
            model_version=self.fingerprint.model_version,
            memory=self.fingerprint.memory.__class__(
                version=2,
                pool_generation=7,
                alignment_bytes=512,
            ),
        )
        self.coordinator.switch_environment(next_fingerprint, "device_recovery")
        self.coordinator.bootstrap_shape(self.shape)

        self.assertEqual(self.graph.status, "closed")
        self.assertNotIn(self.workspace_id, self.coordinator.pool._buffers)
        self.assertEqual(self.coordinator.assert_invariants(), [])


if __name__ == "__main__":
    unittest.main()
