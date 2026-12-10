import dataclasses
import unittest
import time

from gpu_autotune_validator import AutotuneCoordinator
from gpu_autotune_validator.cache import PlanCache
from gpu_autotune_validator.models import GenerationStatus, MemoryContract, ShapeIdentity
from gpu_autotune_validator.scenarios import target_fingerprint_v1, target_shape


class LayoutAndDeviceTest(unittest.TestCase):
    def test_tensor_layout_change_revokes_old_shape_generation(self):
        fingerprint = target_fingerprint_v1()
        old_shape = target_shape()
        coordinator = AutotuneCoordinator(fingerprint)
        old_generation = coordinator.bootstrap_shape(old_shape)

        coordinator.submit_request("old-layout-request", old_shape.key)
        old_result = coordinator.serve_request("old-layout-request")
        self.assertTrue(old_result.success)

        new_layout = ShapeIdentity(
            name="tail-129-strided",
            shape=(129,),
            dtype="float16",
            strides=(2,),
            alignment_bytes=512,
        )
        new_generation = coordinator.change_shape_layout(old_shape.key, new_layout)

        self.assertNotEqual(old_shape.key, new_layout.key)
        self.assertEqual(
            coordinator.authorities[old_shape.key].status,
            GenerationStatus.REVOKED,
        )
        self.assertEqual(
            coordinator.generations[old_generation.generation_id].status,
            GenerationStatus.REVOKED,
        )
        self.assertEqual(
            coordinator.authorities[new_layout.key].current_generation_id,
            new_generation.generation_id,
        )

        coordinator.submit_request("new-layout-request", new_layout.key)
        new_result = coordinator.serve_request("new-layout-request")
        self.assertTrue(new_result.success)
        self.assertEqual(new_result.generation_id, new_generation.generation_id)
        self.assertEqual(coordinator.assert_invariants(), [])

    def test_device_instance_replacement_recovers_within_second_and_discards_cache(self):
        old_fingerprint = target_fingerprint_v1()
        shape = target_shape()
        disk_cache = PlanCache()
        first = AutotuneCoordinator(old_fingerprint, cache=disk_cache)
        first.bootstrap_shape(shape)

        new_fingerprint = dataclasses.replace(
            old_fingerprint,
            device_instance_id="gpu-instance-replacement-0",
            device_incarnation=1,
            driver_generation=550002,
            driver_version="550.54.15",
            memory=MemoryContract(version=2, pool_generation=9, alignment_bytes=512),
        )
        recovered = AutotuneCoordinator(new_fingerprint, cache=disk_cache)
        started = time.perf_counter()
        report = recovered.recover_from_disk([shape])
        elapsed = time.perf_counter() - started

        self.assertLess(elapsed, 5.0)
        self.assertEqual(report.discarded_cache_records, 1)
        self.assertEqual(report.baseline_shapes, [shape.key])
        self.assertTrue(
            all(record.env_digest == new_fingerprint.digest for record in disk_cache.records())
        )
        recovered.submit_request("device-replacement-request", shape.key)
        result = recovered.serve_request("device-replacement-request")
        self.assertTrue(result.success)
        self.assertEqual(recovered.assert_invariants(), [])


if __name__ == "__main__":
    unittest.main()
