import dataclasses
import unittest

from gpu_autotune_validator import AutotuneCoordinator
from gpu_autotune_validator.cache import PlanCache
from gpu_autotune_validator.models import MemoryContract
from gpu_autotune_validator.scenarios import fast_config, target_fingerprint_v1, target_shape


class RecoveryCacheTest(unittest.TestCase):
    def test_exact_fingerprint_cache_record_is_restored(self):
        fingerprint = target_fingerprint_v1()
        shape = target_shape()
        disk_cache = PlanCache()

        first = AutotuneCoordinator(fingerprint, cache=disk_cache)
        generation = first.bootstrap_shape(shape, fast_config())
        self.assertEqual(len(disk_cache), 1)

        recovered = AutotuneCoordinator(
            fingerprint, cache=disk_cache, process_term=2
        )
        report = recovered.recover_from_disk([shape])
        self.assertEqual(report.restored_shapes, [shape.key])
        self.assertEqual(report.discarded_cache_records, 0)

        authority = recovered.authorities[shape.key]
        current = recovered.generations[authority.current_generation_id]
        plan = recovered.plans[current.plan_id]
        self.assertEqual(plan.environment_digest, fingerprint.digest)
        self.assertEqual(plan.config.kernel_name, fast_config().kernel_name)

        recovered.submit_request("restored-request", shape.key)
        result = recovered.serve_request("restored-request")
        self.assertTrue(result.success)
        self.assertEqual(result.generation_id, current.generation_id)
        self.assertEqual(recovered.assert_invariants(), [])

    def test_changed_device_contract_discards_previous_tenure_cache(self):
        old_fingerprint = target_fingerprint_v1()
        shape = target_shape()
        disk_cache = PlanCache()
        first = AutotuneCoordinator(old_fingerprint, cache=disk_cache)
        first.bootstrap_shape(shape)
        self.assertEqual(len(disk_cache), 1)

        new_fingerprint = dataclasses.replace(
            old_fingerprint,
            device_incarnation=2,
            driver_generation=550002,
            memory=MemoryContract(version=2, pool_generation=7, alignment_bytes=512),
        )
        recovered = AutotuneCoordinator(new_fingerprint, cache=disk_cache)
        report = recovered.recover_from_disk([shape])

        self.assertEqual(report.discarded_cache_records, 1)
        self.assertEqual(report.restored_shapes, [])
        self.assertEqual(report.baseline_shapes, [shape.key])
        self.assertEqual(len(disk_cache), 1)
        self.assertTrue(
            all(record.env_digest == new_fingerprint.digest for record in disk_cache.records())
        )
        self.assertEqual(recovered.assert_invariants(), [])


if __name__ == "__main__":
    unittest.main()
