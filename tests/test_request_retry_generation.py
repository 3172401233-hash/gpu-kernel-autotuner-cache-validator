import dataclasses
import unittest

from gpu_autotune_validator import AutotuneCoordinator
from gpu_autotune_validator.models import MemoryContract
from gpu_autotune_validator.numeric import reference_affine
from gpu_autotune_validator.scenarios import target_fingerprint_v1, target_shape


class RequestGenerationTest(unittest.TestCase):
    def setUp(self):
        self.fingerprint = target_fingerprint_v1()
        self.shape = target_shape()
        self.coordinator = AutotuneCoordinator(self.fingerprint)
        self.generation = self.coordinator.bootstrap_shape(self.shape)

    def next_fingerprint(self, *, recovery=False):
        if recovery:
            return dataclasses.replace(
                self.fingerprint,
                device_incarnation=2,
                driver_generation=550002,
                model_version="v2.0",
                memory=MemoryContract(version=2, pool_generation=7, alignment_bytes=512),
            )
        return dataclasses.replace(self.fingerprint, model_version="v2.0")

    def test_distinct_request_values_route_to_private_outputs(self):
        checksums = []
        for index in range(12):
            values = [((index * 13 + element * 5) % 89) / 100.0
                      for element in range(self.shape.num_elements)]
            request_id = f"distinct-{index}"
            self.coordinator.submit_request(request_id, self.shape.key, values)
            result = self.coordinator.serve_request(request_id)
            expected = reference_affine(
                self.shape.shape, self.shape.strides, values, self.shape.dtype
            )
            from gpu_autotune_validator.models import short_digest

            self.assertEqual(result.checksum, short_digest(expected, 16))
            checksums.append(result.checksum)
        self.assertEqual(len({result.output_buffer_id for result in self.coordinator.results.values()}), 12)

    def test_inflight_ticket_pinned_to_old_generation_across_cutover(self):
        request_id = "inflight-cutover"
        self.coordinator.submit_request(request_id, self.shape.key)
        old_ticket = self.coordinator.begin_request(request_id)
        old_generation_id = old_ticket.generation_id
        self.assertEqual(old_generation_id, self.generation.generation_id)

        next_fingerprint = self.next_fingerprint()
        self.coordinator.switch_environment(next_fingerprint, "model_hot_switch")
        new_generation = self.coordinator.bootstrap_shape(self.shape)
        self.assertNotEqual(new_generation.generation_id, old_generation_id)

        result = self.coordinator.execute_ticket(old_ticket)
        self.assertTrue(result.success)
        self.assertEqual(result.generation_id, old_generation_id)
        self.assertEqual(
            self.coordinator.authorities[self.shape.key].current_generation_id,
            new_generation.generation_id,
        )

        self.coordinator.submit_request("after-cutover", self.shape.key)
        new_request = self.coordinator.serve_request("after-cutover")
        self.assertEqual(new_request.generation_id, new_generation.generation_id)
        self.assertEqual(self.coordinator.assert_invariants(), [])

    def test_retry_after_failure_uses_current_generation(self):
        request_id = "retry-cross-generation"
        self.coordinator.submit_request(request_id, self.shape.key)
        ticket = self.coordinator.begin_request(request_id)
        old_generation_id = ticket.generation_id
        self.coordinator.fail_ticket(ticket.ticket_id, "injected_device_error")

        next_fingerprint = self.next_fingerprint(recovery=True)
        self.coordinator.switch_environment(next_fingerprint, "device_recovery")
        new_generation = self.coordinator.bootstrap_shape(self.shape)

        retried = self.coordinator.retry_request(request_id)
        self.assertEqual(retried.attempts, 2)
        result = self.coordinator.serve_request(request_id)
        self.assertTrue(result.success)
        self.assertNotEqual(result.generation_id, old_generation_id)
        self.assertEqual(result.generation_id, new_generation.generation_id)
        self.assertEqual(self.coordinator.assert_invariants(), [])


if __name__ == "__main__":
    unittest.main()
