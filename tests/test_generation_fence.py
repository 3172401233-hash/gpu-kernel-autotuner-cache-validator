import dataclasses
import unittest

from gpu_autotune_validator import AutotuneCoordinator
from gpu_autotune_validator.scenarios import (
    fast_config,
    old_long_config,
    target_fingerprint_v1,
    target_shape,
    tail_bug_config,
)


class GenerationFenceTest(unittest.TestCase):
    def setUp(self):
        self.fingerprint = target_fingerprint_v1()
        self.shape = target_shape()
        self.coordinator = AutotuneCoordinator(self.fingerprint)
        self.baseline = self.coordinator.bootstrap_shape(self.shape)

    def test_late_old_publication_cannot_overwrite_promoted_candidate(self):
        old_job = self.coordinator.start_tuning(
            self.shape.key, "worker-old-long", old_long_config()
        )
        fast_job = self.coordinator.start_tuning(
            self.shape.key, "worker-fast", fast_config()
        )

        self.coordinator.compile_job(fast_job.job_id)
        self.coordinator.run_job_validation(fast_job.job_id)
        promoted = self.coordinator.publish_job(fast_job.job_id)
        self.assertTrue(promoted.accepted, promoted.reason)
        self.assertNotEqual(promoted.generation_id, self.baseline.generation_id)

        self.coordinator.compile_job(old_job.job_id)
        self.coordinator.run_job_validation(old_job.job_id)
        late = self.coordinator.publish_job(old_job.job_id)

        self.assertFalse(late.accepted)
        self.assertEqual(late.action, "dropped_stale")
        self.assertIn("authority_revision_superseded", late.reason)

        authority = self.coordinator.authorities[self.shape.key]
        self.assertEqual(authority.current_generation_id, promoted.generation_id)
        current = self.coordinator.generations[authority.current_generation_id]
        self.assertEqual(current.candidate_id, promoted.candidate_id)
        self.assertEqual(self.coordinator.assert_invariants(), [])

    def test_partial_failed_candidate_is_rejected_before_authority_change(self):
        job = self.coordinator.start_tuning(
            self.shape.key, "worker-partial", tail_bug_config()
        )
        candidate = self.coordinator.compile_job(job.job_id)
        report = self.coordinator.run_job_validation(job.job_id)
        receipt = self.coordinator.publish_job(job.job_id)

        self.assertFalse(report.gate_ok())
        self.assertFalse(receipt.accepted)
        self.assertEqual(receipt.action, "rejected_invalid")
        self.assertEqual(
            self.coordinator.authorities[self.shape.key].current_generation_id,
            self.baseline.generation_id,
        )
        self.assertNotIn(
            candidate.candidate_id,
            [generation.candidate_id for generation in self.coordinator.generations.values()],
        )

    def test_environment_change_revokes_epoch_and_discards_old_publication(self):
        job = self.coordinator.start_tuning(self.shape.key, "worker-old-env", fast_config())
        self.coordinator.compile_job(job.job_id)
        self.coordinator.run_job_validation(job.job_id)

        next_fingerprint = dataclasses.replace(
            self.fingerprint, model_version="v2.0"
        )
        epoch = self.coordinator.switch_environment(
            next_fingerprint, "model_hot_switch"
        )
        self.coordinator.bootstrap_shape(self.shape)

        receipt = self.coordinator.publish_job(job.job_id)
        self.assertEqual(epoch.epoch_id, 2)
        self.assertFalse(receipt.accepted)
        self.assertEqual(receipt.action, "dropped_stale")
        self.assertIn("environment_epoch_1_revoked", receipt.reason)

        authority = self.coordinator.authorities[self.shape.key]
        current = self.coordinator.generations[authority.current_generation_id]
        self.assertEqual(current.env_digest, next_fingerprint.digest)
        self.assertEqual(self.coordinator.assert_invariants(), [])

    def test_process_term_change_rejects_worker_from_replaced_process(self):
        job = self.coordinator.start_tuning(self.shape.key, "worker-old-process", fast_config())
        self.coordinator.compile_job(job.job_id)
        self.coordinator.run_job_validation(job.job_id)
        self.coordinator.roll_process(process_term=2)

        receipt = self.coordinator.publish_job(job.job_id)
        self.assertFalse(receipt.accepted)
        self.assertEqual(receipt.action, "dropped_stale")
        self.assertIn("process_term_mismatch", receipt.reason)
        self.assertEqual(
            self.coordinator.authorities[self.shape.key].current_generation_id,
            self.baseline.generation_id,
        )


if __name__ == "__main__":
    unittest.main()
