import unittest

from gpu_autotune_validator.models import KernelCandidate, KernelConfig, ShapeIdentity
from gpu_autotune_validator.numeric import (
    make_strided_domain,
    make_value_domains,
    validate_candidate,
)
from gpu_autotune_validator.scenarios import tail_bug_config


class NumericGateTest(unittest.TestCase):
    def setUp(self):
        self.shape = ShapeIdentity(name="tail-129", shape=(129,), dtype="float16")
        self.domains = make_value_domains(self.shape)

    def candidate(self, config, candidate_id="cand-test"):
        return KernelCandidate(
            candidate_id=candidate_id,
            shape_key=self.shape.key,
            config=config,
            created_tick=1,
            artifact=b"kernel",
            compiled=True,
        )

    def test_safe_candidate_passes_all_domains(self):
        from gpu_autotune_validator.scenarios import baseline_kernel_config

        report = validate_candidate(self.candidate(baseline_kernel_config()), self.domains)
        self.assertTrue(report.completed)
        self.assertTrue(report.coverage_complete)
        self.assertTrue(report.passed, report.failure_reasons)
        self.assertTrue(report.gate_ok())
        self.assertEqual(len(report.checks), len(self.domains))

    def test_tail_omission_fails_partial_shape(self):
        report = validate_candidate(self.candidate(tail_bug_config()), self.domains)
        self.assertTrue(report.completed)
        self.assertTrue(report.coverage_complete)
        self.assertFalse(report.passed)
        self.assertFalse(report.gate_ok())
        self.assertTrue(any(check.missing_elements > 0 for check in report.checks))

    def test_interrupted_validation_is_not_gate_ok(self):
        from gpu_autotune_validator.scenarios import fast_config

        report = validate_candidate(
            self.candidate(fast_config()),
            self.domains,
            interrupted=True,
            run_domain_ids=["zeros", "ones"],
        )
        self.assertFalse(report.completed)
        self.assertFalse(report.coverage_complete)
        self.assertFalse(report.gate_ok())
        self.assertEqual(report.run_domain_ids, ("zeros", "ones"))

    def test_stride_assumption_is_validated_by_layout_domain(self):
        strided_shape = ShapeIdentity(
            name="strided-64", shape=(64,), dtype="float16", strides=(1,)
        )
        domain = make_strided_domain(strided_shape)
        contiguous_only = self.candidate(
            KernelConfig(
                kernel_name="contiguous-only",
                tile_elements=8,
                tail_guard=True,
                stride_aware=False,
            ),
            candidate_id="cand-stride-bad",
        )
        bad_report = validate_candidate(contiguous_only, [domain])
        self.assertFalse(bad_report.gate_ok())

        from gpu_autotune_validator.scenarios import baseline_kernel_config

        good = self.candidate(
            baseline_kernel_config(), candidate_id="cand-stride-good"
        )
        good_report = validate_candidate(good, [domain])
        self.assertTrue(good_report.gate_ok(), good_report.failure_reasons)


if __name__ == "__main__":
    unittest.main()
