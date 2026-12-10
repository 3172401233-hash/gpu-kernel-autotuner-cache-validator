import unittest

from gpu_autotune_validator.scenarios import run_adversarial_scenario, run_chaos_suite


class AcceptanceScenarioTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run_adversarial_scenario()

    def test_adversarial_scenario_all_guarantees_pass(self):
        self.assertTrue(
            self.report["passed"],
            "failures: " + repr(self.report.get("failures")),
        )
        failed = [check["name"] for check in self.report["checks"] if not check["passed"]]
        self.assertEqual(failed, [])

    def test_slo_contract(self):
        slo = self.report["slo"]
        self.assertLessEqual(slo["recovery_seconds"], 5.0)
        self.assertGreaterEqual(slo["throughput_ratio"], 0.75)
        self.assertLessEqual(slo["p99_ratio"], 1.15)
        self.assertTrue(slo["passed"])

    def test_chaos_suite_eight_seeds(self):
        suite = run_chaos_suite(cases=8)
        self.assertTrue(suite["passed"], suite["failed_seeds"])

    def test_threaded_stress_has_no_defects(self):
        threaded = self.report["threaded_stress"]
        self.assertEqual(threaded["unexpected_error_count"], 0, threaded["unexpected_errors"])
        self.assertEqual(threaded["violation_count"], 0, threaded["violations"])
        self.assertFalse(threaded["threads_still_alive"])


if __name__ == "__main__":
    unittest.main()
