from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .scenarios import run_adversarial_scenario, run_chaos_suite


def build_acceptance_report() -> dict[str, Any]:
    adversarial = run_adversarial_scenario()
    chaos = run_chaos_suite(cases=32)
    checks = list(adversarial.get("checks", []))
    chaos_check = {
        "name": "all_32_deterministic_chaos_seeds_pass",
        "passed": bool(chaos["passed"]),
        "detail": {
            "cases": chaos["cases"],
            "failed_seeds": chaos["failed_seeds"],
        },
    }
    checks.append(chaos_check)
    passed = bool(adversarial.get("passed")) and bool(chaos["passed"]) and chaos_check["passed"]
    return {
        "schema": "gpu-kernel-autotuner-cache-validator/1",
        "title": "GPU kernel autotuner generation-fence acceptance",
        "passed": passed,
        "checks": checks,
        "failures": adversarial.get("failures", []),
        "adversarial": {
            key: value
            for key, value in adversarial.items()
            if key not in {"checks", "failures"}
        },
        "chaos_suite": {
            "cases": chaos["cases"],
            "passed": chaos["passed"],
            "failed_seeds": chaos["failed_seeds"],
        },
    }


def write_report(report: dict[str, Any], output: str | Path) -> Path:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=False) + "\n")
    return path


def print_summary(report: dict[str, Any]) -> None:
    print(f"acceptance_passed={report['passed']}")
    for check in report["checks"]:
        marker = "PASS" if check["passed"] else "FAIL"
        detail = check.get("detail", "")
        if isinstance(detail, (dict, list)):
            detail = json.dumps(detail, ensure_ascii=False, sort_keys=True)
        print(f"[{marker}] {check['name']} {str(detail)[:500]}")
    slo = report.get("adversarial", {}).get("slo", {})
    if slo:
        print(
            "slo "
            f"recovery={slo.get('recovery_seconds')}s "
            f"throughput_ratio={slo.get('throughput_ratio'):.4f} "
            f"p99_ratio={slo.get('p99_ratio'):.4f} "
            f"local_ops/s={slo.get('local_ops_per_second'):.1f}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m gpu_autotune_validator",
        description="Validate generation-fenced GPU kernel autotuner guarantees.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    acceptance_parser = subparsers.add_parser("acceptance", help="run strict acceptance report")
    acceptance_parser.add_argument(
        "--output",
        default="artifacts/gpu-autotuner-report.json",
        help="JSON report path",
    )
    acceptance_parser.add_argument("--strict", action="store_true", help="exit non-zero on failure")

    demo_parser = subparsers.add_parser("demo", help="run the main adversarial scenario")
    demo_parser.add_argument("--output", default="")

    chaos_parser = subparsers.add_parser("chaos", help="run deterministic chaos seeds")
    chaos_parser.add_argument("--cases", type=int, default=32)
    chaos_parser.add_argument("--output", default="")

    args = parser.parse_args(argv)
    if args.command == "acceptance":
        report = build_acceptance_report()
        path = write_report(report, args.output)
        print_summary(report)
        print(f"report={path}")
        if args.strict and not report["passed"]:
            return 1
        return 0

    if args.command == "demo":
        report = run_adversarial_scenario()
        output_report = {
            "passed": report["passed"],
            "checks": report["checks"],
            "slo": report["slo"],
            "threaded_stress": report["threaded_stress"],
        }
        if args.output:
            path = write_report(output_report, args.output)
            print(f"report={path}")
        print_summary(output_report)
        return 0 if report["passed"] else 1

    if args.command == "chaos":
        suite = run_chaos_suite(cases=args.cases)
        summary = {
            "passed": suite["passed"],
            "cases": suite["cases"],
            "failed_seeds": suite["failed_seeds"],
            "seeds": [
                {
                    "seed": seed["seed"],
                    "violation_count": seed["violation_count"],
                    "unexpected_error_count": seed["unexpected_error_count"],
                    "stats": seed["stats"],
                }
                for seed in suite["seeds"]
            ],
        }
        if args.output:
            path = write_report(summary, args.output)
            print(f"report={path}")
        print(json.dumps({"passed": suite["passed"], "failed_seeds": suite["failed_seeds"]},
                         ensure_ascii=False))
        return 0 if suite["passed"] else 1

    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
