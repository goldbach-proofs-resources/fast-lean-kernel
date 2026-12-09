#!/usr/bin/env python3
"""Arena performance budget gate: a profile_slowest.py --json report checked against a JSON budget.

Usage: python3 scripts/check_perf_budget.py PROFILE.json BUDGET.json [--json] | --self-test
Budget keys, all optional: max_total_wall_s, max_p90_ms, max_p99_ms, max_case_ms (default per-case cap),
per_case_max_ms (object: case path -> cap). Any other key is rejected.
Exit status: 0 = within budget, 1 = non-PASS status (false accept / false reject / declined / crash / timeout) or over budget, 2 = invalid input.
"""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

BUDGET_KEYS = ("max_total_wall_s", "max_p90_ms", "max_p99_ms", "max_case_ms", "per_case_max_ms")
BAD_STATUS = ("UNSOUND_FALSE_ACCEPT", "FALSE_REJECT", "DECLINED", "TIMEOUT")
UNITS = {"total_wall_s": "s", "p90_ms": "ms", "p99_ms": "ms", "case": "ms", "status": ""}


def number(value, what, positive=False):
    """Finite number (strictly positive for budgets) or ValueError; booleans are not numbers."""
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{what} must be a finite {'positive' if positive else 'nonnegative'} number")
    return float(value)


def parse_budget(data):
    """Validated budget dict; unknown keys, non-positive caps and malformed per_case_max_ms are errors."""
    if not isinstance(data, dict) or not set(data) <= set(BUDGET_KEYS):
        raise ValueError("budget must be an object with only " + ", ".join(BUDGET_KEYS))
    per_case = data.get("per_case_max_ms", {})
    if not isinstance(per_case, dict) or not all(isinstance(k, str) and k.strip() for k in per_case):
        raise ValueError("per_case_max_ms must be an object keyed by case path")
    budget = {k: number(v, k, True) for k, v in data.items() if k != "per_case_max_ms"}
    budget["per_case_max_ms"] = {k: number(v, f"per_case_max_ms[{k}]", True) for k, v in per_case.items()}
    return budget


def check(profile, budget):
    """Return (measured, violations) for one profile report; a value equal to its budget is within it."""
    if not isinstance(profile, dict) or not isinstance(profile.get("cases"), list) or not isinstance(profile.get("latency_s"), dict):
        raise ValueError("profile must be a profile_slowest.py report with cases and latency_s")
    if not profile["cases"]:
        raise ValueError("profile cases must be non-empty")
    latency = profile["latency_s"]
    measured = {"cases": len(profile["cases"]),
                "total_wall_s": number(profile.get("total_wall_s"), "total_wall_s"),
                "p90_ms": 1000 * number(latency.get("p90"), "latency_s.p90"),
                "p99_ms": 1000 * number(latency.get("p99"), "latency_s.p99")}
    violations = []
    for key, limit in (("total_wall_s", budget.get("max_total_wall_s")), ("p90_ms", budget.get("max_p90_ms")),
                       ("p99_ms", budget.get("max_p99_ms"))):
        if limit is not None and measured[key] > limit:
            violations.append({"check": key, "target": "-", "value": measured[key], "budget": limit, "ratio": measured[key] / limit})
    for index, case in enumerate(profile["cases"]):
        if not isinstance(case, dict) or not isinstance(case.get("path"), str) or not isinstance(case.get("status"), str):
            raise ValueError(f"cases[{index}] needs a path and a status")
        path, status = case["path"], case["status"]
        if status != "PASS" or status in BAD_STATUS or status.startswith("CRASH"):
            violations.append({"check": "status", "target": path, "value": status, "budget": None, "ratio": None})
        limit = budget["per_case_max_ms"].get(path, budget.get("max_case_ms"))
        ms = 1000 * number(case.get("seconds"), f"{path}: seconds")
        if limit is not None and ms > limit:
            violations.append({"check": "case", "target": path, "value": ms, "budget": limit, "ratio": ms / limit})
    return measured, violations


def markdown(measured, violations, profile, budget):
    """GitHub Markdown gate report: headline numbers, then every violation with how far over budget it is."""
    verdict = "PASS" if not violations else f"FAIL ({len(violations)} violation(s))"
    lines = [f"=== Perf Budget Gate ({profile} vs {budget}) ===",
             f"cases: {measured['cases']}  total wall: {measured['total_wall_s']:.3f} s  "
             f"P90: {measured['p90_ms']:.3f} ms  P99: {measured['p99_ms']:.3f} ms",
             f"result: {verdict}", ""]
    if violations:
        lines += ["| Check | Target | Measured | Budget | Over by |", "| --- | --- | ---: | ---: | ---: |"]
        for v in violations:
            unit = UNITS[v["check"]]
            value = f"{v['value']:.3f} {unit}" if isinstance(v["value"], float) else v["value"]
            limit = f"{v['budget']:.3f} {unit}" if v["budget"] is not None else "-"
            over = f"{v['ratio']:.2f}x" if v["ratio"] is not None else "-"
            lines.append(f"| {v['check']} | {v['target']} | {value} | {limit} | {over} |")
    return "\n".join(lines)


def self_test():
    """Synthetic report: budget boundaries, per-case overrides, status violations and invalid inputs."""
    profile = {"total_tests": 4, "total_wall_s": 2.0, "latency_s": {"p50": 0.01, "p90": 0.4, "p99": 0.9, "max": 1.0},
               "cases": [{"path": "bad/a.ndjson", "seconds": 0.4, "status": "PASS"},
                         {"path": "good/b.ndjson", "seconds": 0.9, "status": "PASS"},
                         {"path": "good/c.ndjson", "seconds": 0.01, "status": "PASS"},
                         {"path": "good/d.ndjson", "seconds": 1.0, "status": "PASS"}]}
    budget = {"max_total_wall_s": 2.0, "max_p90_ms": 400, "max_p99_ms": 900, "max_case_ms": 1000,
              "per_case_max_ms": {"good/b.ndjson": 900}}
    measured, violations = check(profile, parse_budget(budget))
    assert violations == [] and (measured["cases"], measured["p90_ms"], measured["p99_ms"]) == (4, 400.0, 900.0)
    tight = dict(budget, max_total_wall_s=1.5, max_p90_ms=300, max_p99_ms=800,
                 per_case_max_ms={"good/b.ndjson": 800, "good/c.ndjson": 5})
    assert [(v["check"], v["target"], round(v["ratio"], 4)) for v in check(profile, parse_budget(tight))[1]] == [
        ("total_wall_s", "-", 1.3333), ("p90_ms", "-", 1.3333), ("p99_ms", "-", 1.125),
        ("case", "good/b.ndjson", 1.125), ("case", "good/c.ndjson", 2.0)]
    for status in ("UNSOUND_FALSE_ACCEPT", "FALSE_REJECT", "DECLINED", "CRASH(7)", "TIMEOUT", "MEASUREMENT_ERROR"):
        broken = dict(profile, cases=[dict(profile["cases"][0], status=status)])
        assert [v["value"] for v in check(broken, parse_budget({}))[1]] == [status]

    def run(*argv):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return main(argv)

    with TemporaryDirectory() as temp:
        report, caps = Path(temp, "profile.json"), Path(temp, "budget.json")
        report.write_text(json.dumps(profile), encoding="utf-8")
        for text in ('{"max_p90_s": 1}', '{"max_case_ms": 0}', '{"max_case_ms": "5"}', '{"per_case_max_ms": []}',
                     '{"per_case_max_ms": {"": 5}}', '{"max_p90_ms": NaN}', "[1, 2]"):
            caps.write_text(text, encoding="utf-8")
            try:
                run(str(report), str(caps))
            except SystemExit as exc:
                assert exc.code == 2, text
            else:
                raise AssertionError(f"expected exit 2: {text}")
        for text, code in (("{}", 0), (json.dumps(budget), 0), (json.dumps(tight), 1)):
            caps.write_text(text, encoding="utf-8")
            assert run(str(report), str(caps)) == code, text
        caps.write_text("{}", encoding="utf-8")
        for status in ("FALSE_REJECT", "DECLINED", "UNSOUND_FALSE_ACCEPT", "CRASH(7)", "TIMEOUT"):
            broken = dict(profile, cases=[dict(profile["cases"][0], status=status)])
            report.write_text(json.dumps(broken), encoding="utf-8")
            assert run(str(report), str(caps)) == 1, status
        for empty_report in ({"cases": []}, {"cases": [], "total_wall_s": 0.1, "latency_s": {"p90": 0.01, "p99": 0.01}}):
            report.write_text(json.dumps(empty_report), encoding="utf-8")
            try:
                run(str(report), str(caps))
            except SystemExit as exc:
                assert exc.code == 2, empty_report
            else:
                raise AssertionError(f"expected exit 2 for empty/invalid report: {empty_report}")
    print("self-test passed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("profile", nargs="?", type=Path, help="JSON from profile_slowest.py --json")
    parser.add_argument("budget", nargs="?", type=Path, help="JSON budget (see the module docstring)")
    parser.add_argument("--json", action="store_true", help="print the gate report as JSON")
    parser.add_argument("--self-test", action="store_true", help="run built-in regression checks")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if args.profile is None or args.budget is None:
        parser.error("provide a profile JSON and a budget JSON")
    try:
        load = lambda path: json.loads(Path(path).read_text(encoding="utf-8-sig"))
        measured, violations = check(load(args.profile), parse_budget(load(args.budget)))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    report = {"profile": str(args.profile), "budget": str(args.budget), "ok": not violations, **measured, "violations": violations}
    print(json.dumps(report, indent=2) if args.json else markdown(measured, violations, args.profile, args.budget))
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
