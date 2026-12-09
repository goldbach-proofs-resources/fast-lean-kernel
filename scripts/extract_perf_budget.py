#!/usr/bin/env python3
"""Turn a green profile_slowest.py --json baseline into a budget JSON for check_perf_budget.py.

Usage: python3 scripts/extract_perf_budget.py PROFILE.json [--headroom 1.5] [--default-cap-ms 500] [-o OUT.json]
       python3 scripts/extract_perf_budget.py --self-test
Every cap is the baseline measurement times the headroom, rounded up to 3 decimals (never below the
measurement, at least 0.001): max_total_wall_s, max_p90_ms, max_p99_ms and max_case_ms (= --default-cap-ms);
a case whose own headroom still exceeds the default cap is listed in per_case_max_ms.
The baseline must be green: any non-PASS case (UNSOUND_FALSE_ACCEPT / FALSE_REJECT / DECLINED / CRASH / TIMEOUT) makes the tool refuse (exit 1);
exit 2 = invalid report or arguments.
"""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import check_perf_budget as gate


class NotGreenError(Exception):
    """The baseline report contains non-PASS cases (UNSOUND_FALSE_ACCEPT / FALSE_REJECT / DECLINED / CRASH / TIMEOUT)."""


def round_up(value):
    """Smallest multiple of 0.001 that is >= value, at least 0.001 (check_perf_budget rejects caps <= 0)."""
    return max(math.ceil(value * 1000) / 1000, 0.001)


def extract(profile, headroom, cap_ms):
    """Budget dict for one baseline report; ValueError if the report is malformed, NotGreenError if it is not green."""
    measured, violations = gate.check(profile, gate.parse_budget({}))     # empty budget: only status violations
    if violations:
        raise NotGreenError("refusing to derive a budget from a baseline that is not green: "
                            + ", ".join(f"{v['target']} ({v['value']})" for v in violations))
    budget = {"max_total_wall_s": round_up(measured["total_wall_s"] * headroom),
              "max_p90_ms": round_up(measured["p90_ms"] * headroom),
              "max_p99_ms": round_up(measured["p99_ms"] * headroom),
              "max_case_ms": cap_ms}
    budget["per_case_max_ms"] = {case["path"]: round_up(1000 * case["seconds"] * headroom)
                                 for case in profile["cases"] if 1000 * case["seconds"] * headroom > cap_ms}
    return budget


def self_test():
    """Synthetic baseline: the emitted JSON passes check_perf_budget with 0 violations; refusal and exit codes."""
    profile = {"total_tests": 4, "total_wall_s": 2.0, "latency_s": {"p50": 0.01, "p90": 0.4, "p99": 0.9, "max": 1.0},
               "cases": [{"path": "bad/a.ndjson", "seconds": 0.4, "status": "PASS"},
                         {"path": "good/b.ndjson", "seconds": 0.9, "status": "PASS"},
                         {"path": "good/c.ndjson", "seconds": 0.01, "status": "PASS"},
                         {"path": "good/d.ndjson", "seconds": 0.0, "status": "PASS"}]}
    assert extract(profile, 1.5, 500.0) == {"max_total_wall_s": 3.0, "max_p90_ms": 600.0, "max_p99_ms": 1350.0,
                                           "max_case_ms": 500.0, "per_case_max_ms": {"bad/a.ndjson": 600.0, "good/b.ndjson": 1350.0}}
    assert extract(profile, 1.0, 500.0) == {"max_total_wall_s": 2.0, "max_p90_ms": 400.0, "max_p99_ms": 900.0,
                                           "max_case_ms": 500.0, "per_case_max_ms": {"good/b.ndjson": 900.0}}
    assert extract(profile, 1.0, 1e9)["per_case_max_ms"] == {}
    for headroom, cap in ((1.0, 500.0), (1.5, 500.0), (2.0, 0.001), (1.0, 1e9), (3.0, 100.0), (1.0, 0.001)):
        emitted = json.loads(json.dumps(extract(profile, headroom, cap)))        # what -o / stdout would carry
        assert gate.check(profile, gate.parse_budget(emitted))[1] == [], (headroom, cap)
    for status in ("UNSOUND_FALSE_ACCEPT", "FALSE_REJECT", "DECLINED", "CRASH(7)", "TIMEOUT"):
        broken = dict(profile, cases=[dict(profile["cases"][0], status=status)])
        try:
            extract(broken, 1.5, 500.0)
        except NotGreenError as exc:
            assert f"bad/a.ndjson ({status})" in str(exc)
        else:
            raise AssertionError(f"expected a refusal for {status}")

    def run(*argv):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return main(argv)

    def expect(code, *argv):
        try:
            assert run(*argv) == code, argv
        except SystemExit as exc:
            assert exc.code == code, argv

    with TemporaryDirectory() as temp:
        report, out, refused = Path(temp, "profile.json"), Path(temp, "budget.json"), Path(temp, "refused.json")
        report.write_text(json.dumps(profile), encoding="utf-8")
        assert run(str(report), "-o", str(out)) == 0
        assert json.loads(out.read_text(encoding="utf-8")) == extract(profile, 1.5, 500.0)
        assert run(str(report)) == 0
        for status in ("UNSOUND_FALSE_ACCEPT", "FALSE_REJECT", "DECLINED", "CRASH(7)", "TIMEOUT"):
            report.write_text(json.dumps(dict(profile, cases=[dict(profile["cases"][0], status=status)])), encoding="utf-8")
            assert run(str(report), "-o", str(refused)) == 1 and not refused.exists()
        for argv in ((str(report), "--headroom", "0.5"), (str(report), "--headroom", "nan"),
                     (str(report), "--headroom", "inf"), (str(report), "--default-cap-ms", "0"),
                     (str(report), "--default-cap-ms", "-1"), (str(report), "--default-cap-ms", "inf"),
                     (str(Path(temp, "absent.json")),), ()):
            expect(2, *argv)
        for text in ('{"cases": []}', '{"cases": [], "total_wall_s": 0.1, "latency_s": {"p90": 0.01, "p99": 0.01}}',
                     '{"cases": {}, "latency_s": {}}', "not json",
                     '{"cases": [{"path": "a", "status": "PASS", "seconds": "1"}], "latency_s": {"p90": 1, "p99": 1}, "total_wall_s": 1}'):
            report.write_text(text, encoding="utf-8")
            expect(2, str(report))
    print("self-test passed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("profile", nargs="?", type=Path, help="green JSON report from profile_slowest.py --json")
    parser.add_argument("--headroom", type=float, default=1.5, help="multiplier on every measurement (default 1.5, >= 1.0)")
    parser.add_argument("--default-cap-ms", type=float, default=500.0, help="default per-case cap in ms (default 500)")
    parser.add_argument("-o", "--out", type=Path, help="write the budget JSON here instead of stdout")
    parser.add_argument("--self-test", action="store_true", help="run built-in regression checks")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if args.profile is None:
        parser.error("provide a baseline profile JSON")
    if not math.isfinite(args.headroom) or args.headroom < 1.0 or not math.isfinite(args.default_cap_ms) or args.default_cap_ms <= 0:
        parser.error("--headroom must be finite and >= 1.0, --default-cap-ms finite and > 0")
    try:
        budget = extract(json.loads(args.profile.read_text(encoding="utf-8-sig")), args.headroom, args.default_cap_ms)
        text = json.dumps(budget, indent=2)
        if args.out is None:
            print(text)
        else:
            args.out.write_text(text + "\n", encoding="utf-8")
    except NotGreenError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
