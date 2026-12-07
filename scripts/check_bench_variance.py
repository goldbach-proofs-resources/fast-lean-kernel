#!/usr/bin/env python3
"""Compare outcomes and elapsed times across repeated Arena benchmark JSON reports."""

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
from statistics import mean, median, stdev


def load_run(path):
    try:
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
        summary = doc["summary"]
        counts = {}
        for category in ("bad", "good"):
            statuses = summary[category]
            if not isinstance(statuses, dict) or any(
                type(n) is not int or n < 0 for n in statuses.values()
            ):
                raise ValueError(f"{category} must map status names to nonnegative integers")
            counts[category] = statuses
        total = summary["total_tests"]
        if type(total) is not int or total != sum(sum(s.values()) for s in counts.values()):
            raise ValueError("total_tests must equal the sum of the status counts")
        wall = summary["total_wall_s"]
        if type(wall) not in (int, float) or not 0 <= wall < math.inf:
            raise ValueError("total_wall_s must be a finite nonnegative number")
        paths = doc["unsound"]
        if not isinstance(paths, list) or any(not isinstance(p, str) or not p for p in paths):
            raise ValueError("unsound must be a list of nonempty path strings")
        return {**counts, "unsound": sorted(set(paths)), "wall_s": float(wall), "file": str(path)}
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def compare(runs, limit):
    baseline = runs[0]
    drift = []
    false_accepts = []
    for index, run in enumerate(runs, 1):
        changed = [key for key in ("bad", "good", "unsound") if run[key] != baseline[key]]
        if changed:
            drift.append({"run": index, "fields": changed})
        if run["bad"].get("UNSOUND_FALSE_ACCEPT", 0) or run["unsound"]:
            false_accepts.append(index)
    times = [r["wall_s"] for r in runs]
    # Keep the midpoint representable when the two central float values are very large.
    midpoint = float(median(map(Fraction, times)))
    average = mean(times)
    deviation = stdev(times)
    # Nonnegative times with zero mean are all zero (the producer rounds to milliseconds).
    cv = (deviation / average) * 100 if average else 0.0
    over_limit = limit is not None and cv > limit
    return {
        "runs": runs, "drift": drift, "false_accept_runs": false_accepts,
        "wall_s": {"min": min(times), "median": midpoint, "mean": average, "stdev": deviation},
        "cv_percent": cv, "max_cv_percent": limit, "over_limit": over_limit,
        "exit_code": int(bool(drift or false_accepts or over_limit)),
    }


def markdown(report):
    stats = report["wall_s"]
    lines = [
        f"## Arena repeatability: {'FAIL' if report['exit_code'] else 'PASS'}",
        "", "| Min (s) | Median (s) | Mean (s) | Sample SD (s) | CV (%) |",
        "| ---: | ---: | ---: | ---: | ---: |",
        f"| {stats['min']:.6g} | {stats['median']:.6g} | {stats['mean']:.6g} | "
        f"{stats['stdev']:.6g} | {report['cv_percent']:.6g} |",
        "", "| Run | Input | Wall time (s) | Changed since run 1 | False accept |",
        "| ---: | --- | ---: | --- | --- |",
    ]
    changed = {d["run"]: ", ".join(d["fields"]) for d in report["drift"]}
    failed = set(report["false_accept_runs"])
    for i, run in enumerate(report["runs"], 1):
        name = run["file"].replace("|", "\\|").replace("\n", " ").replace("\r", " ")
        lines.append(f"| {i} | {name} | {run['wall_s']:.6g} | {changed.get(i, '—')} | "
                     f"{'yes' if i in failed else 'no'} |")
    if report["max_cv_percent"] is not None:
        status = "exceeded" if report["over_limit"] else "met"
        lines.extend(["", f"CV limit {report['max_cv_percent']:.6g}%: {status}."])
    return "\n".join(lines)


def self_test():
    base = {"file": "a", "wall_s": 1, "bad": {"PASS": 1}, "good": {"PASS": 1}, "unsound": []}
    runs = [dict(base, wall_s=t) for t in (1, 2, 3)]
    report = compare(runs, 50)
    assert report["wall_s"] == {"min": 1, "median": 2, "mean": 2, "stdev": 1}
    assert report["cv_percent"] == 50 and report["exit_code"] == 0
    assert compare(runs, 49.9)["exit_code"] == 1
    assert compare([dict(base, wall_s=0)] * 2, 0)["exit_code"] == 0
    other = dict(base, good={"FALSE_REJECT": 1})
    assert compare([base, other], None)["drift"] == [{"run": 2, "fields": ["good"]}]
    unsound = dict(base, unsound=["bad/example.ndjson"])
    report = compare([unsound, unsound], None)
    assert report["false_accept_runs"] == [1, 2] and not report["drift"] and report["exit_code"] == 1
    print("self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", metavar="RUN.json", nargs="*", type=Path)
    parser.add_argument("--max-cv", type=float, metavar="PERCENT",
                        help="fail if sample CV exceeds this percentage (all-zero times give 0%%)")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    parser.add_argument("--self-test", action="store_true", help="run built-in checks")
    args = parser.parse_args()
    if args.max_cv is not None and (not math.isfinite(args.max_cv) or args.max_cv < 0):
        parser.error("--max-cv must be a finite nonnegative percentage")
    if args.self_test:
        self_test()
        return 0
    if len(args.inputs) < 2:
        parser.error("provide at least two benchmark reports")
    try:
        result = compare([load_run(path) for path in args.inputs], args.max_cv)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False) if args.json else markdown(result))
    return result["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
