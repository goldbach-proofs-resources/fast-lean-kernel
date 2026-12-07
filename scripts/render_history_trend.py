#!/usr/bin/env python3
"""Render Arena benchmark snapshots in the supplied milestone order."""

import argparse
import json
import math
from pathlib import Path

from bench_diff import load_run
from render_bench_report import md, row, split_arg


def read_snapshot(argument):
    label, path = split_arg(argument, "")
    run = load_run(path, label or Path(path).stem)
    return {
        "label": label or Path(path).stem,
        "total_tests": run["tests"],
        "bad_pass": run["bad"].get("PASS", 0),
        "good_pass": run["good"].get("PASS", 0),
        "wall_s": run["wall"],
        "false_accept": bool(run["bad"].get("UNSOUND_FALSE_ACCEPT") or run["unsound"]),
    }


def trend(snapshots):
    first = snapshots[0]
    previous = None
    milestones = []
    for snapshot in snapshots:
        delta = None
        if previous is not None and snapshot["total_tests"] == previous["total_tests"]:
            delta = {key: snapshot[key] - previous[key] for key in ("bad_pass", "good_pass", "wall_s")}
        speedup = None
        if snapshot["total_tests"] == first["total_tests"] and snapshot["wall_s"] > 0:
            factor = first["wall_s"] / snapshot["wall_s"]
            if math.isfinite(factor):
                speedup = factor
        milestones.append({**snapshot, "delta_previous": delta, "speedup_vs_first": speedup})
        previous = snapshot
    return {"milestones": milestones, "any_false_accept": any(s["false_accept"] for s in milestones)}


def markdown(report):
    lines = [
        "| Milestone | Cases | Bad PASS | Δ bad | Good PASS | Δ good | Wall (s) | Δ wall (s) | "
        "Speedup vs first | False accept |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for s in report["milestones"]:
        delta, factor = s["delta_previous"], s["speedup_vs_first"]
        lines.append(row([
            md(s["label"]).replace("\r", " "), s["total_tests"], s["bad_pass"],
            f"{delta['bad_pass']:+d}" if delta else "-", s["good_pass"],
            f"{delta['good_pass']:+d}" if delta else "-", f"{s['wall_s']:.3f}",
            f"{delta['wall_s']:+.3f}" if delta else "-",
            f"{factor:.3f}x" if factor is not None else "-",
            "**UNSOUND_FALSE_ACCEPT**" if s["false_accept"] else "—",
        ]))
    return "\n".join(lines)


def self_test():
    first = {"label": "start", "total_tests": 3, "bad_pass": 0, "good_pass": 1,
             "wall_s": 8.0, "false_accept": False}
    second = {**first, "label": "next", "bad_pass": 1, "good_pass": 2, "wall_s": 4.0}
    larger = {**second, "label": "expanded", "total_tests": 4, "wall_s": 3.0, "false_accept": True}
    report = trend([first, second, larger, second, {**second, "wall_s": 0.0}])
    a, b, c, d, e = report["milestones"]
    assert a["delta_previous"] is None and a["speedup_vs_first"] == 1
    assert b["delta_previous"] == {"bad_pass": 1, "good_pass": 1, "wall_s": -4.0}
    assert b["speedup_vs_first"] == 2
    assert c["delta_previous"] is None and c["speedup_vs_first"] is None
    assert d["delta_previous"] is None and d["speedup_vs_first"] == 2
    assert e["speedup_vs_first"] is None and report["any_false_accept"]
    assert markdown(report).count("**UNSOUND_FALSE_ACCEPT**") == 1
    print("self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", nargs="*", metavar="[LABEL=]JSON", help="oldest milestone first")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument("--strict", action="store_true", help="exit 1 if any snapshot records a false accept")
    parser.add_argument("--self-test", action="store_true", help="run the built-in checks")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.snapshots:
        parser.error("provide at least one benchmark snapshot")
    report = trend([read_snapshot(arg) for arg in args.snapshots])
    print(json.dumps(report, indent=2, allow_nan=False) if args.json else markdown(report))
    return int(args.strict and report["any_false_accept"])


if __name__ == "__main__":
    raise SystemExit(main())
