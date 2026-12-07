#!/usr/bin/env python3
"""Group all cases from a profile_slowest.py JSON report into regression tiers."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


TIERS = ("smoke", "standard", "heavy")


def build_manifest(profile, fast_ms, slow_ms):
    if not (0 <= fast_ms < slow_ms < math.inf):
        raise ValueError("thresholds must be finite and satisfy 0 <= fast-ms < slow-ms")
    if not isinstance(profile, dict) or not isinstance(profile.get("cases"), list):
        raise ValueError("expected a profile_slowest.py report with a cases list")
    cases = profile["cases"]
    if "total_tests" in profile:
        total = profile["total_tests"]
        if type(total) is not int or total != len(cases):
            raise ValueError("total_tests does not match the number of cases")

    groups = {tier: [] for tier in TIERS}
    seen = set()
    fast_s, slow_s = fast_ms / 1000, slow_ms / 1000
    for index, case in enumerate(cases):
        if not isinstance(case, dict):
            raise ValueError(f"cases[{index}] must be an object")
        path, seconds = case.get("path"), case.get("seconds")
        size, status = case.get("bytes"), case.get("status")
        if not isinstance(path, str) or not path.strip() or path in seen:
            raise ValueError(f"cases[{index}] has a missing or duplicate path: {path!r}")
        if type(seconds) not in (int, float) or not 0 <= seconds < math.inf:
            raise ValueError(f"{path}: seconds must be finite and nonnegative")
        if type(size) is not int or size < 0 or not isinstance(status, str) or not status.strip():
            raise ValueError(f"{path}: expected nonnegative integer bytes and a nonempty status")
        seen.add(path)
        if status == "TIMEOUT" or seconds >= slow_s:
            tier = "heavy"
        elif seconds < fast_s:
            tier = "smoke"
        else:
            tier = "standard"
        groups[tier].append(case)

    # Case durations can overlap in a parallel run. Shares use summed case seconds.
    total_seconds = math.fsum(case["seconds"] for case in cases)
    tiers = {}
    for name, members in groups.items():
        seconds = math.fsum(case["seconds"] for case in members)
        tiers[name] = {
            "count": len(members), "bytes": sum(case["bytes"] for case in members),
            "seconds": seconds, "time_share_pct": seconds / total_seconds * 100 if total_seconds else 0.0,
            "paths": sorted(case["path"] for case in members),
        }
    return {"fast_ms": fast_ms, "slow_ms": slow_ms, "total_cases": len(cases),
            "total_bytes": sum(t["bytes"] for t in tiers.values()), "total_case_seconds": total_seconds,
            "tiers": tiers}


def markdown(result):
    fast, slow = result["fast_ms"], result["slow_ms"]
    lines = [
        f"Smoke: < {fast:g} ms. Standard: {fast:g} to < {slow:g} ms. Heavy: >= {slow:g} ms or TIMEOUT.",
        "", "| Tier | Cases | Bytes | Case seconds | Share of case time |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, tier in result["tiers"].items():
        lines.append(f"| {name} | {tier['count']} | {tier['bytes']} | "
                     f"{tier['seconds']:.6f} | {tier['time_share_pct']:.2f}% |")
    return "\n".join(lines)


def self_test():
    def case(path, ms, status="PASS"):
        return {"path": path, "seconds": ms / 1000, "bytes": 10, "status": status}

    cases = [case("z", 49), case("c", 50), case("b", 499), case("e", 500),
             case("a", 0), case("d", 2, "TIMEOUT")]
    profile = {"cases": cases, "total_tests": 6, "total_wall_s": 0.5, "top": cases[:1]}
    result = build_manifest(profile, 50, 500)
    tiers = result["tiers"]
    assert [tiers[t]["paths"] for t in TIERS] == [["a", "z"], ["b", "c"], ["d", "e"]]
    assert result["total_bytes"] == 60 and all(t["bytes"] == 20 for t in tiers.values())
    assert math.isclose(tiers["heavy"]["time_share_pct"], 100 * 502 / 1100)
    assert build_manifest(dict(profile, cases=cases[::-1]), 50, 500) == result
    zero = build_manifest({"cases": [case("x", 0)]}, 50, 500)["tiers"]
    assert zero["heavy"]["paths"] == [] and all(t["time_share_pct"] == 0 for t in zero.values())
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "profile.json"
        path.write_text(json.dumps(profile), encoding="utf-8")
        cmd = [sys.executable, __file__, str(path)]
        for extra in (["--fast-ms", "-1"], ["--slow-ms", "50"], ["--slow-ms", "nan"]):
            assert subprocess.run(cmd + extra, capture_output=True).returncode == 2
    print("self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", nargs="?", type=Path, help="JSON from profile_slowest.py --json")
    parser.add_argument("--fast-ms", type=float, default=50, help="exclusive smoke ceiling (default: 50)")
    parser.add_argument("--slow-ms", type=float, default=500, help="inclusive heavy floor (default: 500)")
    parser.add_argument("--json", action="store_true", help="emit summaries and sorted path lists as JSON")
    parser.add_argument("--self-test", action="store_true", help="run built-in regression checks")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.profile is None:
        parser.error("provide a profile JSON file")
    try:
        with args.profile.open(encoding="utf-8-sig") as stream:
            result = build_manifest(json.load(stream), args.fast_ms, args.slow_ms)
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False) if args.json else markdown(result))


if __name__ == "__main__":
    main()
