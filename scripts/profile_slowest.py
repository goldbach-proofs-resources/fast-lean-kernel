#!/usr/bin/env python3
"""Profile Arena checker wall-clock latency and rank the slowest cases."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import math
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time

from run_arena_bench import run_one


def measure(path, *, root, checker, timeout):
    relative = path.relative_to(root)
    size = path.stat().st_size
    started = time.perf_counter()
    _, _, status, rc, seconds, _ = run_one(checker, path, relative.parts[0], timeout)
    if status == "TIMEOUT":
        # The runner reports the configured deadline. Include actual termination time.
        seconds = time.perf_counter() - started
        rc = None
    return {
        "path": relative.as_posix(), "bytes": size, "status": status, "exit_code": rc,
        "seconds": seconds, "mib_per_s": size / (1024 ** 2 * seconds) if seconds else None,
    }


def latency_summary(seconds):
    ordered = sorted(seconds)
    # Nearest rank selects an observed latency even in very small suites.
    return {name: ordered[math.ceil(p * len(ordered) / 100) - 1]
            for name, p in (("p50", 50), ("p90", 90), ("p99", 99), ("max", 100))}


def profile(checker, root, jobs, timeout, top):
    paths = [path for group in ("bad", "good")
             for path in sorted((root / group).rglob("*.ndjson")) if path.is_file()]
    if not paths:
        raise ValueError(f"no cases found under {root}/bad or {root}/good")
    run_case = partial(measure, root=root, checker=checker, timeout=timeout)
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        cases = list(pool.map(run_case, paths))
    wall = time.perf_counter() - started
    cases.sort(key=lambda row: (-row["seconds"], row["path"]))
    counts = Counter(row["status"] for row in cases)
    failed = any(s in ("UNSOUND_FALSE_ACCEPT", "TIMEOUT") or s.startswith("CRASH(")
                 for s in counts)
    return {
        "total_tests": len(cases), "total_wall_s": wall, "status_counts": dict(counts),
        "latency_s": latency_summary([row["seconds"] for row in cases]),
        "top": cases[:top], "cases": cases,
    }, int(failed)


def markdown(report):
    latency = report["latency_s"]
    counts = ", ".join(f"{key}={val}" for key, val in sorted(report["status_counts"].items()))
    lines = [
        f"## Arena latency ({report['total_tests']} cases)",
        f"\nWall time: {report['total_wall_s']:.3f} s. Outcomes: {counts}.",
        "\nNearest-rank latency (ms): " +
        ", ".join(f"{key.upper()} {value * 1000:.3f}" for key, value in latency.items()),
        f"\n### Slowest {len(report['top'])} cases\n",
        "| Rank | Case | Result | Bytes | Time (ms) | MiB/s |",
        "| ---: | --- | --- | ---: | ---: | ---: |",
    ]
    for rank, row in enumerate(report["top"], 1):
        name = row["path"].replace("|", "\\|").replace("\n", " ").replace("\r", " ")
        rate = row["mib_per_s"]
        speed = f"{rate:.3f}" if rate is not None else "n/a"
        lines.append(f"| {rank} | {name} | {row['status']} | {row['bytes']} | "
                     f"{row['seconds'] * 1000:.3f} | {speed} |")
    return "\n".join(lines)


def self_test():
    assert latency_summary(range(1, 101)) == {"p50": 50, "p90": 90, "p99": 99, "max": 100}
    # Python acts as the checker, executing each synthetic case as a tiny program.
    with TemporaryDirectory() as temp:
        root = Path(temp)
        for name, code in (("bad/nested/reject", 1), ("good/accept", 0),
                           ("good/decline", 2), ("good/reject", 1)):
            path = root / (name + ".ndjson")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"raise SystemExit({code})", encoding="utf-8")
        report, rc = profile(sys.executable, root, 2, 10, 2)
        assert rc == 0 and report["total_tests"] == 4 and len(report["top"]) == 2
        assert report["status_counts"] == {"PASS": 2, "DECLINED": 1, "FALSE_REJECT": 1}
        assert report["latency_s"]["max"] == report["top"][0]["seconds"]
        assert all(row["bytes"] and row["mib_per_s"] > 0 for row in report["cases"])
        assert "Slowest 2 cases" in markdown(report)
        target = root / "bad/error.ndjson"
        for code, expected in ((0, "UNSOUND_FALSE_ACCEPT"), (7, "CRASH(7)")):
            target.write_text(f"raise SystemExit({code})", encoding="utf-8")
            report, rc = profile(sys.executable, root, 2, 10, 1)
            assert rc == 1 and report["status_counts"][expected] == 1
        target.write_text("import time; time.sleep(10)", encoding="utf-8")
        report, rc = profile(sys.executable, root, 2, 0.1, 1)
        assert rc == 1 and report["status_counts"]["TIMEOUT"] >= 1
    print("self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", default="./target/release/fast-lean-kernel", help="checker executable")
    parser.add_argument("--tests", type=Path, default=Path.home() / "arena-assets",
                        help="directory containing bad/ and good/")
    parser.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--timeout", type=float, default=30, help="seconds per case")
    parser.add_argument("--top", type=int, default=20, help="maximum rows in the ranking")
    parser.add_argument("--json", nargs="?", const="-", metavar="FILE",
                        help="write JSON to stdout, or to FILE alongside the Markdown report")
    parser.add_argument("--self-test", action="store_true", help="run synthetic checker tests")
    args = parser.parse_args()
    if args.jobs < 1 or args.top < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--jobs, --top and --timeout must be positive finite values")
    if args.self_test:
        self_test()
        return 0
    checker = shutil.which(os.path.expanduser(args.bin))
    if checker is None:
        parser.error(f"checker executable not found: {args.bin}")
    try:
        report, rc = profile(checker, args.tests.expanduser(), args.jobs, args.timeout, args.top)
        if args.json == "-":
            print(json.dumps(report, indent=2))
        else:
            if args.json is not None:
                Path(args.json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(markdown(report))
        return rc
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
