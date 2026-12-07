#!/usr/bin/env python3
"""Benchmark checker wall time, throughput and peak RSS on NDJSON files."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns


def input_files(targets):
    files = {}
    for target in targets:
        target = target.expanduser()
        if target.is_dir():
            matches = sorted(p for p in target.rglob("*.ndjson") if p.is_file())
        elif target.is_file() and target.suffix == ".ndjson":
            matches = [target]
        else:
            raise ValueError(f"expected an NDJSON file or a directory: {target}")
        if not matches:
            raise ValueError(f"no .ndjson files in {target}")
        for path in matches:
            files.setdefault(path.resolve(), path)
    return list(files.values())


def measure(checker, path):
    command = [checker, str(path.absolute())]
    rss = None
    start = perf_counter_ns()
    with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as child:
        if sys.platform.startswith("linux") or sys.platform == "darwin":
            # wait4 returns this PID's rusage, independent of earlier checker runs.
            _, status, usage = os.wait4(child.pid, 0)
            child.returncode = os.waitstatus_to_exitcode(status)
            rss = usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
        else:
            child.wait()
        elapsed = (perf_counter_ns() - start) / 1e6
    if child.returncode not in (0, 1, 2):
        raise RuntimeError(f"{path}: checker exited with {child.returncode}")
    return elapsed, rss, child.returncode


def benchmark(checker, path, runs, warmup):
    size = path.stat().st_size
    for _ in range(warmup):
        measure(checker, path)
    samples = [measure(checker, path) for _ in range(runs)]
    times = [elapsed for elapsed, _, _ in samples]
    midpoint = median(times)
    return {
        "path": str(path), "bytes": size, "min_ms": min(times),
        "median_ms": midpoint, "max_ms": max(times),
        "mib_per_s": size * 1000 / (1024 ** 2 * midpoint) if midpoint else None,
        "peak_rss_bytes": max((rss for _, rss, _ in samples if rss is not None), default=None),
        "exit_counts": dict(Counter(code for _, _, code in samples)),
    }


def markdown(rows, runs, warmup):
    lines = [
        f"{runs} measured run(s) per file after {warmup} warm-up run(s). "
        "Throughput uses median wall time. Peak RSS is the largest measured child RSS.",
        "",
        "| File | Bytes | Min ms | Median ms | Max ms | MiB/s | Peak RSS MiB | Exit code (count) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        name = row["path"].replace("|", "\\|").replace("\r", " ").replace("\n", " ")
        rss = row["peak_rss_bytes"]
        peak = "-" if rss is None else f"{rss / 1024 ** 2:.2f}"
        rate = row["mib_per_s"]
        speed = "-" if rate is None else f"{rate:.3f}"
        codes = ", ".join(f"{k} ({v})" for k, v in sorted(row["exit_counts"].items()))
        lines.append(f"| {name} | {row['bytes']} | {row['min_ms']:.3f} | "
                     f"{row['median_ms']:.3f} | {row['max_ms']:.3f} | {speed} | {peak} | {codes} |")
    return "\n".join(lines)


def self_test():
    from unittest.mock import patch

    with TemporaryDirectory() as directory:
        root = Path(directory)
        case = root / "nested" / "sample.ndjson"
        case.parent.mkdir()
        # Python acts as a checker with a known verdict for the subprocess smoke test.
        case.write_text("raise SystemExit(2)\n", encoding="utf-8")
        assert input_files([root, case]) == [case]
        elapsed, rss, code = measure(sys.executable, case)
        assert elapsed > 0 and code == 2
        if sys.platform.startswith("linux") or sys.platform == "darwin":
            assert rss > 0
        else:
            assert rss is None
        # An expensive warm-up must affect neither the median nor the peak RSS.
        samples = [(1000, 9999, 2), (8, 50, 0), (2, 100, 1), (4, 75, 0)]
        with patch.object(sys.modules[__name__], "measure", side_effect=samples):
            row = benchmark(sys.executable, case, 3, 1)
        assert (row["min_ms"], row["median_ms"], row["max_ms"]) == (2, 4, 8)
        assert row["peak_rss_bytes"] == 100 and row["exit_counts"] == {0: 2, 1: 1}
        assert row["mib_per_s"] == case.stat().st_size * 250 / 1024 ** 2
        row["peak_rss_bytes"] = None
        assert "| - |" in markdown([row], 3, 1)
    print("self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", metavar="CHECKER", help="checker executable")
    parser.add_argument("targets", nargs="*", type=Path, help="NDJSON files or directories (recursive)")
    parser.add_argument("--runs", type=int, default=5, help="measured runs per file (default: 5)")
    parser.add_argument("--warmup", type=int, default=1, help="unmeasured runs per file (default: 1)")
    parser.add_argument("--json", action="store_true", help="print machine-readable JSON")
    parser.add_argument("--self-test", action="store_true", help="run built-in regression checks")
    args = parser.parse_args()
    if args.runs < 1 or args.warmup < 0:
        parser.error("--runs must be positive and --warmup must be nonnegative")
    if args.self_test:
        self_test()
        return 0
    if not args.bin or not args.targets:
        parser.error("provide --bin CHECKER and at least one target")
    try:
        rows = [benchmark(os.path.expanduser(args.bin), path, args.runs, args.warmup)
                for path in input_files(args.targets)]
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps({"runs": args.runs, "warmup": args.warmup, "results": rows}, indent=2))
    else:
        print(markdown(rows, args.runs, args.warmup))
    return 0


if __name__ == "__main__":
    sys.exit(main())
