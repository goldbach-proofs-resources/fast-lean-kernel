#!/usr/bin/env python3
"""Run the cases of selected regression tiers (gen_case_tiers.py --json manifest) against a checker."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
import os
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time

from run_arena_bench import run_one

TIERS = ("smoke", "standard", "heavy")


def load_cases(manifest, tiers, root):
    """Return [(expected, case path)] for the selected tiers; raise ValueError on a bad manifest, tier or case."""
    data = json.loads(Path(manifest).read_text(encoding="utf-8-sig"))
    table = data.get("tiers") if isinstance(data, dict) else None
    if not isinstance(table, dict) or set(table) != set(TIERS):
        raise ValueError("manifest must be a gen_case_tiers.py --json report with tiers smoke, standard and heavy")
    if not root.is_dir():
        raise ValueError(f"tests root is not a directory: {root}")
    cases = []
    for tier in tiers:
        paths = table[tier].get("paths") if isinstance(table[tier], dict) else None
        if not isinstance(paths, list) or not all(isinstance(p, str) and p.strip() for p in paths):
            raise ValueError(f"tier {tier} has no list of case paths")
        for rel in paths:
            path, parts = root / rel, Path(rel).parts
            if not parts or parts[0] not in ("bad", "good") or not path.is_file():
                raise ValueError(f"{rel}: case must be an existing file under bad/ or good/ of the tests root")
            cases.append((parts[0], path))
    return cases


def run_tiers(checker, cases, jobs, timeout):
    """Run cases concurrently with run_arena_bench.run_one; return (summary, unsound, rejected, broken)."""
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(lambda case: run_one(checker, case[1], case[0], timeout), cases))
    summary = {"bad": {}, "good": {}, "total_wall_s": round(time.perf_counter() - started, 3), "total_tests": len(cases)}
    unsound, rejected, broken = [], [], []
    for expected, path, status, rc, seconds, err in results:
        summary[expected][status] = summary[expected].get(status, 0) + 1
        if status == "UNSOUND_FALSE_ACCEPT":
            unsound.append(path)
        elif status == "FALSE_REJECT":
            rejected.append((path, err))
        elif status == "TIMEOUT" or status.startswith("CRASH"):
            broken.append((path, status, err))
    return summary, unsound, rejected, broken


def report(summary, unsound, rejected, broken, tiers, jobs):
    """Print the terminal summary in the run_arena_bench.py layout."""
    print(f"=== Tier Bench (tiers={','.join(tiers)}; {summary['total_tests']} tests in {summary['total_wall_s']:.2f}s, jobs={jobs}) ===")
    print(f"  BAD  ({sum(summary['bad'].values()):3d}): {summary['bad']}")
    print(f"  GOOD ({sum(summary['good'].values()):3d}): {summary['good']}")
    for title, rows in (("[!!! P0 SOUNDNESS ALERT !!!] false accepts", unsound), ("[FALSE REJECTS]", rejected), ("[CRASHES/TIMEOUTS]", broken)):
        if rows:
            print(f"  {title} {len(rows)} (first 5):")
            for row in rows[:5]:
                print(f"    - {row}")


def self_test():
    """Synthetic cases executed by Python as the checker; checks tier selection, the JSON and the exit codes."""
    with TemporaryDirectory() as temp:
        root = Path(temp)
        for name, code in (("bad/nested/reject", 1), ("good/accept", 0), ("good/heavy", 2)):
            path = root / (name + ".ndjson")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"raise SystemExit({code})", encoding="utf-8")
        manifest, missing = root / "tiers.json", root / "missing.json"
        manifest.write_text(json.dumps({"tiers": {t: {"paths": [p]} for t, p in zip(TIERS, ("bad/nested/reject.ndjson", "good/accept.ndjson", "good/heavy.ndjson"))}}), encoding="utf-8")
        missing.write_text(json.dumps({"tiers": {t: {"paths": ["good/absent.ndjson"]} for t in TIERS}}), encoding="utf-8")
        base = [str(manifest), "--bin", sys.executable, "--tests", str(root)]

        def quiet(argv):
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                return main(argv)

        assert load_cases(manifest, ["heavy", "smoke"], root) == [("good", root / "good/heavy.ndjson"), ("bad", root / "bad/nested/reject.ndjson")]
        assert quiet(base + ["--tier", "smoke,standard", "--out-json", str(root / "out.json")]) == 0
        saved = json.loads((root / "out.json").read_text(encoding="utf-8"))
        assert saved["summary"]["bad"] == {"PASS": 1} and saved["summary"]["good"] == {"PASS": 1} and saved["unsound"] == []
        (root / "bad/nested/reject.ndjson").write_text("raise SystemExit(0)", encoding="utf-8")
        assert quiet(base + ["--tier", "smoke"]) == 1
        (root / "bad/nested/reject.ndjson").write_text("raise SystemExit(1)", encoding="utf-8")
        (root / "good/accept.ndjson").write_text("raise SystemExit(7)", encoding="utf-8")
        assert quiet(base + ["--tier", "standard"]) == 1
        for argv in (base + ["--tier", "turbo"], base + ["--jobs", "0"], [str(root / "absent.json"), "--bin", sys.executable, "--tests", str(root)],
                     [str(manifest), "--bin", str(root / "no-checker"), "--tests", str(root)],
                     [str(missing), "--bin", sys.executable, "--tests", str(root)], [str(manifest), "--bin", sys.executable, "--tests", str(root / "absent")]):
            try:
                quiet(argv)
            except SystemExit as exc:
                assert exc.code == 2, argv
            else:
                raise AssertionError(f"expected exit 2: {argv}")
    print("self-test passed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", type=Path, help="JSON from gen_case_tiers.py --json")
    parser.add_argument("--tier", action="append", help="smoke, standard or heavy; repeatable or comma separated (default: all)")
    parser.add_argument("--bin", default="./target/release/fast-lean-kernel", help="checker executable")
    parser.add_argument("--tests", type=Path, default=Path.home() / "arena-assets", help="directory containing bad/ and good/")
    parser.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 1))
    parser.add_argument("--timeout", type=float, default=30, help="seconds per case")
    parser.add_argument("--out-json", type=Path, help="write the summary + unsound JSON here")
    parser.add_argument("--self-test", action="store_true", help="run synthetic checker tests")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if args.manifest is None:
        parser.error("provide a tier manifest JSON file")
    tiers = list(dict.fromkeys(t for item in args.tier or TIERS for t in item.split(",")))
    if not set(tiers) <= set(TIERS) or args.jobs < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--tier must be smoke, standard or heavy; --jobs and --timeout must be positive finite values")
    checker = shutil.which(os.path.expanduser(args.bin))
    if checker is None:
        parser.error(f"checker executable not found: {args.bin}")
    try:
        cases = load_cases(args.manifest, tiers, args.tests.expanduser())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    summary, unsound, rejected, broken = run_tiers(checker, cases, args.jobs, args.timeout)
    report(summary, unsound, rejected, broken, tiers, args.jobs)
    if args.out_json:
        args.out_json.write_text(json.dumps({"summary": summary, "unsound": unsound}, indent=2) + "\n", encoding="utf-8")
    return 1 if unsound or broken else 0


if __name__ == "__main__":
    sys.exit(main())
