#!/usr/bin/env python3
"""Drive `BIN --olean MOD --lean-path DIR --threads N --json` over several thread counts and aggregate the repeats.

Usage: python3 scripts/bench_multi_threads.py --bin BIN --module MOD --lean-path DIR [--threads 1,2,4,8]
       [--repeat K] [--timeout SEC] [--public-only] [--strict-arena] [-o OUT.json] [--strict] | --self-test
Thread counts run in ascending order, K rounds each (subprocess, shell=False). A round that times out, exits
non-zero, prints no valid JSON or has a malformed run record is recorded as a failed round, never raised.
Per thread count: ok = every round ok; wall_s / check_s / load_s = median of the valid rounds; peak_rss_mib =
max of the valid readings (0.0 without one); constants = first valid round (0 without one).
Exit status: 0 = done, 1 = --strict and some thread count is not ok, 2 = invalid arguments or paths.
"""
import argparse, contextlib, io, json, math, os, shutil, statistics, subprocess, sys, tempfile, time
from pathlib import Path

STUB_ENV = "BENCH_MULTI_THREADS_STUB"      # only used by --self-test to tell the mock checker what to do
STUB = '''import json, os, sys, time
cfg = json.loads(os.environ["BENCH_MULTI_THREADS_STUB"])
args = sys.argv[1:]
threads = args[args.index("--threads") + 1]
with open(cfg["log"], "a", encoding="utf-8") as fh:
    fh.write(" ".join(args) + "\\n")
with open(cfg["log"], encoding="utf-8") as fh:
    round_no = sum(1 for line in fh if f"--threads {threads} " in line) - 1
modes = cfg["modes"].get(threads, ["ok"])
mode = modes[round_no % len(modes)]
if mode == "timeout":
    time.sleep(cfg["sleep"])
elif mode == "crash":
    sys.exit(3)
elif mode == "badjson":
    print("not json")
    sys.exit(0)
wall = cfg["wall"][threads][round_no % len(cfg["wall"][threads])]
run = {"module": args[1], "constants": 1000 + int(threads), "wall_s": wall, "check_s": wall / 2, "load_s": 0.01,
       "peak_rss_mib": 100.0 + round_no, "ok": True}
if mode == "badfield":
    run["wall_s"] = "fast"
print(json.dumps({"kernel": "stub-kernel", "runs": [run, run] if mode == "two" else [run]}))
'''

def number(value, what, positive=False):
    """Finite non-negative number (positive when asked) or ValueError; booleans are not numbers."""
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{what} must be a finite {'positive' if positive else 'non-negative'} number")
    return float(value)

def parse_threads(text):
    """'1,2,4' -> [1, 2, 4]; ValueError unless the list is non-empty, positive, integer and free of duplicates."""
    try:
        counts = [int(part) for part in text.split(",")]
    except ValueError:
        raise ValueError("--threads must be a comma-separated list of positive integers") from None
    if not counts or min(counts) < 1 or len(set(counts)) != len(counts):
        raise ValueError("--threads must be non-empty, positive and free of duplicates")
    return counts

def run_once(cmd, timeout):
    """Run the checker once -> (validated run dict | None, elapsed seconds, error | None); a bad round never raises."""
    start = time.perf_counter()
    try:
        done = subprocess.run(cmd, shell=False, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, time.perf_counter() - start, f"timeout after {timeout}s"
    except (OSError, ValueError) as exc:
        return None, time.perf_counter() - start, f"cannot run the checker: {exc}"
    try:
        data = json.loads(done.stdout)
        if done.returncode != 0:
            raise ValueError(f"checker exited with {done.returncode}")
        run = data["runs"][0] if isinstance(data, dict) and isinstance(data.get("runs"), list) and len(data["runs"]) == 1 else None
        fields = {"constants": run["constants"], "wall_s": number(run["wall_s"], "wall_s", True),
                  "check_s": number(run["check_s"], "check_s"), "load_s": number(run["load_s"], "load_s"),
                  "peak_rss_mib": number(run["peak_rss_mib"], "peak_rss_mib")}
        if type(fields["constants"]) is not int or fields["constants"] < 0 or not isinstance(run["ok"], bool):
            raise ValueError("constants must be a non-negative integer and ok a boolean")
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        return None, time.perf_counter() - start, f"bad output: {exc}"
    kernel = data.get("kernel")
    return {**fields, "ok": run["ok"], "kernel": kernel if isinstance(kernel, str) else ""}, time.perf_counter() - start, None

def bench(bin_path, module, lean_path, threads, repeat, timeout, extra):
    """Run every thread count (ascending) `repeat` times and aggregate; returns the report dict."""
    runs, kernel = [], ""
    for count in sorted(threads):
        cmd = [bin_path, "--olean", module, "--lean-path", lean_path, "--threads", str(count), "--json", *extra]
        rounds = [run_once(cmd, timeout) for _ in range(repeat)]
        good = [payload for payload, _, _ in rounds if payload is not None]
        median = lambda key: statistics.median(payload[key] for payload in good) if good else None
        kernel = kernel or next((payload["kernel"] for payload in good if payload["kernel"]), "")
        runs.append({"module": module, "threads": count, "constants": good[0]["constants"] if good else 0,
                     "wall_s": median("wall_s"), "check_s": median("check_s"), "load_s": median("load_s"),
                     "peak_rss_mib": max([payload["peak_rss_mib"] for payload in good if payload["peak_rss_mib"] > 0], default=0.0),
                     "ok": len(good) == repeat and all(payload["ok"] for payload in good),
                     "samples_wall_s": [payload["wall_s"] if payload is not None else round(elapsed, 6) for payload, elapsed, _ in rounds],
                     "errors": [error for _, _, error in rounds if error]})
    return {"kernel": kernel or Path(bin_path).name, "module": module, "repeats": repeat, "runs": runs}

def self_test():
    """Mock checker (a Python stub run with sys.executable): median of 3 repeats, bad JSON / crash / timeout, bad args."""
    def run(*argv):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                return main(argv)
            except SystemExit as exc:
                return exc.code

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        stub = root / "stub.py"
        stub.write_text(STUB, encoding="utf-8")
        launcher = root / ("stub.cmd" if os.name == "nt" else "stub.sh")     # the --bin the driver runs
        if os.name == "nt":
            launcher.write_text(f'@"{sys.executable}" "{stub}" %*\n', encoding="utf-8")
        else:
            launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{stub}" "$@"\n', encoding="utf-8")
            launcher.chmod(0o755)
        (root / "lean").mkdir()
        log = root / "calls.log"
        counts = (1, 2, 4, 8, 16, 32)
        wall = {str(t): [0.3, 0.1, 0.2] if t == 1 else [0.2, 0.2, 0.3] for t in counts}
        modes = {"4": ["badjson"], "8": ["crash"], "16": ["two"], "32": ["badfield"]}
        os.environ[STUB_ENV] = json.dumps({"log": str(log), "sleep": 2, "modes": modes, "wall": wall})
        try:
            out, good = root / "report.json", ("--bin", str(launcher), "--module", "Init.Prelude", "--lean-path", str(root / "lean"))
            base = (*good, "--threads", "32,1,8,2,4,16", "--repeat", "3", "--timeout", "30", "--public-only", "--strict-arena")
            assert run(*base, "--strict", "-o", str(out)) == 1
            report = json.loads(out.read_text(encoding="utf-8"))
            one, two = report["runs"][0], report["runs"][1]
            assert [r["threads"] for r in report["runs"]] == list(counts) and (report["kernel"], report["module"], report["repeats"]) == ("stub-kernel", "Init.Prelude", 3)
            assert (one["wall_s"], one["check_s"], one["load_s"], one["peak_rss_mib"], one["constants"], one["ok"]) == (0.2, 0.1, 0.01, 102.0, 1001, True)
            assert one["samples_wall_s"] == [0.3, 0.1, 0.2] and one["errors"] == [] and (two["wall_s"], two["constants"], two["ok"]) == (0.2, 1002, True)
            assert all(not r["ok"] and r["wall_s"] is None and r["constants"] == 0 and r["peak_rss_mib"] == 0.0 and len(r["errors"]) == 3 for r in report["runs"][2:])
            calls = log.read_text(encoding="utf-8").splitlines()
            assert len(calls) == 18 and all(c.startswith("--olean Init.Prelude --lean-path ") and c.endswith("--json --public-only --strict-arena") for c in calls)
            assert [c.split("--threads ")[1].split()[0] for c in calls] == [str(t) for t in counts for _ in range(3)]
            slow = root / "timeout.json"                 # every round times out: captured, never raised
            os.environ[STUB_ENV] = json.dumps({"log": str(log), "sleep": 2, "modes": {"1": ["timeout"]}, "wall": {"1": [0.1]}})
            assert run(*good, "--threads", "1", "--repeat", "2", "--timeout", "0.5", "--strict", "-o", str(slow)) == 1
            timed = json.loads(slow.read_text(encoding="utf-8"))["runs"][0]
            assert not timed["ok"] and timed["wall_s"] is None and timed["constants"] == 0 and len(timed["errors"]) == 2
            assert all("timeout" in error for error in timed["errors"]) and timed["samples_wall_s"][0] > 0.4
            for argv in ((), good[:2], good[:4], (*good[:4], str(root / "absent")), (*good, "--threads", ""), (*good, "--threads", "1,1"),
                         (*good, "--threads", "1,0"), (*good, "--threads", "1,x"), (*good, "--repeat", "0"), (*good, "--repeat", "-2"),
                         (*good, "--timeout", "0"), (*good, "--timeout", "nan"), (*good, "--timeout", "inf"), (*good, "-o", str(root / ".." / "x.json")),
                         ("--bin", str(root / "absent"), *good[2:]), ("--bin", str(launcher), "--module", " ", "--lean-path", str(root / "lean"))):
                assert run(*argv) == 2, argv
            assert len(log.read_text(encoding="utf-8").splitlines()) == 20          # rejected arguments run nothing
            os.environ[STUB_ENV] = json.dumps({"log": str(log), "sleep": 2, "modes": {}, "wall": {"1": [0.1], "2": [0.1]}})
            assert run(*good, "--threads", "1,2") == 0 and run(*good, "--threads", "1,2", "--strict") == 0
        finally:
            os.environ.pop(STUB_ENV, None)
    print("self-test passed")

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bin", help="checker executable, e.g. target/release/fast-lean-kernel")
    parser.add_argument("--module", help="module to verify, e.g. Init.Prelude")
    parser.add_argument("--lean-path", help="directory holding the .olean files")
    parser.add_argument("--threads", default="1,2,4,8", help="comma-separated thread counts (default 1,2,4,8)")
    parser.add_argument("--repeat", type=int, default=1, help="rounds per thread count (default 1)")
    parser.add_argument("--timeout", type=float, default=300.0, help="seconds allowed per round (default 300)")
    parser.add_argument("--public-only", action="store_true", help="forward --public-only to the checker")
    parser.add_argument("--strict-arena", action="store_true", help="forward --strict-arena to the checker")
    parser.add_argument("-o", "--out", type=Path, help="write the JSON report here instead of stdout")
    parser.add_argument("--strict", action="store_true", help="exit 1 unless every thread count is ok")
    parser.add_argument("--self-test", action="store_true", help="run built-in regression checks")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    try:
        threads = parse_threads(args.threads)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.bin or not args.module or not args.module.strip() or args.lean_path is None:
        parser.error("--bin, --module and --lean-path are required")
    if not Path(args.lean_path).is_dir() or shutil.which(args.bin) is None:      # which() also checks the exec bit on POSIX
        parser.error("--lean-path must be an existing directory and --bin an executable")
    if args.repeat < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--repeat must be >= 1 and --timeout a finite positive number")
    if args.out is not None and (".." in args.out.parts or args.out.is_dir() or not args.out.parent.is_dir()):
        parser.error("-o must be a file path without '..' whose parent directory exists")
    extra = [flag for flag in ("--public-only", "--strict-arena") if getattr(args, flag[2:].replace("-", "_"))]
    report = bench(args.bin, args.module.strip(), args.lean_path, threads, args.repeat, args.timeout, extra)
    text = json.dumps(report, indent=2)
    if args.out is not None:
        try:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
        except OSError as exc:
            parser.error(str(exc))
        print(f"bench_multi_threads: {len(report['runs'])} thread count(s), {sum(run['ok'] for run in report['runs'])} ok -> {args.out}", file=sys.stderr)
    else:
        print(text)
    return 1 if args.strict and not all(run["ok"] for run in report["runs"]) else 0

if __name__ == "__main__":
    sys.exit(main())
