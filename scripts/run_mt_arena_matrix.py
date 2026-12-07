#!/usr/bin/env python3
"""Run the Arena cases under several thread counts; every verdict must match and no bad case may be accepted.

Usage: python3 scripts/run_mt_arena_matrix.py --bin BIN --assets DIR [--threads 1,4,8] [--timeout SEC] [--limit N]
       [--json] [-o OUT.json] [--strict] | --self-test
bad/ cases: exit 1 = PASS, 0 = UNSOUND_FALSE_ACCEPT, 2 = DECLINED, anything else CRASH(rc), a timeout TIMEOUT.
good/ cases: exit 0 = PASS, 1 = FALSE_REJECT, 2 = DECLINED, anything else CRASH(rc), a timeout TIMEOUT.
The smallest thread count is the reference; a case whose status differs under another count is a divergence.
Exit: 0 = done, 1 = a false accept or a divergence (or --strict and not ok), 2 = invalid arguments or paths.
"""
import argparse, collections, contextlib, io, json, math, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path

STUB_ENV = "RUN_MT_ARENA_STUB"      # only used by --self-test to tell the mock checker what to do
STUB = '''import json, os, sys, time
cfg = json.loads(os.environ["RUN_MT_ARENA_STUB"])
args = sys.argv[1:]
threads, path = args[args.index("--threads") + 1], args[-1].replace("\\\\", "/")
with open(cfg["log"], "a", encoding="utf-8") as fh:
    fh.write(" ".join(args) + "\\n")
for suffix, seconds in cfg["sleep"].items():
    if path.endswith(suffix):
        time.sleep(seconds)
code = 1 if "/bad/" in path else 0
for key, exit_code in cfg["exit"].items():
    if key.split(" ", 1)[0] == threads and path.endswith(key.split(" ", 1)[1]):
        code = exit_code
sys.exit(code)
'''

def parse_threads(text):
    """'1,4,8' -> [1, 4, 8]; ValueError unless the list is non-empty, positive, integer and free of duplicates."""
    try:
        counts = [int(part) for part in text.split(",")]
    except ValueError:
        raise ValueError("--threads must be a comma-separated list of positive integers") from None
    if not counts or min(counts) < 1 or len(set(counts)) != len(counts):
        raise ValueError("--threads must be non-empty, positive and free of duplicates")
    return counts

def discover(assets, limit):
    """[(suite, path, relative POSIX path)] for bad/ then good/, ascending, each suite capped at `limit` cases."""
    cases = []
    for suite in ("bad", "good"):
        found = sorted((p for p in (assets / suite).rglob("*.ndjson") if p.is_file()), key=lambda p: p.relative_to(assets).as_posix())
        cases += [(suite, p, p.relative_to(assets).as_posix()) for p in found[:limit or None]]
    return cases

def run_case(bin_path, threads, suite, path, timeout):
    """(status, seconds) for one case; a timeout or a spawn failure becomes a status instead of an exception."""
    start = time.perf_counter()
    try:
        code = subprocess.run([bin_path, "--threads", str(threads), str(path)], shell=False, capture_output=True, timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        code = None
    except OSError:
        code = "spawn"
    passed = {1: "PASS", 0: "UNSOUND_FALSE_ACCEPT", 2: "DECLINED"} if suite == "bad" else {0: "PASS", 1: "FALSE_REJECT", 2: "DECLINED"}
    return passed.get(code, "TIMEOUT" if code is None else f"CRASH({code})"), time.perf_counter() - start

def matrix(bin_path, assets, cases, threads, timeout):
    """Run every case under every thread count; returns the report dict."""
    results, tiers = {}, []
    for count in sorted(threads):
        start = time.perf_counter()
        rows = [{"path": rel, "suite": suite, "status": status, "seconds": seconds}
                for suite, path, rel in cases for status, seconds in [run_case(bin_path, count, suite, path, timeout)]]
        results[count] = rows
        counts = collections.Counter(row["status"] for row in rows)
        bad = [row for row in rows if row["suite"] == "bad"]
        good = [row for row in rows if row["suite"] == "good"]
        tiers.append({"threads": count, "wall_s": round(time.perf_counter() - start, 6), "bad": len(bad), "good": len(good),
                      "bad_pass": sum(row["status"] == "PASS" for row in bad), "good_pass": sum(row["status"] == "PASS" for row in good),
                      "false_accepts": counts["UNSOUND_FALSE_ACCEPT"], "all_pass": counts == {"PASS": len(rows)},
                      "counts": dict(sorted(counts.items()))})
    order = sorted(results)
    divergences = [{"path": cases[i][2], "statuses": {str(t): results[t][i]["status"] for t in order}}
                   for i in range(len(cases)) if len({results[t][i]["status"] for t in order}) > 1]
    unsound = [{"path": row["path"], "threads": t} for t in order for row in results[t] if row["status"] == "UNSOUND_FALSE_ACCEPT"]
    return {"bin": str(bin_path), "assets": str(assets), "threads": order, "cases": len(cases), "timeout": timeout,
            "ok": not divergences and not unsound and all(tier["all_pass"] for tier in tiers),
            "tiers": tiers, "divergences": divergences, "unsound": unsound, "results": {str(t): results[t] for t in order}}

def markdown(report):
    """GitHub Markdown: headline, one row per thread count, then red sections for divergences and false accepts."""
    md = lambda text: str(text).replace("|", "\\|")
    verdict = "✅ consistent and green" if report["ok"] else "🔴 NOT OK"
    lines = ["## 🏆 Arena Multi-Thread Consistency Matrix\n",
             f"`{md(report['bin'])}` on `{md(report['assets'])}` · {report['cases']} cases · threads {', '.join(map(str, report['threads']))} · {verdict}",
             "", "| Threads | Bad PASS | Good PASS | False Accepts | Wall s | Status |", "| ---: | ---: | ---: | ---: | ---: | --- |"]
    lines += [f"| {t['threads']} | {t['bad_pass']}/{t['bad']} | {t['good_pass']}/{t['good']} | {'0' if not t['false_accepts'] else '🔴 ' + str(t['false_accepts'])} "
              f"| {t['wall_s']:.3f} | {'✅' if t['all_pass'] and not t['false_accepts'] else '🔴'} |" for t in report["tiers"]]
    if report["divergences"]:
        lines += ["", f"### 🔴 Divergences ({len(report['divergences'])})", "",
                  "| Case | " + " | ".join(map(str, report["threads"])) + " |", "| --- | " + " | ".join("---" for _ in report["threads"]) + " |"]
        lines += [f"| `{md(d['path'])}` | " + " | ".join(md(d["statuses"][str(t)]) for t in report["threads"]) + " |" for d in report["divergences"]]
    if report["unsound"]:
        lines += ["", f"### 🔴 Unsound false accepts ({len(report['unsound'])})", ""] + [f"- `{md(u['path'])}` @ {u['threads']} threads" for u in report["unsound"]]
    return "\n".join(lines)

def self_test():
    """Mock checker (a Python stub run with sys.executable): green matrix, a race divergence, a false accept, timeouts, bad args."""
    def run(*argv):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                return main(argv)
            except SystemExit as exc:
                return exc.code

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        (root / "stub.py").write_text(STUB, encoding="utf-8")
        launcher = root / ("stub.cmd" if os.name == "nt" else "stub.sh")     # the --bin the driver runs
        if os.name == "nt":
            launcher.write_text(f'@"{sys.executable}" "{root / "stub.py"}" %*\n', encoding="utf-8")
        else:
            launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{root / "stub.py"}" "$@"\n', encoding="utf-8")
            launcher.chmod(0o755)
        for rel in ("bad/b1.ndjson", "bad/unsound.ndjson", "good/g1.ndjson", "good/race.ndjson", "good/sub/g2.ndjson", "slow/good/slow.ndjson"):
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text("{}\n", encoding="utf-8")
        (root / "empty" / "bad").mkdir(parents=True)
        log, out, good, base = root / "calls.log", root / "report.json", ("--bin", str(launcher), "--assets", str(root)), ("--threads", "8,1,4")
        os.environ[STUB_ENV] = json.dumps({"log": str(log), "sleep": {}, "exit": {}})
        try:
            assert run(*good, *base, "-o", str(out)) == 0 and run(*good, "--threads", "1", "--limit", "1", "--strict", "--json") == 0
            report = json.loads(out.read_text(encoding="utf-8"))
            assert report["ok"] and report["threads"] == [1, 4, 8] and report["cases"] == 5 and not report["divergences"] and not report["unsound"]
            assert [(t["bad_pass"], t["bad"], t["good_pass"], t["good"], t["false_accepts"], t["all_pass"]) for t in report["tiers"]] == [(2, 2, 3, 3, 0, True)] * 3
            assert all(t["wall_s"] > 0 for t in report["tiers"]) and "🔴" not in markdown(report) and "✅ consistent and green" in markdown(report)
            calls = log.read_text(encoding="utf-8").splitlines()
            assert len(calls) == 17 and [c.split(" ", 2)[1] for c in calls] == ["1"] * 5 + ["4"] * 5 + ["8"] * 5 + ["1"] * 2
            assert [Path(c.split(" ", 2)[2]).relative_to(root).as_posix() for c in calls[:5]] == ["bad/b1.ndjson", "bad/unsound.ndjson", "good/g1.ndjson", "good/race.ndjson", "good/sub/g2.ndjson"]
            assert run(*good, "--threads", "1,4", "--limit", "1") == 0 and len(log.read_text(encoding="utf-8").splitlines()) == 21
            os.environ[STUB_ENV] = json.dumps({"log": str(log), "sleep": {}, "exit": {"8 good/race.ndjson": 1}})
            assert run(*good, *base, "-o", str(out)) == 1
            report = json.loads(out.read_text(encoding="utf-8"))
            assert report["divergences"] == [{"path": "good/race.ndjson", "statuses": {"1": "PASS", "4": "PASS", "8": "FALSE_REJECT"}}] and not report["ok"]
            assert "### 🔴 Divergences (1)" in markdown(report)
            os.environ[STUB_ENV] = json.dumps({"log": str(log), "sleep": {}, "exit": {"4 bad/unsound.ndjson": 0, "8 good/g1.ndjson": 3, "1 bad/b1.ndjson": 2}})
            assert run(*good, *base, "-o", str(out)) == 1
            report = json.loads(out.read_text(encoding="utf-8"))
            assert report["unsound"] == [{"path": "bad/unsound.ndjson", "threads": 4}] and report["tiers"][1]["false_accepts"] == 1 and not report["ok"]
            assert report["tiers"][2]["counts"] == {"CRASH(3)": 1, "PASS": 4} and report["tiers"][0]["counts"] == {"DECLINED": 1, "PASS": 4}
            assert len(report["divergences"]) == 3 and "### 🔴 Unsound false accepts (1)" in markdown(report)
            os.environ[STUB_ENV] = json.dumps({"log": str(log), "sleep": {"good/slow.ndjson": 0.6}, "exit": {}})
            slow_run = (*good[:2], "--assets", str(root / "slow"), "--threads", "1,4", "--timeout", "0.3", "-o", str(out))
            assert run(*slow_run) == 0 and run(*slow_run, "--strict") == 1
            report = json.loads(out.read_text(encoding="utf-8"))
            assert [r["status"] for r in report["results"]["1"]] == ["TIMEOUT"] and not report["ok"] and not report["divergences"]
            before = len(log.read_text(encoding="utf-8").splitlines())
            for argv in ((), good[:2], good[2:], (*good[2:], str(root / "absent")), (*good[:2], "--assets", str(root / "stub.py")),
                         (*good[:2], "--assets", str(root / "empty")), ("--bin", str(root), *good[2:]), ("--bin", str(root / "absent"), *good[2:]),
                         (*good, "--threads", ""), (*good, "--threads", "1,1"), (*good, "--threads", "1,0"), (*good, "--threads", "1,x"), (*good, "--timeout", "0"),
                         (*good, "--timeout", "nan"), (*good, "--timeout", "inf"), (*good, "--limit", "0"), (*good, "--limit", "-1"), (*good, "-o", str(root / ".." / "x.json")),
                         (*good, "-o", str(root / "absent" / "x.json"))):
                assert run(*argv) == 2, argv
            assert len(log.read_text(encoding="utf-8").splitlines()) == before          # rejected arguments run nothing
        finally:
            os.environ.pop(STUB_ENV, None)
    print("self-test passed")

def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # Markdown is UTF-8 whatever the console code page is
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bin", help="checker executable")
    parser.add_argument("--assets", type=Path, help="directory holding the bad/ and good/ .ndjson cases")
    parser.add_argument("--threads", default="1,4,8", help="comma-separated thread counts (default 1,4,8)")
    parser.add_argument("--timeout", type=float, default=60.0, help="seconds per case (default 60)")
    parser.add_argument("--limit", type=int, help="only the first N cases of each suite")
    parser.add_argument("--json", action="store_true", help="print JSON instead of the Markdown matrix")
    parser.add_argument("-o", "--out", type=Path, help="also write the JSON report to this file")
    parser.add_argument("--strict", action="store_true", help="exit 1 unless the matrix is ok")
    parser.add_argument("--self-test", action="store_true", help="run built-in regression checks")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    try:
        threads, cases = parse_threads(args.threads), discover(args.assets, args.limit) if args.assets is not None else []
    except ValueError as exc:
        parser.error(str(exc))
    if not args.bin or args.assets is None or shutil.which(args.bin) is None or not args.assets.is_dir() or not cases:
        parser.error("--bin must be an executable; --assets a directory with bad/ or good/ .ndjson cases")
    if (args.limit is not None and args.limit < 1) or args.timeout <= 0 or not math.isfinite(args.timeout):
        parser.error("--limit must be a positive integer and --timeout a finite positive number")
    if args.out is not None and (".." in args.out.parts or args.out.is_dir() or not args.out.parent.is_dir()):
        parser.error("-o must be a file path without '..' whose parent directory exists")
    report = matrix(args.bin, args.assets, cases, threads, args.timeout)
    if args.out is not None:
        try:
            args.out.resolve().write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            parser.error(str(exc))
    print(json.dumps(report, indent=2) if args.json else markdown(report))
    return 1 if report["divergences"] or report["unsound"] or (args.strict and not report["ok"]) else 0

if __name__ == "__main__":
    sys.exit(main())
