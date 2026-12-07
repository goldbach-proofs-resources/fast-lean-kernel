#!/usr/bin/env python3
"""Collect a baseline for render_olean_vs_leck.py: run a checker (official leck / lean4checker) on each module.

Usage: python3 scripts/bench_leck_baseline.py --cmd CMD [--kernel-name NAME] --modules M1,M2 [--lean-path DIR]
       [--constants-map JSON] [--repeat K] [--timeout SEC] [-o OUT.json] [--strict] | --self-test
Per module and round: `CMD MODULE` (subprocess, shell=False); wall_s is measured with time.perf_counter(); the peak
RSS comes from `/usr/bin/time -f RSS_KIB=%M` when GNU time is available (POSIX), otherwise the safe fallback 0.001;
ok is the exit status (a timeout or a spawn failure counts as failed); constants come from --constants-map, else
from the first `constants=N` in the rounds' output, else 0. Per module: wall_s = median, peak_rss_mib = max, ok = all ok.
Exit status: 0 = done, 1 = --strict and some module failed, 2 = invalid arguments or files.
"""
import argparse, contextlib, io, json, math, os, re, shutil, statistics, subprocess, sys, tempfile, time
from pathlib import Path

STUB_ENV = "BENCH_LECK_STUB"      # only used by --self-test to tell the mock checker what to do
STUB = '''import json, os, sys, time
cfg = json.loads(os.environ["BENCH_LECK_STUB"])
mod = sys.argv[-1]
with open(cfg["log"], "a", encoding="utf-8") as fh:
    fh.write(mod + " " + os.environ.get("LEAN_PATH", "-") + "\\n")
with open(cfg["log"], encoding="utf-8") as fh:
    round_no = sum(1 for line in fh if line.split()[0] == mod) - 1
waits = cfg["sleep"].get(mod, [0])
time.sleep(waits[round_no % len(waits)])
sys.stdout.write(cfg["print"].get(mod, ""))
sys.stderr.write("RSS_KIB=2048\\n")
sys.exit(cfg["exit"].get(mod, 0))
'''

def rss_wrapper():
    """['/usr/bin/time', '-f', 'RSS_KIB=%M'] when GNU time can measure a child's peak RSS here, else []."""
    try:
        import resource  # noqa: F401  (POSIX only; `-f` is GNU time, BSD /usr/bin/time has no such option)
    except ImportError:
        return []
    time_bin = Path("/usr/bin/time")
    if not (time_bin.is_file() and os.access(time_bin, os.X_OK)):
        return []
    try:
        probe = subprocess.run([str(time_bin), "--version"], shell=False, capture_output=True, text=True, timeout=10)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return []
    return [str(time_bin), "-f", "RSS_KIB=%M"] if probe.returncode == 0 and "GNU" in probe.stdout else []

def parse_modules(text):
    """'Init.Prelude,Init.Core' -> ['Init.Prelude', 'Init.Core']; ValueError when empty, blank or duplicated."""
    modules = [part.strip() for part in text.split(",")]
    if not text.strip() or not all(modules) or len(set(modules)) != len(modules):
        raise ValueError("--modules must be a comma-separated list of unique, non-empty module names")
    return modules

def load_map(path):
    """--constants-map file -> {module: non-negative int}; OSError / ValueError when it is not such a mapping."""
    data = json.loads(Path(path).resolve().read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not all(isinstance(k, str) and k and type(v) is int and v >= 0 for k, v in data.items()):
        raise ValueError("--constants-map must map module names to non-negative integers")
    return data

def run_round(cmd, module, timeout, env, wrapped):
    """One `CMD MODULE` run -> (ok, wall_s, peak_rss_mib, constants | None); a timeout or spawn failure never raises."""
    start = time.perf_counter()
    try:
        done = subprocess.run([*wrapped, cmd, module], shell=False, capture_output=True, text=True, errors="replace", timeout=timeout, env=env)
        output, code = (done.stdout or "") + (done.stderr or ""), done.returncode      # undecodable output must not crash
    except subprocess.TimeoutExpired:
        output, code = "", None
    except (OSError, ValueError):
        output, code = "", 1
    peak = re.search(r"RSS_KIB=(\d+)", output) if wrapped else None
    constants = re.search(r"constants=(\d+)", output)
    return code == 0, time.perf_counter() - start, int(peak.group(1)) / 1024 if peak else 0.001, int(constants.group(1)) if constants else None

def bench(cmd, kernel, modules, repeat, timeout, lean_path, cmap):
    """Run every module `repeat` times and aggregate; returns the report dict."""
    env = {**os.environ, "LEAN_PATH": str(lean_path)} if lean_path else None
    wrapped = rss_wrapper()
    runs = []
    for module in modules:
        rounds = [run_round(cmd, module, timeout, env, wrapped) for _ in range(repeat)]
        found = next((count for _, _, _, count in rounds if count is not None), 0)
        samples = [round(wall, 6) for _, wall, _, _ in rounds]
        runs.append({"module": module, "constants": cmap.get(module, found), "wall_s": statistics.median(samples),
                     "peak_rss_mib": max(peak for _, _, peak, _ in rounds), "ok": all(ok for ok, _, _, _ in rounds),
                     "samples_wall_s": samples})
    return {"kernel": kernel, "runs": runs}

def self_test():
    """Mock checker (a Python stub run with sys.executable): median of 3 repeats, --constants-map, a failed module, a timeout, bad args."""
    def run(*argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            try:
                return main(argv), out.getvalue()
            except SystemExit as exc:
                return exc.code, out.getvalue()

    def shape_ok(report):      # what render_olean_vs_leck.py requires of a --leck file
        return isinstance(report["kernel"], str) and len({r["module"] for r in report["runs"]}) == len(report["runs"]) and all(
            isinstance(r["module"], str) and r["module"] and type(r["constants"]) is int and r["constants"] >= 0
            and isinstance(r["wall_s"], float) and r["wall_s"] > 0 and math.isfinite(r["wall_s"])
            and isinstance(r["peak_rss_mib"], float) and r["peak_rss_mib"] > 0 and isinstance(r["ok"], bool) for r in report["runs"])

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        (root / "stub.py").write_text(STUB, encoding="utf-8")
        launcher = root / ("stub.cmd" if os.name == "nt" else "stub.sh")     # the --cmd the driver runs
        if os.name == "nt":
            launcher.write_text(f'@"{sys.executable}" "{root / "stub.py"}" %*\n', encoding="utf-8")
        else:
            launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{root / "stub.py"}" "$@"\n', encoding="utf-8")
            launcher.chmod(0o755)
        (root / "lean").mkdir()
        cmap = root / "constants.json"
        cmap.write_text(json.dumps({"Init.Prelude": 7, "Init.Core": 8, "Std": 9}), encoding="utf-8")
        log, out, peak = root / "calls.log", root / "report.json", 2.0 if rss_wrapper() else 0.001
        base = ("--cmd", str(launcher), "--lean-path", str(root / "lean"))
        os.environ[STUB_ENV] = json.dumps({"log": str(log), "exit": {}, "print": {"Init.Prelude": "constants=2352\n"},
                                           "sleep": {"Init.Prelude": [0.3, 0.1, 0.2], "Init.Core": [0.05], "Std": [0.05]}})
        try:
            assert run(*base, "--modules", "Std,Init.Prelude,Init.Core", "--repeat", "3", "--kernel-name", "leck",
                       "--constants-map", str(cmap), "--strict", "-o", str(out))[0] == 0
            report = json.loads(out.read_text(encoding="utf-8"))
            assert shape_ok(report) and report["kernel"] == "leck" and [r["module"] for r in report["runs"]] == ["Std", "Init.Prelude", "Init.Core"]
            assert [r["constants"] for r in report["runs"]] == [9, 7, 8] and all(r["ok"] and r["peak_rss_mib"] == peak for r in report["runs"])
            assert all(r["wall_s"] == statistics.median(r["samples_wall_s"]) and len(r["samples_wall_s"]) == 3 for r in report["runs"])
            first = report["runs"][1]
            assert 0.2 <= first["wall_s"] < 1.5 and first["samples_wall_s"][1] < first["samples_wall_s"][2] < first["samples_wall_s"][0]
            calls = log.read_text(encoding="utf-8").splitlines()
            assert [c.split()[0] for c in calls] == ["Std"] * 3 + ["Init.Prelude"] * 3 + ["Init.Core"] * 3 and all(c.endswith(str(root / "lean")) for c in calls)
            code, text = run(*base[:2], "--modules", "Init.Prelude,Std")        # no map: regex, then 0; default kernel name
            report = json.loads(text)
            assert code == 0 and shape_ok(report) and report["kernel"] == launcher.name and [r["constants"] for r in report["runs"]] == [2352, 0]
            os.environ[STUB_ENV] = json.dumps({"log": str(log), "exit": {"Std": 3}, "print": {}, "sleep": {}})
            assert run(*base[:2], "--modules", "Std,Init.Prelude")[0] == 0 and run(*base[:2], "--modules", "Std,Init.Prelude", "--strict")[0] == 1
            os.environ[STUB_ENV] = json.dumps({"log": str(log), "exit": {}, "print": {}, "sleep": {"Init.Slow": [0.6]}})
            slow = (*base[:2], "--modules", "Init.Slow", "--repeat", "2", "--timeout", "0.3")
            code, text = run(*slow)
            assert code == 0 and run(*slow, "--strict")[0] == 1 and not json.loads(text)["runs"][0]["ok"]
            assert min(json.loads(text)["runs"][0]["samples_wall_s"]) > 0.2
            before = len(log.read_text(encoding="utf-8").splitlines())
            for argv in ((), base[:2], base[2:], (*base[:2], "--modules", ""), (*base[:2], "--modules", "A,,B"), (*base[:2], "--modules", "A,A"),
                         (*base, "--modules", "A", "--repeat", "0"), (*base, "--modules", "A", "--repeat", "-1"), (*base, "--modules", "A", "--timeout", "0"),
                         (*base, "--modules", "A", "--timeout", "nan"), (*base, "--modules", "A", "--timeout", "inf"),
                         (*base[:2], "--modules", "A", "--lean-path", str(root / "absent")), (*base[:2], "--modules", "A", "--lean-path", str(cmap)),
                         (*base[:2], "--modules", "A", "--constants-map", str(root / "absent.json")), ("--cmd", str(root / "absent"), "--modules", "A"),
                         (*base[:2], "--modules", "A", "-o", str(root / ".." / "x.json")), (*base[:2], "--modules", "A", "-o", str(root / "absent" / "x.json"))):
                assert run(*argv)[0] == 2, argv
            for text in ("[]", "not json", '{"A": -1}', '{"A": "7"}', '{"A": true}', '{"A": 1.5}', '{"": 1}', '{"A": 1, "B": null}'):
                (root / "bad.json").write_text(text, encoding="utf-8")
                assert run(*base[:2], "--modules", "A", "--constants-map", str(root / "bad.json"))[0] == 2, text
            assert len(log.read_text(encoding="utf-8").splitlines()) == before          # rejected arguments run nothing
        finally:
            os.environ.pop(STUB_ENV, None)
    print("self-test passed")

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cmd", help="checker executable or command name (leck, lean4checker, ...)")
    parser.add_argument("--kernel-name", help="name written to the report (default: the command's base name)")
    parser.add_argument("--modules", help="comma-separated module names, e.g. Init.Prelude,Init.Core")
    parser.add_argument("--lean-path", type=Path, help="directory passed to the checker as LEAN_PATH")
    parser.add_argument("--constants-map", type=Path, help='JSON file {"Module": 2352, ...}')
    parser.add_argument("--repeat", type=int, default=1, help="rounds per module (default 1)")
    parser.add_argument("--timeout", type=float, default=600.0, help="seconds per round (default 600)")
    parser.add_argument("-o", "--out", type=Path, help="write the JSON report here instead of stdout")
    parser.add_argument("--strict", action="store_true", help="exit 1 unless every module is ok")
    parser.add_argument("--self-test", action="store_true", help="run built-in regression checks")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    try:
        modules = parse_modules(args.modules) if args.modules is not None else []
        cmap = load_map(args.constants_map) if args.constants_map is not None else {}
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not args.cmd or shutil.which(args.cmd) is None or not modules:
        parser.error("--cmd must be an executable file or a command on PATH, and --modules is required")
    if args.lean_path is not None and not args.lean_path.is_dir():
        parser.error("--lean-path must be an existing directory")
    if args.repeat < 1 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--repeat must be >= 1 and --timeout a finite positive number")
    if args.out is not None and (".." in args.out.parts or args.out.is_dir() or not args.out.parent.is_dir()):
        parser.error("-o must be a file path without '..' whose parent directory exists")
    report = bench(args.cmd, args.kernel_name or Path(args.cmd).name, modules, args.repeat, args.timeout, args.lean_path, cmap)
    text = json.dumps(report, indent=2)
    if args.out is None:
        print(text)
    else:
        try:
            args.out.resolve().write_text(text + "\n", encoding="utf-8")
        except OSError as exc:
            parser.error(str(exc))
        print(f"bench_leck_baseline: {len(modules)} module(s), {sum(run['ok'] for run in report['runs'])} ok -> {args.out}", file=sys.stderr)
    return 1 if args.strict and not all(run["ok"] for run in report["runs"]) else 0

if __name__ == "__main__":
    sys.exit(main())
