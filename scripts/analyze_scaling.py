#!/usr/bin/env python3
"""Speedup, efficiency and Amdahl serial fraction of bench runs taken at several core counts.

Usage: python3 scripts/analyze_scaling.py 1=run1.json 4=run4.json 32=run32.json [--json]
       python3 scripts/analyze_scaling.py --self-test

Each argument labels one `run_arena_bench.py --out-json` result with its core count (`CORES=JSON`,
a positive integer). The runs are sorted by core count and the smallest one is the baseline p0.
Every run must report the same `bad` / `good` status counts and the same `unsound` set as p0: a
difference is reported as drift (a concurrent run must not change the verdicts), and so is any
false accept; either makes the exit status 1. Per run: `Wall (s)` is the reported total wall
time, `Speedup S(p)` = T(p0) / T(p), `Efficiency E(p)` = S(p) / (p / p0), and the Amdahl serial
fraction `f` = (1/S - 1/p) / (1 - 1/p) is estimated only when p0 is 1 and p > 1.

Exit status: 0 = consistent runs, 1 = drift or a false accept, 2 = an input file is unreadable or
violates the schema, a label is not a positive integer, a core count is given twice, or fewer than
two runs are given.
"""
import argparse, contextlib, io, json, math, sys, tempfile
from pathlib import Path

def md(text) -> str:
    """Escape text for a Markdown table cell or list item (pipes, backticks, newlines)."""
    return str(text).replace("|", "\\|").replace("`", "'").replace("\n", " ")

def row(cells: list) -> str:
    """Join cells into one GitHub Markdown table row."""
    return "| " + " | ".join(str(c) for c in cells) + " |"

def ratio(value, unit: str) -> str:
    """`1.25x` (unit `x`) or `78.12%` (unit `%`), or `n/a` when the value is undefined."""
    return "n/a" if value is None else format(value, ".2%") if unit == "%" else f"{value:.2f}x"

def fold(statuses) -> dict:
    """Fold one category's `status -> count` map; every `CRASH(rc)` collapses into `CRASH`."""
    out = {}
    for status, n in statuses.items():
        if type(status) is not str or type(n) is not int or n < 0:
            raise ValueError(f"status counts must map a name to a non-negative integer, got {status!r}: {n!r}")
        key = "CRASH" if status.startswith("CRASH") else status
        out[key] = out.get(key, 0) + n
    return out

def shape(cores: int, path: str, data: dict) -> dict:
    """Validate one bench result (the schema run_arena_bench.py --out-json writes) and fold its counts."""
    summary = data["summary"]
    wall, tests = summary["total_wall_s"], summary["total_tests"]
    if type(wall) not in (int, float) or not 0 <= wall < math.inf:
        raise ValueError("total_wall_s must be a finite non-negative number")
    run = {"cores": cores, "path": path, "bad": fold(summary["bad"]), "good": fold(summary["good"]),
           "wall": float(wall), "tests": tests}
    if type(tests) is not int or tests < 0 or sum(run["bad"].values()) + sum(run["good"].values()) != tests:
        raise ValueError(f"total_tests ({tests}) must equal the summed status counts of both categories")
    if not isinstance(data["unsound"], list) or not all(type(p) is str for p in data["unsound"]):
        raise ValueError("unsound must be a list of file paths")
    run["unsound"] = sorted(data["unsound"])
    return run

def load_run(arg: str) -> dict:
    """Parse one `CORES=JSON` argument and read the bench result it names."""
    label, sep, path = arg.partition("=")
    if not sep or not label.isascii() or not label.isdigit() or int(label) < 1 or not path:
        raise ValueError(f"expected CORES=JSON with a positive integer core count, got `{arg}`")
    try:
        with open(path, encoding="utf-8") as f:
            return shape(int(label), path, json.load(f))
    except (OSError, ValueError, OverflowError, KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"cannot read `{path}`: {e if not isinstance(e, KeyError) else f'missing key {e}'}") from e

def analyze(runs: list) -> tuple:
    """(rows, p0, problems): the runs sorted by core count, each scored against the smallest one."""
    runs = sorted(runs, key=lambda run: run["cores"])
    p0, base, rows, problems = runs[0]["cores"], runs[0], [], []
    for run in runs:
        where = f"{run['cores']} cores"
        if run["bad"].get("UNSOUND_FALSE_ACCEPT", 0) or run["unsound"]:
            paths = ", ".join(run["unsound"]) or "no path listed"
            problems.append(f"{where}: false accepts (`{run['path']}`): {paths}")
        for cat in ("bad", "good"):
            for key in sorted(set(base[cat]) | set(run[cat])):
                was, now = base[cat].get(key, 0), run[cat].get(key, 0)
                if was != now:
                    problems.append(f"{where}: {cat} {key} count {was} -> {now} (p0 has {was})")
        for path in sorted(set(base["unsound"]) ^ set(run["unsound"])):
            problems.append(f"{where}: unsound `{path}` " + ("added" if path in run["unsound"] else "gone"))
        p = run["cores"] / p0
        s = base["wall"] / run["wall"] if run["wall"] > 0 else None
        rows.append({"cores": run["cores"], "path": run["path"], "tests": run["tests"], "wall_s": run["wall"],
                     "speedup": s, "efficiency": s / p if s is not None else None,
                     "amdahl_f": (1 / s - 1 / p) / (1 - 1 / p) if s and p0 == 1 and p > 1 else None})
    return rows, p0, problems

def render(rows: list, p0: int, problems: list) -> str:
    """The scaling curve as GitHub Markdown."""
    out = ["## Arena Scaling", "",
           f"{len(rows)} runs, sorted by core count; the {p0}-core run is the baseline p0. "
           "Speedup = T(p0) / T(p); efficiency = speedup / (p / p0); "
           "Amdahl serial f = (1/S - 1/p) / (1 - 1/p), estimated only when p0 is 1 and p > 1.", "",
           row(["Cores", "Tests", "Wall (s)", "Speedup S(p)", "Efficiency E(p)", "Amdahl serial f"]),
           "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        serial = "n/a" if r["amdahl_f"] is None else f"{r['amdahl_f']:.4f}"
        out.append(row([f"{r['cores']} (p0)" if r["cores"] == p0 else r["cores"], r["tests"], f"{r['wall_s']:.3f}",
                        ratio(r["speedup"], "x"), ratio(r["efficiency"], "%"), serial]))
    if problems:
        out += ["", "### Warnings (exit status 1)", ""] + [f"- {md(text)}" for text in problems]
    return "\n".join(out)

def report(wall, bad=None, good=None, unsound=()) -> dict:
    """A run_arena_bench.py --out-json document, as the self-test builds it in memory and on disk."""
    bad = {"PASS": 2} if bad is None else bad
    good = {"PASS": 3} if good is None else good
    return {"summary": {"bad": bad, "good": good, "total_wall_s": wall,
                        "total_tests": sum(bad.values()) + sum(good.values())}, "unsound": list(unsound)}

def self_test():
    run = lambda cores, wall, **kw: shape(cores, f"run{cores}.json", report(wall, **kw))
    # Ideal linear scaling, T(p) = 8 / p: S(p) = p, E(p) = 1 and no serial part. The input order is shuffled.
    rows, p0, problems = analyze([run(p, 8 / p) for p in (8, 1, 4, 2)])
    assert p0 == 1 and [r["cores"] for r in rows] == [1, 2, 4, 8] and problems == []
    assert [r["speedup"] for r in rows] == [1.0, 2.0, 4.0, 8.0] and all(r["efficiency"] == 1.0 for r in rows)
    assert [r["amdahl_f"] for r in rows] == [None, 0.0, 0.0, 0.0]
    # Amdahl with a 50% serial part, T(p) = 0.5 + 0.5 / p: every estimate gives f = 0.5.
    rows, p0, problems = analyze([run(p, 0.5 + 0.5 / p) for p in (1, 2, 4, 32)])
    assert all(abs(r["amdahl_f"] - 0.5) < 1e-12 for r in rows[1:]) and abs(rows[1]["speedup"] - 4 / 3) < 1e-12
    assert abs(rows[3]["efficiency"] - (1 / 0.515625) / 32) < 1e-12 and problems == []
    # No estimate without a 1-core baseline.
    rows, p0, problems = analyze([run(p, 16 / p) for p in (4, 8, 16)])
    assert p0 == 4 and [r["speedup"] for r in rows] == [1.0, 2.0, 4.0] and all(r["amdahl_f"] is None for r in rows)
    # Drift against p0: a status count or an unsound path that differs; any false accept.
    _, _, problems = analyze([run(1, 8.0), run(4, 2.0, good={"PASS": 2, "TIMEOUT": 1})])
    assert problems == ["4 cores: good PASS count 3 -> 2 (p0 has 3)", "4 cores: good TIMEOUT count 0 -> 1 (p0 has 0)"]
    _, _, problems = analyze([run(1, 8.0, unsound=["bad/x"]), run(4, 2.0)])
    assert problems == ["1 cores: false accepts (`run1.json`): bad/x", "4 cores: unsound `bad/x` gone"], problems
    unsound = {"PASS": 1, "UNSOUND_FALSE_ACCEPT": 1}
    _, _, problems = analyze([run(1, 8.0), run(4, 2.0, bad=unsound, unsound=["bad/y"])])
    assert len(problems) == 4 and problems[0] == "4 cores: false accepts (`run4.json`): bad/y", problems
    assert problems[-1] == "4 cores: unsound `bad/y` added"
    # Different exit codes fold into one CRASH bucket: no drift as long as the folded counts agree.
    _, _, problems = analyze([run(1, 8.0, bad={"PASS": 1, "CRASH(7)": 1}), run(4, 2.0, bad={"PASS": 1, "CRASH(9)": 1})])
    assert problems == []
    def cli(*argv) -> int:  # exit status of main() run in-process, its output silenced
        sys.argv = ["analyze_scaling.py", *argv]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return main()
    with tempfile.TemporaryDirectory() as tmp:
        def save(name, *args, **kw) -> str:  # write a bench result, return its path
            path = Path(tmp) / name
            path.write_text(json.dumps(report(*args, **kw)), encoding="utf-8")
            return str(path)
        a, b = save("a.json", 8.0), save("b.json", 2.0)
        drift = save("drift.json", 2.0, good={"PASS": 2, "TIMEOUT": 1})
        unsound = save("unsound.json", 8.0, bad={"PASS": 1, "UNSOUND_FALSE_ACCEPT": 1}, unsound=["bad/x"])
        other = Path(tmp) / "other.json"  # a profile_slowest.py report: not a bench result
        other.write_text(json.dumps({"total_tests": 1, "cases": []}), encoding="utf-8")
        assert cli(f"1={a}", f"4={b}") == 0 and cli(f"4={b}", f"1={a}") == 0 and cli(f"1={a}", f"4={b}", "--json") == 0
        assert cli(f"1={a}", f"4={drift}") == 1 and cli(f"1={unsound}", f"4={b}") == 1
        bad = [[], [f"1={a}"], [a], [f"x={a}"], [f"0={a}"], [f"1.5={a}"], [f"1={a}", f"1={b}"],
               [f"1={a}", f"4={other}"], [f"1={a}", f"4={Path(tmp) / 'missing.json'}"]]
        assert [cli(*argv) for argv in bad] == [2] * len(bad), [cli(*argv) for argv in bad]
    print("self-test passed")

def main() -> int:
    ap = argparse.ArgumentParser(description="Scaling analysis of bench runs labelled with their core counts.")
    ap.add_argument("runs", nargs="*", metavar="CORES=JSON",
                    help="run_arena_bench.py --out-json result labelled with its core count")
    ap.add_argument("--json", action="store_true", help="print JSON instead of the Markdown table")
    ap.add_argument("--self-test", action="store_true", help="run built-in checks")
    args = ap.parse_args()
    if args.self_test:
        return self_test() or 0
    try:
        runs = [load_run(arg) for arg in args.runs]
        if len(runs) < 2:
            raise ValueError("give at least two runs, as CORES=JSON")
        if len({run["cores"] for run in runs}) != len(runs):
            raise ValueError("core count given twice")
        rows, p0, problems = analyze(runs)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    report = {"p0": p0, "runs": rows, "problems": problems, "exit_code": int(bool(problems))}
    print(json.dumps(report, indent=2) if args.json else render(rows, p0, problems))
    return report["exit_code"]

if __name__ == "__main__":
    sys.exit(main())
