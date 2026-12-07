#!/usr/bin/env python3
"""Compare kernels from several `profile_slowest.py --json` reports as a race leaderboard.

Usage: python3 scripts/compare_arena_round.py [NAME=]JSON ... [--baseline [NAME=]JSON] [--strict] [--json]
       python3 scripts/compare_arena_round.py --self-test

Each input is what profile_slowest.py writes ({"cases": [{"path": "good/a.ndjson", "status": "PASS",
"seconds": 0.1, ...}, ...], ...}). A name defaults to the file stem, the baseline's to `baseline`.
Only the cases present in every report (matched by `path`) are counted. Per kernel on them:
`bad false-accept` = bad cases with status UNSOUND_FALSE_ACCEPT (a rejected bad case is PASS);
`good PASS` = good cases with status PASS; `Total (s)` = sum of the case latencies; `Speedup` =
baseline total / kernel total; `GeoMean speedup` = geometric mean of baseline time / kernel time
over the cases both finished (TIMEOUT and CRASH stay out of it, see `Crash/Timeout`). Ranking: zero
false accepts first, then good PASS descending, then total time ascending, then name; the baseline
gets a marked row too. Exit status: 0 = done, 1 = `--strict` and a candidate has a false accept,
2 = an input file is unreadable or violates the schema, a name is given twice, or no case is shared.
"""
import argparse, contextlib, io, json, math, sys, tempfile
from pathlib import Path

def md(text) -> str:
    """Escape text for a Markdown table cell (pipes, backticks, newlines)."""
    return str(text).replace("|", "\\|").replace("`", "'").replace("\n", " ")

def speed(value) -> str:
    """A speedup as `1.25x`, or `n/a` when it is undefined."""
    return "n/a" if value is None else f"{value:.2f}x"

def split_arg(arg: str, default: str) -> tuple:
    """Split a `NAME=JSON` argument into (name, path); a bare path is named `default`."""
    name, sep, path = arg.partition("=")
    if not sep or (not Path(path).is_file() and Path(arg).is_file()):
        return default, arg  # also a path that merely contains `=`
    return name or default, path

def unfinished(case: tuple) -> bool:
    """True when a (status, seconds) case is not a completed check: TIMEOUT or CRASH(rc)."""
    return case[0] == "TIMEOUT" or case[0].startswith("CRASH")

def load_report(arg: str, default: str) -> dict:
    """Read one report into {"name", "path", "cases": {path: (status, seconds)}}."""
    name, path = split_arg(arg, default)
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        cases = {}
        for case in data["cases"]:
            p, status, seconds = case["path"], case["status"], case["seconds"]
            if not isinstance(p, str) or not p or p in cases or p.split("/")[0] not in ("bad", "good"):
                raise ValueError(f"case path {p!r} must be unique and under bad/ or good/")
            if not isinstance(status, str) or type(seconds) not in (int, float) or not 0 <= seconds < math.inf:
                raise ValueError(f"case {p!r} needs a status and a finite non-negative latency")
            cases[p] = (status, float(seconds))
        if data.get("total_tests", len(cases)) != len(cases):
            raise ValueError(f"expected {len(cases)} cases, got {data.get('total_tests')}")
        return {"name": name, "path": path, "cases": cases}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"cannot read `{arg}`: {e if not isinstance(e, KeyError) else f'missing key {e}'}") from e

def metrics(run: dict, common: list, base) -> dict:
    """Score one kernel on the common cases; a speedup stays None without a baseline or when undefined."""
    c = run["cases"]
    unsound = sorted(p for p in common if c[p][0] == "UNSOUND_FALSE_ACCEPT")
    m = {"name": run["name"], "path": run["path"], "baseline": run is base, "false_accept": len(unsound),
         "false_accept_paths": unsound, "total_s": math.fsum(c[p][1] for p in common), "speedup_total": None,
         "geomean_speedup": None, "geomean_cases": 0,
         "bad_pass": sum(c[p][0] == "PASS" and p.startswith("bad/") for p in common),
         "good_pass": sum(c[p][0] == "PASS" and p.startswith("good/") for p in common),
         "crash_timeout": sum(unfinished(c[p]) for p in common)}
    if base is not None:
        b = base["cases"]
        m["speedup_total"] = math.fsum(b[p][1] for p in common) / m["total_s"] if m["total_s"] else None
        done = [p for p in common if 0 < c[p][1] and 0 < b[p][1] and not unfinished(c[p]) and not unfinished(b[p])]
        m["geomean_cases"] = len(done)
        if done:  # summed in log space: a long product of ratios would overflow a float
            m["geomean_speedup"] = math.exp(math.fsum(math.log(b[p][1] / c[p][1]) for p in done) / len(done))
    return m

def rank(runs: list, base) -> tuple:
    """(rows, common case paths): the cases every report shares, each kernel scored and sorted."""
    common = sorted(set.intersection(*(set(run["cases"]) for run in runs)))
    if not common:
        raise ValueError("the reports share no case (matched by path)")
    rows = [metrics(run, common, base) for run in runs]
    rows.sort(key=lambda r: (r["false_accept"] > 0, -r["good_pass"], r["total_s"], r["name"]))
    return [dict(rank=place, **r) for place, r in enumerate(rows, 1)], common

def render(rows: list, common: list, base) -> str:
    """The leaderboard as GitHub Markdown."""
    row = lambda cells: "| " + " | ".join(map(str, cells)) + " |"
    heads = ["Rank", "Kernel", "bad false-accept", "bad PASS", "good PASS", "Crash/Timeout", "Total (s)"]
    if base is not None:
        heads += [f"Speedup vs {md(base['name'])} (total)", "GeoMean speedup"]
    bad = sum(p.startswith("bad/") for p in common)
    out = ["## Arena Round Leaderboard", "",
           f"{len(rows)} kernel(s) on the {len(common)} cases they share ({bad} bad + {len(common) - bad} good).",
           "Ranked by: zero false accepts first, then good PASS (more is better), then total time.", "", row(heads),
           "| ---: | --- | ---: | ---: | ---: | ---: | ---: |" + (" ---: | ---: |" if base else "")]
    for r in rows:
        cells = [r["rank"], md(r["name"]) + (" (baseline)" if r["baseline"] else ""),
                 f"**{r['false_accept']}**" if r["false_accept"] else "0", r["bad_pass"], r["good_pass"],
                 r["crash_timeout"], f"{r['total_s']:.3f}"]
        if base is not None:
            less = f" ({r['geomean_cases']}/{len(common)} cases)" if r["geomean_cases"] < len(common) else ""
            cells += [speed(r["speedup_total"]), speed(r["geomean_speedup"]) + less]
        out.append(row(cells))
    unsound = [r for r in rows if r["false_accept"]]
    if unsound:
        out += ["", "### False accepts (P0 soundness red line)", ""]
        out += [f"- {md(r['name'])}: " + ", ".join(f"`{md(p)}`" for p in r["false_accept_paths"]) for r in unsound]
    return "\n".join(out)

def self_test():
    make = lambda name, times, **st: {"name": name, "path": name + ".json",  # as load_report() returns it
                                      "cases": {p: (st.get(p, "PASS"), s) for p, s in times.items()}}
    t0 = {"bad/a": 2.0, "bad/b": 8.0, "good/a": 1.0, "good/b": 4.0}  # baseline latencies, total 15 s
    base = make("base", t0)
    tuned = make("tuned", {"bad/a": 1.0, "bad/b": 1.0, "good/a": 1.0, "good/b": 4.0})  # ratios 2, 8, 1, 1
    slow = make("slow", {p: 3 * s for p, s in t0.items()})  # every ratio 1/3
    fewer = make("fewer", {p: 0.25 for p in t0}, **{"good/a": "FALSE_REJECT"})  # fastest, but one good case lost
    unsound = make("unsound", {p: 0.5 for p in t0}, **{"bad/a": "UNSOUND_FALSE_ACCEPT"})  # fast, but unsound
    rows, common = rank([base, unsound, slow, tuned, fewer], base)
    brief = lambda r: (r["rank"], r["name"], r["false_accept"], r["bad_pass"], r["good_pass"],  # the checked fields
                       r["crash_timeout"], r["total_s"], r["geomean_cases"])
    # Zero false accepts first, then good PASS down, then total time up: `unsound` is fast but last.
    assert [brief(r) for r in rows] == [
        (1, "tuned", 0, 2, 2, 0, 7.0, 4), (2, "base", 0, 2, 2, 0, 15.0, 4), (3, "slow", 0, 2, 2, 0, 45.0, 4),
        (4, "fewer", 0, 2, 1, 0, 1.0, 4), (5, "unsound", 1, 1, 2, 0, 2.0, 4)]
    by = {r["name"]: r for r in rows}
    assert by["tuned"]["speedup_total"] == 15 / 7 and abs(by["tuned"]["geomean_speedup"] - 2.0) < 1e-12  # (2*8)^(1/4)
    assert by["slow"]["speedup_total"] == 1 / 3 and abs(by["slow"]["geomean_speedup"] - 1 / 3) < 1e-12
    assert (by["base"]["baseline"], by["base"]["speedup_total"], by["base"]["geomean_speedup"]) == (True, 1.0, 1.0)
    assert by["unsound"]["false_accept_paths"] == ["bad/a"] and len(common) == 4
    # Only the cases every report shares are counted.
    partial = make("partial", {"bad/a": 1.0, "good/a": 1.0, "good/b": 1.0, "good/extra": 1.0})
    rows, common = rank([base, partial], base)
    assert common == ["bad/a", "good/a", "good/b"] and rows[0]["speedup_total"] == 7 / 3
    assert [brief(r) for r in rows] == [(1, "partial", 0, 1, 2, 0, 3.0, 3), (2, "base", 0, 1, 2, 0, 7.0, 3)]
    # TIMEOUT and CRASH stay out of the geometric mean but count in the total and in Crash/Timeout.
    flaky = make("flaky", {**t0, "good/a": 0.25, "good/b": 32.0}, **{"good/a": "CRASH(7)", "good/b": "TIMEOUT"})
    rows, _ = rank([base, flaky], base)
    assert brief(rows[1]) == (2, "flaky", 0, 2, 0, 2, 42.25, 2) and rows[1]["geomean_speedup"] == 1.0
    # 400 ratios of 1e10: their product overflows a float, the log-space mean does not.
    many = [f"good/c{i}" for i in range(400)]
    big, small = make("b", {p: 1e10 for p in many}), make("c", {p: 1.0 for p in many})
    assert all(r["speedup_total"] is None for r in rank([big, small], None)[0])  # no baseline: no speedup
    got = rank([big, small], big)[0][0]  # `small` ranks first
    assert (got["name"], got["geomean_cases"], got["speedup_total"]) == ("c", 400, 1e10)
    assert abs(got["geomean_speedup"] / 1e10 - 1) < 1e-12
    def cli(*argv) -> int:  # exit status of main() run in-process, its output silenced
        sys.argv = ["compare_arena_round.py", *argv]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return main()
    with tempfile.TemporaryDirectory() as tmp:
        def save(r: dict) -> str:  # write `r` as a profile_slowest.py report, return its path
            cases = [{"path": p, "status": st, "seconds": s} for p, (st, s) in r["cases"].items()]
            path = Path(tmp) / (r["name"] + ".json")
            path.write_text(json.dumps({"total_tests": len(cases), "cases": cases}), encoding="utf-8")
            return str(path)
        b, u = save(base), save(unsound)
        broken = Path(tmp) / "broken.json"
        broken.write_text("{not json", encoding="utf-8")
        assert cli(save(tuned), "--baseline", b) == 0 and cli(u, "--baseline", b) == 0
        assert cli(u, "--baseline", b, "--strict") == 1 and cli(b, "--baseline", u, "--strict") == 0  # baseline only
        e = save(make("elsewhere", {"bad/z": 1.0}))  # shares no case with `base`
        assert [cli(*a) for a in ([str(Path(tmp) / "x.json")], [str(broken)], [b, b], [b, e], [])] == [2] * 5
    print("self-test passed")

def main() -> int:
    ap = argparse.ArgumentParser(description="Race leaderboard from several profile_slowest.py --json reports.")
    ap.add_argument("candidate", nargs="*", metavar="[NAME=]JSON", help="candidate kernel report (name: file stem)")
    ap.add_argument("--baseline", metavar="[NAME=]JSON", help="baseline kernel report (default name: `baseline`)")
    ap.add_argument("--strict", action="store_true", help="exit 1 when a candidate has a false accept")
    ap.add_argument("--json", action="store_true", help="print JSON instead of the Markdown leaderboard")
    ap.add_argument("--self-test", action="store_true", help="run built-in checks")
    args = ap.parse_args()
    if args.self_test:
        return self_test() or 0
    try:
        base = load_report(args.baseline, "baseline") if args.baseline else None
        runs = [load_report(a, Path(a).stem) for a in args.candidate]
        names = [r["name"] for r in runs] + ([base["name"]] if base is not None else [])
        if not runs:
            raise ValueError("provide at least one report")
        if len(set(names)) != len(names):
            raise ValueError("kernel name given twice; use NAME=JSON to tell the reports apart")
        rows, common = rank(([base] if base is not None else []) + runs, base)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    code = int(args.strict and any(r["false_accept"] for r in rows if not r["baseline"]))
    report = {"common_cases": len(common), "common_bad": sum(p.startswith("bad/") for p in common),
              "kernels": len(rows), "baseline": base["name"] if base is not None else None, "strict": args.strict,
              "exit_code": code, "ranking": rows}
    print(json.dumps(report, indent=2) if args.json else render(rows, common, base))
    return code

if __name__ == "__main__":
    sys.exit(main())
