#!/usr/bin/env python3
"""Per-case latency diff of two `profile_slowest.py --json` reports, baseline vs candidate.

Usage: python3 scripts/diff_case_latency.py BASELINE CANDIDATE [--top K] [--min-delta-ms MS] [--json]
       python3 scripts/diff_case_latency.py --self-test

Both inputs are what profile_slowest.py writes: a JSON object with a `cases` list of
{"path": "good/a.ndjson", "status": "PASS", "seconds": 0.1, ...}. Only the cases present in both
reports (matched by `path`) are compared. Per common case: `delta_ms` = candidate latency minus
baseline latency in milliseconds (negative = faster) and `speedup` = baseline / candidate.

Status regression (exit status 1): any `UNSOUND_FALSE_ACCEPT` in the candidate, on any case, even
when the baseline had it too, or a common case whose candidate status is CRASH, TIMEOUT or
FALSE_REJECT while the baseline's was not. Cases that are CRASH or TIMEOUT in either report are
left out of the latency tables (their latency is not a completed check) and listed with every other
status change instead. The tables rank the remaining cases by delta_ms: the K largest speedups
(most negative) and the K largest regressions (most positive); changes smaller than
`--min-delta-ms` are skipped as noise.

Exit status: 0 = compared, no status regression, 1 = status regression, 2 = an input file is
unreadable or violates the schema, the reports share no case, or the arguments are invalid.
"""
import argparse, contextlib, io, json, math, sys, tempfile
from pathlib import Path

def md(text) -> str:
    """Escape text for a Markdown table cell or list item (pipes, backticks, newlines)."""
    return str(text).replace("|", "\\|").replace("`", "'").replace("\n", " ")

def row(cells: list) -> str:
    """Join cells into one GitHub Markdown table row."""
    return "| " + " | ".join(str(c) for c in cells) + " |"

def unfinished(status: str) -> bool:
    """True for a status whose latency is not that of a completed check: TIMEOUT or CRASH(rc)."""
    return status == "TIMEOUT" or status.startswith("CRASH")

def regression(status: str) -> bool:
    """True for a candidate status that regresses when it is new: CRASH, TIMEOUT or FALSE_REJECT."""
    return status in ("TIMEOUT", "FALSE_REJECT") or status.startswith("CRASH")

def load(arg: str) -> dict:
    """Read one report into {"path", "cases": {case path: (status, seconds)}}."""
    try:
        with open(arg, encoding="utf-8") as f:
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
        return {"path": arg, "cases": cases}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"cannot read `{arg}`: {e if not isinstance(e, KeyError) else f'missing key {e}'}") from e

def compare(base: dict, cand: dict) -> dict:
    """Diff the candidate against the baseline on their common cases; raises ValueError when they share none."""
    b, c = base["cases"], cand["cases"]
    common = sorted(set(b) & set(c))
    if not common:
        raise ValueError("the reports share no case (matched by path)")
    regressions = [f"false accept: {p}" for p in sorted(c) if c[p][0] == "UNSOUND_FALSE_ACCEPT"]
    changes, rows = [], []
    for p in common:
        (bs, bs_s), (cs, cs_s) = b[p], c[p]
        if regression(cs) and not regression(bs):
            regressions.append(f"{p}: {bs} -> {cs}")
        if bs != cs or unfinished(bs) or unfinished(cs):
            changes.append({"path": p, "base": bs, "cand": cs})
        if not unfinished(bs) and not unfinished(cs):
            rows.append({"path": p, "base_ms": bs_s * 1000, "cand_ms": cs_s * 1000, "delta_ms": (cs_s - bs_s) * 1000,
                         "speedup": bs_s / cs_s if cs_s > 0 else None})
    return {"common_cases": len(common), "rows": rows, "status_changes": changes, "regressions": regressions}

def top_tables(rows: list, top: int, min_delta: float) -> tuple:
    """(speedups, regressions): the K most negative and the K most positive delta_ms, skipping noise."""
    speed = sorted((r for r in rows if r["delta_ms"] <= -min_delta), key=lambda r: (r["delta_ms"], r["path"]))[:top]
    slow = sorted((r for r in rows if r["delta_ms"] >= min_delta), key=lambda r: (-r["delta_ms"], r["path"]))[:top]
    return speed, slow

def table(title: str, rows: list) -> list:
    """One Top-K table as Markdown lines."""
    out = [f"### {title}", "", row(["Case", "base (ms)", "cand (ms)", "delta (ms)", "speedup"]),
           "| --- | ---: | ---: | ---: | ---: |"]
    for r in rows:
        sp = "n/a" if r["speedup"] is None else f"{r['speedup']:.2f}x"
        out.append(row([md(r["path"]), f"{r['base_ms']:.3f}", f"{r['cand_ms']:.3f}", f"{r['delta_ms']:+.3f}", sp]))
    return out

def render(result: dict, speed: list, slow: list, min_delta: float) -> str:
    """The diff as GitHub Markdown: the two tables, then the status changes and regressions."""
    out = ["## Per-case latency diff: baseline -> candidate", "",
           f"{result['common_cases']} common cases; {len(result['rows'])} of them ranked in the tables "
           f"(CRASH and TIMEOUT cases are left out); changes smaller than {min_delta:g} ms are skipped as noise.", ""]
    out += table(f"Top {len(speed)} speedups", speed) + [""] + table(f"Top {len(slow)} regressions in latency", slow)
    out += ["", "### Status changes", ""]
    out += [f"- {md(ch['path'])}: `{ch['base']}` -> `{ch['cand']}`" for ch in result["status_changes"]] or ["- none"]
    if result["regressions"]:
        out += ["", "### Status regressions (exit status 1)", ""] + [f"- {md(text)}" for text in result["regressions"]]
    return "\n".join(out)

def run(times: dict, **statuses) -> dict:
    """A loaded report equivalent from {path: seconds}; a status defaults to PASS."""
    return {"path": "r.json", "cases": {p: (statuses.get(p, "PASS"), s) for p, s in times.items()}}

def self_test():
    t0 = {"bad/a": 2.0, "bad/b": 8.0, "good/a": 1.0, "good/b": 4.0, "good/c": 0.5, "good/d": 1.0}
    t1 = {"bad/a": 1.0, "bad/b": 1.0, "good/a": 3.0, "good/b": 4.0, "good/c": 0.5, "good/d": 1.0005}
    res = compare(run(t0), run(t1))
    by = {r["path"]: r for r in res["rows"]}
    # delta_ms = candidate - baseline (negative = faster); speedup = baseline / candidate.
    assert by["bad/b"]["delta_ms"] == -7000 and by["bad/b"]["speedup"] == 8.0 and by["bad/a"]["speedup"] == 2.0
    assert by["good/a"]["delta_ms"] == 2000 and abs(by["good/a"]["speedup"] - 1 / 3) < 1e-12
    assert abs(by["good/d"]["delta_ms"] - 0.5) < 1e-9 and by["good/b"]["delta_ms"] == 0 and res["regressions"] == []
    speed, slow = top_tables(res["rows"], 10, 1.0)  # good/d (+0.5 ms) is below the default noise floor
    assert [r["path"] for r in speed] == ["bad/b", "bad/a"] and [r["path"] for r in slow] == ["good/a"]
    assert [r["path"] for r in top_tables(res["rows"], 10, 0.1)[1]] == ["good/a", "good/d"]  # lower floor
    assert [r["path"] for r in top_tables(res["rows"], 1, 0.1)[0]] == ["bad/b"]  # --top 1
    # A new CRASH, TIMEOUT or FALSE_REJECT is a regression and is listed; only the unfinished ones leave the tables.
    for path, status in (("good/a", "TIMEOUT"), ("good/b", "CRASH(7)"), ("good/c", "FALSE_REJECT")):
        res = compare(run(t0), run(t1, **{path: status}))
        assert res["regressions"] == [f"{path}: PASS -> {status}"], res["regressions"]
        assert {"path": path, "base": "PASS", "cand": status} in res["status_changes"]
        assert (path in {r["path"] for r in res["rows"]}) == (status == "FALSE_REJECT")
    # Any false accept in the candidate regresses, even one the baseline had too; one only in the baseline does not.
    assert compare(run(t0), run(t1, **{"bad/a": "UNSOUND_FALSE_ACCEPT"}))["regressions"] == ["false accept: bad/a"]
    both = {"bad/a": "UNSOUND_FALSE_ACCEPT"}
    assert compare(run(t0, **both), run(t1, **both))["regressions"] == ["false accept: bad/a"]
    res = compare(run(t0, **both), run(t1))
    assert res["regressions"] == []
    assert {"path": "bad/a", "base": "UNSOUND_FALSE_ACCEPT", "cand": "PASS"} in res["status_changes"]
    # A TIMEOUT the baseline already had is not new; a new DECLINED is listed but is not in the regression list.
    assert compare(run(t0, **{"good/a": "TIMEOUT"}), run(t1, **{"good/a": "TIMEOUT"}))["regressions"] == []
    assert compare(run(t0), run(t1, **{"good/a": "DECLINED"}))["regressions"] == []

    def cli(*argv) -> int:  # exit status of main() run in-process, its output silenced
        sys.argv = ["diff_case_latency.py", *argv]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                return main()
            except SystemExit as e:  # argparse rejects a non-numeric --min-delta-ms
                return e.code

    with tempfile.TemporaryDirectory() as tmp:
        def save(name, r) -> str:  # write `r` as a profile_slowest.py report, return its path
            cases = [{"path": p, "status": st, "seconds": s} for p, (st, s) in r["cases"].items()]
            path = Path(tmp) / name
            path.write_text(json.dumps({"total_tests": len(cases), "cases": cases}), encoding="utf-8")
            return str(path)
        b, c = save("base.json", run(t0)), save("cand.json", run(t1))
        assert cli(b, c) == 0 and cli(b, c, "--json") == 0 and cli(b, c, "--top", "2", "--min-delta-ms", "0.1") == 0
        unsound = save("unsound.json", run(t1, **{"bad/a": "UNSOUND_FALSE_ACCEPT"}))
        timeout = save("timeout.json", run(t1, **{"good/a": "TIMEOUT"}))
        assert cli(b, unsound) == 1 and cli(b, timeout) == 1 and cli(b, timeout, "--json") == 1
        wrong = Path(tmp) / "wrong.json"  # a run_arena_bench.py result: no `cases`
        wrong.write_text(json.dumps({"summary": {}}), encoding="utf-8")
        bad = [[], [b], [b, str(Path(tmp) / "missing.json")], [b, save("other.json", run({"bad/z": 1.0}))],
               [b, str(wrong)], [b, c, "--top", "-1"], [b, c, "--min-delta-ms", "-1"], [b, c, "--min-delta-ms", "x"]]
        assert [cli(*argv) for argv in bad] == [2] * len(bad), [cli(*argv) for argv in bad]
    print("self-test passed")

def main() -> int:
    ap = argparse.ArgumentParser(description="Per-case latency diff of two profile_slowest.py --json reports.")
    ap.add_argument("baseline", nargs="?", metavar="BASELINE", help="report of the baseline kernel")
    ap.add_argument("candidate", nargs="?", metavar="CANDIDATE", help="report of the candidate kernel")
    ap.add_argument("--top", type=int, default=10, metavar="K", help="rows per table (default: 10)")
    ap.add_argument("--min-delta-ms", type=float, default=1.0, metavar="MS",
                    help="skip changes smaller than this many milliseconds (default: 1.0)")
    ap.add_argument("--json", action="store_true", help="print JSON instead of the Markdown tables")
    ap.add_argument("--self-test", action="store_true", help="run built-in checks")
    args = ap.parse_args()
    if args.self_test:
        return self_test() or 0
    try:
        if not args.baseline or not args.candidate:
            raise ValueError("provide a BASELINE and a CANDIDATE report")
        if args.top < 0 or not 0 <= args.min_delta_ms < math.inf:
            raise ValueError("--top and --min-delta-ms must be non-negative")
        base, cand = load(args.baseline), load(args.candidate)
        result = compare(base, cand)
        speed, slow = top_tables(result["rows"], args.top, args.min_delta_ms)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    code = int(bool(result["regressions"]))
    report = {"baseline": args.baseline, "candidate": args.candidate, "common_cases": result["common_cases"],
              "min_delta_ms": args.min_delta_ms, "top": args.top, "speedups": speed, "regressions": slow,
              "exit_code": code, "status_changes": result["status_changes"],
              "status_regressions": result["regressions"]}
    print(json.dumps(report, indent=2) if args.json else render(result, speed, slow, args.min_delta_ms))
    return code

if __name__ == "__main__":
    sys.exit(main())
