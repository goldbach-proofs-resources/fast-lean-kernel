#!/usr/bin/env python3
"""Lean Kernel Arena PK leaderboard: our profile_slowest.py --json report against reference checker timings.

Usage: python3 scripts/compare_arena_leaderboard.py --ours PROFILE.json --ref REF.json [--ours-name NAME]
       [--title TITLE] [--json] [--strict] | --self-test
--ref is {"checkers": [...], "cases": {"good/a.ndjson": {"official": 0.38, "alien": null}}}; cases are aligned by path
(ascending). A case we did not pass is shown as 🔴 <status> and never counts as a win. Per passed case: rank among
the checkers with a reading (1 = fastest), speedup = ref_s / ours_s. Exit: 0 done, 1 --strict and a common case is
not PASS, 2 invalid arguments / input or no common case.
"""
import argparse, contextlib, io, json, math, sys, tempfile
from pathlib import Path

def number(value, what, positive=False):
    """Finite non-negative number (positive when asked) or ValueError; booleans are not numbers."""
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{what} must be a finite {'positive' if positive else 'non-negative'} number")
    return float(value)

def ratio(ref_s, ours_s):
    """ref_s / ours_s, or None when ours_s is 0 or the quotient is not finite (no division by zero, no inf)."""
    value = ref_s / ours_s if ours_s else None
    return value if value is not None and math.isfinite(value) else None

def load_ours(data):
    """profile_slowest.py --json payload -> {path: (seconds, status)}; ValueError if it violates the schema."""
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError("--ours: expected an object with a 'cases' list")
    ours = {}
    for index, case in enumerate(data["cases"]):
        where = f"--ours: cases[{index}]"
        if not isinstance(case, dict) or not isinstance(case.get("path"), str) or not case["path"] \
                or not isinstance(case.get("status"), str):
            raise ValueError(f"{where} needs a non-empty string path and a string status")
        if case["path"] in ours:
            raise ValueError(f"{where}: duplicate path {case['path']}")
        ours[case["path"]] = (number(case.get("seconds"), f"{where} seconds"), case["status"])
    return ours

def load_ref(data, ours_name):
    """Reference payload -> (checkers, {path: {checker: seconds | None}}); ValueError if it violates the schema."""
    checkers = data.get("checkers") if isinstance(data, dict) else None
    if not isinstance(checkers, list) or not checkers or not all(isinstance(c, str) and c for c in checkers) \
            or len(set(checkers)) != len(checkers) or ours_name in checkers or not isinstance(data.get("cases"), dict):
        raise ValueError("--ref: needs unique non-empty checker names (not our name) and a 'cases' object")
    cases = {}
    for path, readings in data["cases"].items():
        if not isinstance(readings, dict) or not set(readings) <= set(checkers):
            raise ValueError(f"--ref: {path} must map listed checker names to seconds or null")
        cases[path] = {c: None if v is None else number(v, f"--ref: {path} / {c}", True) for c, v in readings.items()}
    return checkers, cases

def compare(ours, ours_name, checkers, ref, title):
    """Align on the common paths; return the report (per-case rows, per-checker summary, pass/fail)."""
    paths = sorted(set(ours) & set(ref))
    if not paths:
        raise ValueError("no case in common between --ours and --ref")
    stats = {c: {"checker": c, "cases": 0, "wins": 0, "logs": [], "ref_s": 0.0, "ours_s": 0.0} for c in checkers}

    def analyse(path):
        ours_s, status = ours[path]
        row = {"path": path, "ours_s": ours_s, "status": status, "passed": status == "PASS", "rank": None,
               "ref_s": {c: ref[path].get(c) for c in checkers}, "speedup": {c: None for c in checkers}}
        if row["passed"]:
            row["rank"] = 1 + sum(1 for v in ref[path].values() if v is not None and v < ours_s)
            for checker, ref_s in ref[path].items():
                if ref_s is None:
                    continue
                stat, speedup = stats[checker], ratio(ref_s, ours_s)
                stat.update(cases=stat["cases"] + 1, wins=stat["wins"] + (ours_s < ref_s), ref_s=stat["ref_s"] + ref_s, ours_s=stat["ours_s"] + ours_s)
                row["speedup"][checker] = speedup
                if speedup:
                    stat["logs"].append(math.log(speedup))
        return row

    rows = [analyse(path) for path in paths]
    summary = sorted(({"checker": stat["checker"], "cases": stat["cases"], "wins": stat["wins"],
                       "win_rate": stat["wins"] / stat["cases"] if stat["cases"] else None,
                       "geomean_speedup": math.exp(sum(stat["logs"]) / len(stat["logs"])) if stat["logs"] else None,
                       "total_speedup": ratio(stat["ref_s"], stat["ours_s"])} for stat in stats.values()),
                     key=lambda s: (s["geomean_speedup"] is None, -(s["geomean_speedup"] or 0.0), s["checker"]))
    return {"title": title, "ours": ours_name, "checkers": checkers, "common": len(paths),
            "ok": all(row["passed"] for row in rows), "failed": [row["path"] for row in rows if not row["passed"]],
            "summary": summary, "cases": rows}

def ref_cell(row, checker):
    """One reference cell: the time, plus the speedup when we passed (inf when ours_s is 0 or it overflows)."""
    ref_s = row["ref_s"][checker]
    if ref_s is None:
        return "n/a"
    if not row["passed"]:
        return f"{ref_s:.3f}"
    speedup = row["speedup"][checker]
    return f"{ref_s:.3f} ({speedup:.2f}x)" if speedup is not None else f"{ref_s:.3f} (inf)"

def markdown(report):
    """GitHub Markdown: headline, per-checker summary (strongest opponent first) and the per-case PK table."""
    md = lambda text: str(text).replace("|", "\\|")
    speed = lambda value: "n/a" if value is None else f"{value:.2f}x"
    pct = lambda value: "n/a" if value is None else f"{100 * value:.1f}%"
    state = lambda row: f"{row['rank'] or 'n/a'} | {'PASS' if row['passed'] else '🔴 ' + md(row['status'])}"
    verdict = "✅ all passed" if report["ok"] else f"🔴 {len(report['failed'])} not passed"
    lines = [f"## 🏆 {report['title']}", "",
             f"**{md(report['ours'])}** vs {len(report['checkers'])} Arena checker(s) on {report['common']} common case(s): {verdict}",
             "", "| Checker | Cases | Wins | Win rate | Geomean speedup | Total speedup |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    lines += [f"| {md(s['checker'])} | {s['cases']} | {s['wins']} | {pct(s['win_rate'])} | {speed(s['geomean_speedup'])} | {speed(s['total_speedup'])} |"
              for s in report["summary"]]
    lines += ["", "| Case | Ours (s) | " + " | ".join(f"{md(c)} (s)" for c in report["checkers"]) + " | Rank | Status |",
              "| --- | ---: | " + " | ".join("---:" for _ in report["checkers"]) + " | ---: | --- |"]
    lines += [f"| `{md(row['path'])}` | {row['ours_s']:.3f} | " + " | ".join(ref_cell(row, c) for c in report["checkers"])
              + f" | {state(row)} |" for row in report["cases"]]
    return "\n".join(lines)

def self_test():
    """Multi-checker comparison, missing readings, a failed case under --strict, ours_s == 0 and every exit-2 path."""
    def run(*argv):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                return main(argv)
            except SystemExit as exc:
                return exc.code

    ours = {"cases": [{"path": "good/a.ndjson", "seconds": 0.2, "status": "PASS"},
                      {"path": "good/b.ndjson", "seconds": 0.0, "status": "PASS"},
                      {"path": "bad/c.ndjson", "seconds": 1.5, "status": "UNSOUND_FALSE_ACCEPT"}]}
    ref = {"checkers": ["official", "alien", "nano-lean"], "cases": {
        "good/a.ndjson": {"official": 0.4, "alien": 0.1, "nano-lean": None},
        "good/b.ndjson": {"official": 2.0, "alien": 0.5},
        "bad/c.ndjson": {"official": 1.0, "alien": 0.9, "nano-lean": 0.8}}}
    report = compare(load_ours(ours), "fast-lean-kernel", *load_ref(ref, "fast-lean-kernel"), "T")
    failed, a, b = report["cases"]
    assert [row["path"] for row in report["cases"]] == ["bad/c.ndjson", "good/a.ndjson", "good/b.ndjson"]
    assert not failed["passed"] and failed["rank"] is None and set(failed["speedup"].values()) == {None}
    assert (a["rank"], a["speedup"]) == (2, {"official": 2.0, "alien": 0.5, "nano-lean": None})
    assert (b["rank"], set(b["speedup"].values())) == (1, {None})          # ours_s == 0: no division by zero
    rnd = lambda value: None if value is None else round(value, 9)
    assert {s["checker"]: (s["cases"], s["wins"], rnd(s["win_rate"]), rnd(s["geomean_speedup"]), rnd(s["total_speedup"]))
            for s in report["summary"]} == {"official": (2, 2, 1.0, 2.0, 12.0), "alien": (2, 1, 0.5, 0.5, 3.0),
                                            "nano-lean": (0, 0, None, None, None)}
    card = markdown(report)
    assert [s["checker"] for s in report["summary"]] == ["official", "alien", "nano-lean"] and report["failed"] == ["bad/c.ndjson"]
    assert not report["ok"] and all(mark in card for mark in ("🔴 UNSOUND_FALSE_ACCEPT", "n/a", "(inf)", "🏆 T", "| 2 |"))

    with tempfile.TemporaryDirectory() as temp:
        ours_path, ref_path, bad_path = Path(temp, "ours.json"), Path(temp, "ref.json"), Path(temp, "bad.json")
        ours_path.write_text(json.dumps(ours), encoding="utf-8")
        ref_path.write_text(json.dumps(ref), encoding="utf-8")
        base = ("--ours", str(ours_path), "--ref", str(ref_path))
        assert run(*base) == 0 and run(*base, "--strict") == 1 and run(*base, "--json", "--strict") == 1
        ref_path.write_text(json.dumps(dict(ref, cases={p: ref["cases"][p] for p in ("good/a.ndjson", "good/b.ndjson")})), encoding="utf-8")
        assert run(*base, "--strict") == 0 and run(*base, "--ours-name", "ours", "--title", "X", "--json") == 0
        ref_path.write_text(json.dumps(ref), encoding="utf-8")
        case0, ref0, dump = ours["cases"][0], {"checkers": ["official"], "cases": {"good/a.ndjson": {"official": 0.4}}}, json.dumps
        bad_ours = ["{}", '{"cases": {}}', "not json", dump([case0, case0]), dump([dict(case0, path="")])]
        bad_ours += [dump([{**case0, key: value}]) for key, value in (("path", 1), ("seconds", -1), ("seconds", True),
                                                                     ("seconds", "0.1"), ("seconds", float("nan")), ("status", 1))]
        bad_ref = ["{}", "not json", dump(dict(ref0, checkers=[])), dump(dict(ref0, checkers=["o", "o"])), dump(dict(ref0, checkers=[""])),
                   dump(dict(ref0, checkers=["fast-lean-kernel"])), dump(dict(ref0, checkers=[1])), dump(dict(ref0, cases=[])),
                   dump(dict(ref0, cases={"good/a.ndjson": 0.4})), dump(dict(ref0, cases={"good/a.ndjson": {"alien": 0.4}})),
                   dump(dict(ref0, cases={"good/x.ndjson": {"official": 0.4}}))]
        bad_ref += [dump(dict(ref0, cases={"good/a.ndjson": {"official": v}})) for v in (0, -1, float("nan"), float("inf"), True, "0.4")]
        for payload in bad_ours + bad_ref:          # every payload is invalid as --ours and as --ref
            bad_path.write_text(payload, encoding="utf-8")
            assert run("--ours", str(bad_path), "--ref", str(ref_path)) == 2 and run("--ours", str(ours_path), "--ref", str(bad_path)) == 2, payload
        for argv in (("--ours", str(ours_path)), (), ("--ours", str(ours_path), "--ref", str(Path(temp, "absent.json"))),
                     (*base, "--ours-name", "official"), (*base, "--ours-name", " "), (*base, "--title", " ")):
            assert run(*argv) == 2, argv
    print("self-test passed")

def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # Markdown is UTF-8 whatever the console code page is
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ours", type=Path, help="profile_slowest.py --json report")
    parser.add_argument("--ref", type=Path, help="Arena reference JSON: checkers + per-case seconds")
    parser.add_argument("--ours-name", default="fast-lean-kernel", help="our name in the tables (default: fast-lean-kernel)")
    parser.add_argument("--title", default="Lean Kernel Arena PK Leaderboard", help="leaderboard title")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument("--strict", action="store_true", help="exit 1 unless every common case is PASS")
    parser.add_argument("--self-test", action="store_true", help="run built-in regression checks")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if args.ours is None or args.ref is None or not args.ours_name.strip() or not args.title.strip():
        parser.error("provide --ours and --ref; --ours-name and --title must not be empty")
    try:
        with open(args.ours, encoding="utf-8-sig") as fh:
            ours = load_ours(json.load(fh))
        with open(args.ref, encoding="utf-8-sig") as fh:
            checkers, ref = load_ref(json.load(fh), args.ours_name)
        report = compare(ours, args.ours_name, checkers, ref, args.title)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2) if args.json else markdown(report))
    return 1 if args.strict and not report["ok"] else 0

if __name__ == "__main__":
    sys.exit(main())
