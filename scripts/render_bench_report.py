#!/usr/bin/env python3
"""Render the JSON written by `run_arena_bench.py --out-json` as a GitHub Markdown
scoreboard: per-kernel pass / false-accept / crash counts, wall time, and speedup
against an official-kernel baseline.

Usage:
  python3 scripts/render_bench_report.py                                      # ./bench_results.json
  python3 scripts/render_bench_report.py ours.json other.json                 # compare runs
  python3 scripts/render_bench_report.py --official leck=official.json ours.json

Each RESULT is `[NAME=]JSON` (the name defaults to the file stem); `--official` takes
the same form (name defaults to `official`) and is both the baseline row and the
speedup denominator: official wall / run wall, shown only when both runs cover the
same number of tests (a `--quick` run is not comparable with a full one).

Exit status: 0 = rendered, 1 = a listed run has false accepts or crashes (same rule as
run_arena_bench.py), 2 = an input file is missing or malformed.
"""
import argparse, json, sys
from pathlib import Path

DEFAULT_RESULT = "bench_results.json"
FAILING = ("[P0 UNSOUND]", "[CRASH]")  # verdicts that make the exit status 1

def md(text) -> str:
    """Escape text for a Markdown table cell or code span (pipes, backticks, newlines)."""
    return str(text).replace("|", "\\|").replace("`", "'").replace("\n", " ")

def row(cells: list) -> str:
    """Join cells into one GitHub Markdown table row."""
    return "| " + " | ".join(str(c) for c in cells) + " |"

def split_arg(arg: str, default: str) -> tuple:
    """Split a `NAME=JSON` argument into (name, path); a bare path keeps `default` as its name."""
    name, sep, path = arg.partition("=")
    if not sep or (not Path(path).is_file() and Path(arg).is_file()):
        return default, arg  # also a path that merely contains `=`
    return name or default, path

def fold(statuses: dict) -> dict:
    """Fold one category's `status -> count` map; every `CRASH(rc)` collapses into `CRASH`."""
    out = {}
    for status, n in statuses.items():
        key = "CRASH" if status.startswith("CRASH") else status
        out[key] = out.get(key, 0) + int(n)
    return out

def load_run(arg: str, default: str) -> dict:
    """Read one bench result JSON; `bad` / `good` hold its folded `status -> count` maps."""
    name, path = split_arg(arg, default)
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return {"name": name, "path": path, "unsound": [str(p) for p in data["unsound"]],
                "wall": float(data["summary"]["total_wall_s"]), "tests": int(data["summary"]["total_tests"]),
                "bad": fold(data["summary"]["bad"]), "good": fold(data["summary"]["good"])}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        reason = f"missing key {e}" if isinstance(e, KeyError) else e
        print(f"error: cannot read bench result `{arg}`: {reason}", file=sys.stderr)
        sys.exit(2)

def ratio(counts: dict) -> str:
    """`passed/total` of one category, e.g. `98/98`."""
    return f"{counts.get('PASS', 0)}/{sum(counts.values())}"

def crash(run: dict) -> int:
    """Number of tests that crashed or timed out, in both categories."""
    return sum(c.get("CRASH", 0) + c.get("TIMEOUT", 0) for c in (run["bad"], run["good"]))

def verdict(run: dict) -> str:
    """Verdict of one run; false accepts come first, as in run_arena_bench.py's alerts."""
    if run["bad"].get("UNSOUND_FALSE_ACCEPT", 0):
        return "[P0 UNSOUND]"
    if crash(run):
        return "[CRASH]"
    if run["tests"] and all(c.get("PASS", 0) == sum(c.values()) for c in (run["bad"], run["good"])):
        return "[OK]"
    return "[NOT PASS]"

def speedup(run: dict, base: dict) -> str:
    """Baseline wall / run wall, or `-` when the two cover different test counts."""
    if run["tests"] != base["tests"] or run["wall"] <= 0:
        return "-"
    return f"{base['wall'] / run['wall']:.2f}x"

def render(runs: list, base) -> str:
    """Render the runs (baseline first) as a GitHub Markdown scoreboard."""
    headers = ["Kernel", "bad PASS", "bad false-accept", "good PASS", "good false-reject", "Declined",
               "Crash/Timeout", "Tests", "Wall (s)"]
    if base is not None:
        headers.append(f"Speedup vs {md(base['name'])}")
    headers.append("Verdict")
    out = ["## Arena Scoreboard", "", row(headers), row(["---"] + ["---:"] * (len(headers) - 2) + ["---"])]
    for r in runs:
        false_accept = r["bad"].get("UNSOUND_FALSE_ACCEPT", 0)
        cells = [md(r["name"]), ratio(r["bad"]), f"**{false_accept}**" if false_accept else "0", ratio(r["good"]),
                 r["good"].get("FALSE_REJECT", 0),
                 r["bad"].get("DECLINED", 0) + r["good"].get("DECLINED", 0), crash(r), r["tests"], f"{r['wall']:.3f}"]
        if base is not None:
            cells.append(speedup(r, base))
        out.append(row(cells + [verdict(r)]))
    out += ["", "### Sources", ""] + [f"- {md(r['name'])}: `{md(r['path'])}`" for r in runs]
    if any(r["unsound"] for r in runs):
        out += ["", "## False accepts (P0 soundness red line)", ""]
        out += [f"- {md(r['name'])}: `{md(p)}`" for r in runs for p in r["unsound"]]
    if base is not None:
        skipped = [r for r in runs if r["tests"] != base["tests"]]
        if skipped:
            out += ["", f"Speedup is `-` for runs covering a different number of tests than the baseline "
                        f"({base['tests']}): " + ", ".join(f"{md(r['name'])} ({r['tests']})" for r in skipped)]
    return "\n".join(out)

def main():
    ap = argparse.ArgumentParser(
        description="Render run_arena_bench.py --out-json results as a GitHub Markdown scoreboard "
                    "with the speedup against an official-kernel baseline.")
    ap.add_argument("result", nargs="*", default=[DEFAULT_RESULT], metavar="[NAME=]JSON",
                    help="bench result JSON, e.g. from run_arena_bench.py --out-json (default: bench_results.json)")
    ap.add_argument("--official", metavar="[NAME=]JSON",
                    help="baseline result of the official kernel: adds its row and a speedup column")
    args = ap.parse_args()
    base = load_run(args.official, "official") if args.official else None
    runs = ([base] if base else []) + [load_run(a, Path(a).stem) for a in args.result]
    print(render(runs, base))
    if any(verdict(r) in FAILING for r in runs):
        sys.exit(1)

if __name__ == "__main__":
    main()
