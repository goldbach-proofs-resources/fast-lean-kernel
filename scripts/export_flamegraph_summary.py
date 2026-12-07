#!/usr/bin/env python3
"""Summarize perf report --stdio hotspots and optional perf stat counters."""
import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

PCT = r"(\d+(?:\.\d+)?)%"
ROW = re.compile(rf"^\s*{PCT}\s+(?:{PCT}\s+)?\S+\s+(.+?)\s+\[[^\]]+\]\s+(.+?)\s*$")
COUNTER = re.compile(r"^\s*([\d,]+(?:\.\d+)?)\s+(seconds time elapsed|[\w-]+)(?::[\w]+)?(?=\s|$)")


def read(path):
    return Path(path).resolve().read_text(encoding="utf-8", errors="replace")


def hotspots(text, minimum, dso, limit):
    rows = []
    parsed = False
    for line in text.splitlines():
        match = ROW.fullmatch(line)
        if not match:
            continue
        first, second, module, symbol = match.groups()
        own = float(second or first)
        children = float(first) if second is not None else None
        if own > 100 or (children is not None and children > 100):
            continue
        parsed = True
        if own >= minimum and (dso is None or dso == module):
            rows.append(dict(self_pct=own, children_pct=children, dso=module, symbol=symbol))
    if not parsed:
        raise ValueError("no valid perf report rows")
    rows.sort(key=lambda row: (-row["self_pct"], row["symbol"]))
    return rows[:limit]


def counters(text):
    values = {}
    for line in text.splitlines():
        match = COUNTER.match(line)
        if match:
            value, event = match.groups()
            if event == "seconds time elapsed":
                values[event] = float(value.replace(",", ""))
            elif "." not in value:
                values[event] = values.get(event, 0) + int(value.replace(",", ""))

    def ratio(num, den, scale):
        if num in values and values.get(den):
            return values[num] / values[den] * scale
        return None

    return dict(cycles=values.get("cycles"), instructions=values.get("instructions"),
                ipc=ratio("instructions", "cycles", 1),
                cache_miss_pct=ratio("cache-misses", "cache-references", 100),
                branch_miss_pct=ratio("branch-misses", "branches", 100),
                l1_miss_pct=ratio("L1-dcache-load-misses", "L1-dcache-loads", 100),
                llc_miss_pct=ratio("LLC-load-misses", "LLC-loads", 100),
                elapsed_s=values.get("seconds time elapsed"))


def number(value):
    return "—" if value is None else f"{value:.2f}"


def cell(text):
    if len(text) > 160:
        text = text[:159] + "…"
    return text.replace("\\", "\\\\").replace("|", r"\|")


def markdown(data):
    lines = ["## perf hotspots", ""]
    if data["stat"] is not None:
        stat = data["stat"]
        labels = [("IPC", "ipc"), ("cache misses (%)", "cache_miss_pct"),
                  ("branch misses (%)", "branch_miss_pct"), ("L1 misses (%)", "l1_miss_pct"),
                  ("LLC misses (%)", "llc_miss_pct"), ("elapsed (s)", "elapsed_s")]
        lines.extend([" · ".join(f"{label} {number(stat[key])}" for label, key in labels), ""])
    lines.extend(["| # | Self % | Children % | DSO | Symbol |", "|---:|---:|---:|---|---|"])
    for i, row in enumerate(data["top"], 1):
        lines.append(f"| {i} | {number(row['self_pct'])} | {number(row['children_pct'])} "
                     f"| {cell(row['dso'])} | {cell(row['symbol'])} |")
    return "\n".join(lines)


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        report, stat, empty = [Path(tmp) / name for name in ("report", "stat", "empty")]
        report.write_text("# header\n18.42% cmd app [.] z|symbol\n42.10% 18.42% cmd app [.] a\n"
                          "10.0% cmd lib.so [k] other\n0.1% cmd app [.] cold\n", encoding="utf-8")
        stat.write_text(" 1,000 cycles\n 2,500 instructions # 2.50 insn per cycle\n"
                        "100 cache-references\n5 cache-misses\n20 branches\n2 branch-misses\n"
                        "0.125 seconds time elapsed\n", encoding="utf-8")
        empty.write_text("# no events\n", encoding="utf-8")

        def run(*args, expected=0):
            result = subprocess.run([sys.executable, __file__, *map(str, args)],
                                    capture_output=True, encoding="utf-8", check=False)
            assert result.returncode == expected, (args, result.stderr)
            return result.stdout

        args = ["--report", report]
        data = json.loads(run(*args, "--only-dso", "app", "--stat", stat, "--json"))
        assert [r["symbol"] for r in data["top"]] == ["a", "z|symbol"]
        assert [r["children_pct"] for r in data["top"]] == [42.1, None]
        assert data["total_captured_pct"] == 36.84
        assert [data["stat"][k] for k in ("ipc", "cache_miss_pct", "branch_miss_pct",
                                           "elapsed_s")] == [2.5, 5, 10, 0.125]
        assert "z\\|symbol" in run(*args)
        assert len(json.loads(run(*args, "--top", 1, "--json"))["top"]) == 1
        assert json.loads(run(*args, "--min-pct", 99, "--json"))["top"] == []
        assert counters("0 cycles\n10 instructions")["ipc"] is None
        assert counters("200 LLC-loads\n20 LLC-load-misses")["llc_miss_pct"] == 10
        missing = Path(tmp) / "missing"
        for bad in ([], ["--report", missing], ["--report", empty], ["--report", tmp],
                    [*args, "--top", 0], [*args, "--top", "x"], [*args, "--min-pct", -1],
                    [*args, "--min-pct", "nan"], [*args, "--min-pct", "inf"],
                    [*args, "--stat", missing]):
            run(*bad, expected=2)
    print("self-test passed")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", help="perf report --stdio text")
    parser.add_argument("--stat", help="optional perf stat text")
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--min-pct", type=float, default=0.5)
    parser.add_argument("--only-dso", help="keep only this DSO")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.report or args.top < 1 or not math.isfinite(args.min_pct) or args.min_pct < 0:
        parser.error("supply --report, a positive --top and a finite nonnegative --min-pct")
    try:
        rows = hotspots(read(args.report), args.min_pct, args.only_dso, args.top)
        data = dict(top=rows, total_captured_pct=math.fsum(r["self_pct"] for r in rows),
                    stat=counters(read(args.stat)) if args.stat else None)
        print(json.dumps(data, ensure_ascii=False, allow_nan=False) if args.json else markdown(data))
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
