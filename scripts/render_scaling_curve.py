#!/usr/bin/env python3
"""Multi-core scaling curve: speedup, parallel efficiency and an estimated Amdahl serial fraction.
Usage: python3 scripts/render_scaling_curve.py [--title TITLE] [--metric wall|check] [--json] [--strict] FILE [FILE ...]
       python3 scripts/render_scaling_curve.py --self-test

Each FILE is what `fast-lean-kernel --olean ... --threads N --json` writes: {"kernel": "...", "runs": [{"module":
"Init", "threads": 8, "wall_s": 1.23, "ok": true}, ...]}; `check_s`, `load_s`, `peak_rss_mib` and `constants` are
optional (absent, null or 0 = not measured). Runs are sorted by `threads`; the baseline T_min is the smallest one
whose selected metric (`wall_s`, or `check_s` with `--metric check`) has a reading: Speedup S = t_base / t_T,
Efficiency = 100 * S / (T / T_min), serial fraction (1 / S - 1 / T) / (1 - 1 / T) only when T_min is 1 and T > 1.
A run with ok == false may have no reading (metric null or absent): it is kept, shown as n/a with an empty bar and
never scored; without any reading the input is invalid. Exit status: 0 = rendered, 1 = `--strict` and some run
has ok == false, 2 = invalid arguments or input.
"""
import argparse, contextlib, io, json, math, pathlib, sys, tempfile

BAR_WIDTH, FAIL = 16, "\N{LARGE RED CIRCLE} FAIL"

def row(cells: list) -> str:
    """One GitHub Markdown table row; each cell is made safe (no pipes, backticks or line breaks)."""
    return "| " + " | ".join(str(c).replace("|", "\\|").replace("`", "'").replace("\n", " ") for c in cells) + " |"

def number(value, what: str, zero_ok: bool = False) -> float:
    """A finite number, never a bool or a string; positive unless `zero_ok`; raises ValueError otherwise."""
    if type(value) not in (int, float) or not 0 <= value < math.inf or (value == 0 and not zero_ok):
        raise ValueError(f"{what} must be a finite {'non-negative' if zero_ok else 'positive'} number")
    return float(value)

def load(path: str, metric: str) -> list:
    """Read one report into run records; raises ValueError when it is unreadable or malformed."""
    try:
        data = json.loads(pathlib.Path(path).resolve().read_text(encoding="utf-8-sig"))
        form = isinstance(data, dict) and isinstance(data.get("runs"), list) and isinstance(data.get("kernel", ""), str)
        if not form: raise ValueError("expected an object with a string 'kernel' and a list 'runs'")
        out = []
        for i, run in enumerate(data["runs"]):
            where = f"runs[{i}]"
            if not isinstance(run, dict) or not isinstance(run.get("module"), str) or not run["module"].strip():
                raise ValueError(f"{where} needs a non-empty string 'module'")
            threads, consts, ok = run.get("threads"), run.get("constants"), run.get("ok")
            if type(threads) is not int or threads < 1 or not math.isfinite(threads): raise ValueError(f"{where} needs a positive integer 'threads'")
            if not isinstance(ok, bool): raise ValueError(f"{where} needs a boolean 'ok'")
            if consts is not None and (type(consts) is not int or consts < 0 or not math.isfinite(consts)):
                raise ValueError(f"{where} needs a non-negative integer 'constants'")
            rec = {"source": path, "kernel": data.get("kernel", ""), "module": run["module"], "threads": threads,
                   "ok": ok, "constants": consts}
            for key in (metric, "check_s", "load_s", "peak_rss_mib"):  # the metric may be null, but only in a failed run
                value = run.get(key)
                rec[key] = number(value, f"{where} {key}", key != metric) if value is not None or (key == metric and ok) else None
            out.append(rec)
        return out
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as e:
        raise ValueError(f"cannot read `{path}`: {e}") from e

def curve(runs: list, metric: str) -> dict:
    """Sort the runs by thread count and score each one against the smallest one with a reading, the baseline T_min."""
    runs = sorted(runs, key=lambda r: r["threads"])
    if not any(r[metric] is not None for r in runs): raise ValueError(f"no run has a finite positive {metric}")
    t_min, base = next((r["threads"], r[metric]) for r in runs if r[metric] is not None)
    rows = []
    for r in runs:
        t, m = r["threads"], r[metric]
        s = base / m if m is not None else None
        rows.append({**r, "speedup": s, "efficiency_pct": 100.0 * s / (t / t_min) if s else None,
                     "serial_frac": (1 / s - 1 / t) / (1 - 1 / t) if s and t_min == 1 and t > 1 else None,
                     "throughput": r["constants"] / m if s and r["constants"] is not None else None})
    top = max((r for r in rows if r["speedup"]), key=lambda r: r["speedup"])
    for r in rows:  # the fastest run gets the full bar; every other one is scaled to it; no reading, no bar
        r["bar"] = "#" * max(1, int(BAR_WIDTH * r["speedup"] / top["speedup"] + 0.5)) if r["speedup"] else ""
    kernel = " / ".join(sorted({r.get("kernel") for r in rows if r.get("kernel")}))
    failed = [r["threads"] for r in rows if not r["ok"]]
    return {"module": runs[0]["module"], "kernel": kernel, "metric": metric, "base_threads": t_min, "rows": rows,
            "max_speedup": top["speedup"], "max_speedup_threads": top["threads"], "failed_threads": failed,
            "peak_efficiency_pct": max(r["efficiency_pct"] for r in rows if r["speedup"]), "all_ok": not failed}

def render(report: dict, title: str) -> str:
    """The curve as GitHub Markdown: heading, a summary line, the table, and a warning when a run failed."""
    rows, failed = report["rows"], report["failed_threads"]
    state = "all runs ok." if report["all_ok"] else f"{len(failed)} failed (threads {', '.join(map(str, failed))})."
    out = [f"## {title}", "",
           f"Module {report['module']}; baseline {report['base_threads']} thread(s); metric {report['metric']}; "
           f"max speedup {report['max_speedup']:.2f}x at {report['max_speedup_threads']} thread(s); "
           f"peak efficiency {report['peak_efficiency_pct']:.2f}%; {state}",
           "", "| Threads | Time (s) | Speedup | Efficiency | Est. Serial | Peak RSS (MiB) | Bar | Status |",
           "| ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |"]
    for r in rows:
        rss = "n/a" if not r["peak_rss_mib"] else f"{r['peak_rss_mib']:.1f}"  # null or 0: no reading
        scored = [f"{r[report['metric']]:.3f}", f"{r['speedup']:.2f}x", f"{r['efficiency_pct']:.2f}%",
                  "n/a" if r["serial_frac"] is None else f"{r['serial_frac']:.2%}"] if r[report["metric"]] is not None else ["n/a"] * 4
        out.append(row([str(r["threads"]) + (" (baseline)" if r["threads"] == report["base_threads"] else ""),
                        *scored, rss, r["bar"], "ok" if r["ok"] else FAIL]))
    if failed: out += ["", f"> {FAIL}: {len(failed)} of {len(rows)} runs reported `ok == false` (--strict: exit 1)."]
    return "\n".join(out)

def self_test():
    def run(threads, wall, module="Init", **extra) -> dict:  # one record, as load() shapes it
        return {"module": module, "threads": threads, "wall_s": wall, "ok": True, "check_s": None, "load_s": None,
                "peak_rss_mib": None, "constants": None, **extra}
    # Amdahl's law with a 10% serial part, T(p) = 0.1 + 0.9 / p, at 1/2/4/8/16/32 threads (order shuffled):
    # speedup = 1 / (0.1 + 0.9 / p), efficiency = 100 * speedup / p, and every serial estimate gives back 0.1.
    times = {p: 0.1 + 0.9 / p for p in (1, 2, 4, 8, 16, 32)}
    by = {r["threads"]: r for r in curve([run(p, times[p]) for p in (8, 1, 32, 2, 16, 4)], "wall_s")["rows"]}
    assert list(by) == [1, 2, 4, 8, 16, 32] and by[1]["efficiency_pct"] == 100.0 and by[1]["serial_frac"] is None
    assert abs(by[32]["speedup"] - 1 / (0.1 + 0.9 / 32)) < 1e-12 and by[32]["bar"] == "#" * 16
    assert all(abs(by[p]["serial_frac"] - 0.1) < 1e-12 and abs(by[p]["efficiency_pct"] - 100 * by[p]["speedup"] / p) < 1e-12 for p in by if p > 1)
    # Superlinear scaling (cache effects): the efficiency above 100% and the negative serial fraction are kept.
    fast = curve([run(1, 1.0), run(4, 0.1)], "wall_s")["rows"][1]
    assert fast["speedup"] == 10.0 and fast["efficiency_pct"] == 250.0 and abs(fast["serial_frac"] + 0.2) < 1e-12
    # Without a 1-thread baseline there is no serial estimate; speedup and efficiency are relative to the 2-thread run.
    rep = curve([run(p, 8.0 / p) for p in (8, 2, 4)], "wall_s")
    assert rep["base_threads"] == 2 and [r["speedup"] for r in rep["rows"]] == [1.0, 2.0, 4.0]
    assert all(r["efficiency_pct"] == 100.0 and r["serial_frac"] is None for r in rep["rows"])
    # Optional fields: throughput only with constants, and no peak RSS without it.
    a, b = curve([run(1, 2.0, constants=100), run(2, 1.0, check_s=0.5)], "wall_s")["rows"]
    assert (a["throughput"], a["peak_rss_mib"], b["throughput"], b["check_s"]) == (50.0, None, None, 0.5)
    utf8 = lambda out: out.flush() or out.buffer.getvalue().decode("utf-8")  # main() switched the stream to UTF-8
    def cli(*argv) -> tuple:  # (exit status, output) of main() run in-process behind a cp936 console
        sys.argv, out = ["render_scaling_curve.py", *argv], io.TextIOWrapper(io.BytesIO(), encoding="cp936")
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            try: return main(), utf8(out)
            except SystemExit as e: return e.code, utf8(out)  # argparse: no FILE, an unknown --metric, --help
    with tempfile.TemporaryDirectory() as tmp:
        def dump(text) -> str:  # write raw text to a new file in the temporary folder, return its path
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".json", delete=False, dir=tmp) as f:
                f.write(text)
            return f.name
        save = lambda *records: [dump(json.dumps({"kernel": "fast-lean-kernel", "runs": records}))]
        assert cli("--help")[0] == 0 and "usage:" in cli("--help")[1]
        full = [run(p, times[p], check_s=times[p] / 2, constants=1000 * p, peak_rss_mib=100.0 + p) for p in (1, 2, 4)]
        good = [save(r)[0] for r in full]
        first = "| 1 (baseline) | 1.000 | 1.00x | 100.00% | n/a | 101.0 | ##### | ok |"
        for files in (good, save(*full)):  # one file per thread count, or every level in one file
            code, text = cli(*files, "--json")
            parsed = json.loads(text)
            assert code == parsed["exit_code"] == 0 and [r["threads"] for r in parsed["rows"]] == [1, 2, 4]
            assert abs(parsed["rows"][2]["throughput"] - 4000 / times[4]) < 1e-9 and "Scaling curve" in parsed["title"]
            text = cli(*files, "--title", "Demo")[1]
            assert "## Demo" in text and first in text and FAIL not in text
            assert "| 4 | 0.325 | 3.08x | 76.92% | 10.00% | 104.0 | ################ | ok |" in text
            text = cli(*files, "--metric", "check")[1]
            assert "metric check_s" in text and first.replace("| 1.000 |", "| 0.500 |") in text
        code, text = cli(save(run(1, 2.0, check_s=0, load_s=0, peak_rss_mib=0), run(2, 1.0))[0])  # zero readings
        assert code == 0 and "| 2 | 1.000 | 2.00x | 100.00% | 0.00% | n/a | ################ | ok |" in text
        failed = save(run(4, times[4], ok=False))[0]
        out = [cli(good[0], good[1], failed, *e, *s) for e in ([], ["--json"]) for s in ([], ["--strict"])]
        assert [code for code, _ in out] == [0, 1, 0, 1] and cli(*good, "--strict")[0] == 0
        assert out[0][1].count(FAIL) == 2 and "1 failed (threads 4)." in out[0][1]
        # bench_multi_threads.py style: a failed tier with no reading is kept (n/a, empty bar, never the baseline) and fails only --strict
        tier = save(run(1, None, ok=False), run(2, 1.0, constants=200), run(4, 0.5, ok=False, constants=400))
        assert [cli(*tier, *flag)[0] for flag in ([], ["--json"], ["--strict"])] == [0, 0, 1]
        assert "| 1 | n/a | n/a | n/a | n/a | n/a |  | " + FAIL + " |" in cli(*tier)[1] and "2 failed (threads 1, 4)." in cli(*tier)[1]
        rep = json.loads(cli(*tier, "--json")[1])
        assert (rep["base_threads"], rep["failed_threads"], rep["all_ok"], rep["exit_code"], rep["max_speedup"], rep["peak_efficiency_pct"]) == (2, [1, 4], False, 0, 2.0, 100.0)
        assert all(rep["rows"][0][k] is None for k in ("wall_s", "speedup", "efficiency_pct", "serial_frac", "throughput")) and rep["rows"][0]["bar"] == ""
        base, bad = run(1, 1.0), [[], ["--metric", "fast", good[0]], [tmp + "/absent.json"], [tmp]]
        bad += [[dump('{"kernel": "k", "runs": [')], [dump('{"kernel": "k"}')], [dump('{"kernel": "k", "runs": []}')], save({**base, "module": ""}),
                save(base, run(2, 1.0, module="Std")), [good[0], save(run(8, 1.0, module="Std"))[0]], save(base, run(1, 2.0)), [good[0], save(base)[0]],
                [*save(base), "--metric", "check"],  # check_s null here, absent altogether in the next case
                [dump('{"runs":[{"module":"Init","threads":1,"wall_s":1.0,"ok":true}]}'), "--metric", "check"],
                [*save(run(1, 2.0, check_s=0), run(2, 1.0, check_s=0.5)), "--metric", "check"]]  # 0 is not positive
        bad += [save(run(1, value, ok=False)) for value in (-1.0, 0, "bad", True, float("nan"), float("inf"))]  # a failed run needs a valid reading
        bad += [save(run(1, None, ok=False), run(2, None, ok=False)), save(run(1, None))]  # no reading anywhere; ok with no reading
        for key, values in (("threads", (0, 1.5, "2", True, None)),
                            ("wall_s", (0, -1.0, float("nan"), float("inf"), True, None)), ("ok", ("yes", 1, None)),
                            ("constants", (-1, 1.5, True)), ("peak_rss_mib", (-1, float("nan"))), ("load_s", (-1,)), ("check_s", (-1,))):
            bad += [save({**base, key: value}) for value in values]
        codes = [cli(*argv)[0] for argv in bad]
        assert codes == [2] * len(bad), [argv for argv, code in zip(bad, codes) if code != 2]
    print("self-test passed")

def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-core scaling curve: speedup, efficiency and Amdahl serial fraction")
    ap.add_argument("files", nargs="*", metavar="FILE", help="fast-lean-kernel --threads N --json report")
    ap.add_argument("--title", metavar="TITLE", help="heading of the Markdown output (default: the module name)")
    ap.add_argument("--metric", choices=("wall", "check"), default="wall", help="time to scale: wall_s or check_s")
    ap.add_argument("--json", action="store_true", help="print JSON instead of the Markdown table")
    ap.add_argument("--strict", action="store_true", help="exit 1 if any run has ok == false")
    ap.add_argument("--self-test", action="store_true", help="run built-in checks")
    args = ap.parse_args()
    if args.self_test:
        return self_test() or 0
    try:
        runs = [rec for path in args.files for rec in load(str(path), args.metric + "_s")]
        if not runs: raise ValueError("no run records found" + ("" if args.files else " (no FILE given)"))
        if len({rec["module"] for rec in runs}) > 1: raise ValueError("mixed modules: " + " and ".join(sorted({repr(r["module"]) for r in runs})))
        origins = {t: [r.get("source", "?") for r in runs if r["threads"] == t] for t in {r["threads"] for r in runs}}
        if any(len(f) > 1 for f in origins.values()):
            raise ValueError("repeated threads: " + "; ".join(f"{t} in {' and '.join(f)}" for t, f in origins.items() if len(f) > 1))
        report = curve(runs, args.metric + "_s")
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    title = args.title or "Scaling curve: " + report["module"] + (f" ({report['kernel']})" if report["kernel"] else "")
    code = int(args.strict and not report["all_ok"])
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # UTF-8 output
    print(json.dumps({**report, "title": title, "exit_code": code}, indent=2) if args.json else render(report, title))
    return code

if __name__ == "__main__":
    sys.exit(main())
