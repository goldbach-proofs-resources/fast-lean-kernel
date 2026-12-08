#!/usr/bin/env python3
"""Render and gate-check eager vs lazy olean proof-reclamation RSS baselines."""

from __future__ import annotations

import argparse, json, math, sys, tempfile
from pathlib import Path
from typing import Any

DEFAULT_INPUT = "bench_data/baselines/m5_cp08_olean_lazy_rss.json"


def require_finite(val: Any, name: str, positive: bool = False) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"non-finite or invalid number for {name}: {val!r}")
    num = float(val)
    if positive and num <= 0:
        raise ValueError(f"{name} must be > 0, got {num}")
    if not positive and num < 0:
        raise ValueError(f"{name} must be >= 0, got {num}")
    return num


def reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant not allowed: {token}")


def evaluate(data: dict[str, Any], args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    if not isinstance(data, dict) or not isinstance(data.get("closures"), list) or not data["closures"]:
        raise ValueError("input JSON must contain a non-empty 'closures' list")
    unsound = data.get("unsound", [])
    if not isinstance(unsound, list):
        raise ValueError("'unsound' must be a list")
    if args.min_rss_drop_pct is not None and not math.isfinite(args.min_rss_drop_pct):
        raise ValueError("invalid --min-rss-drop-pct")
    if args.max_peak_rss_gib is not None and (not math.isfinite(args.max_peak_rss_gib) or args.max_peak_rss_gib <= 0):
        raise ValueError("invalid --max-peak-rss-gib")
    max_mib = args.max_peak_rss_gib * 1024.0 if args.max_peak_rss_gib is not None else None
    failures: list[str] = [f"unsound_non_empty({len(unsound)})"] if unsound else []
    rows: list[dict[str, Any]] = []
    for item in data["closures"]:
        if not isinstance(item, dict) or not item.get("module"):
            raise ValueError("each closure must be an object with 'module'")
        mod = str(item["module"])
        eager_rss = require_finite(item.get("eager_peak_rss_mib"), f"{mod}.eager_peak_rss_mib", positive=True)
        lazy_rss = require_finite(item.get("lazy_peak_rss_mib"), f"{mod}.lazy_peak_rss_mib")
        eager_exprs = require_finite(item.get("eager_retained_exprs"), f"{mod}.eager_retained_exprs", positive=True)
        lazy_exprs = require_finite(item.get("lazy_retained_exprs"), f"{mod}.lazy_retained_exprs")
        drop_pct = round((1.0 - lazy_rss / eager_rss) * 100.0, 2)
        retention = round(lazy_exprs / eager_exprs, 4)
        check = str(item.get("post_strip_kernel_check", "UNKNOWN"))
        row_fail: list[str] = []
        if args.min_rss_drop_pct is not None and drop_pct < args.min_rss_drop_pct:
            row_fail.append(f"drop={drop_pct}%<{args.min_rss_drop_pct}%")
        if max_mib is not None and lazy_rss > max_mib:
            row_fail.append(f"lazy_rss={lazy_rss}MiB>{max_mib:.1f}MiB")
        if args.require_accepted and check != "ACCEPTED":
            row_fail.append(f"check={check}!=ACCEPTED")
        failures.extend(f"{mod}:{f}" for f in row_fail)
        rows.append({
            "module": mod, "modules": item.get("modules"), "decls": item.get("decls"), "waves": item.get("waves"),
            "eager_peak_rss_mib": eager_rss, "lazy_peak_rss_mib": lazy_rss,
            "computed_rss_drop_pct": drop_pct, "expr_retention_ratio": retention,
            "lazy_reclaimed_exprs": item.get("lazy_reclaimed_exprs"), "post_strip_kernel_check": check,
            "gate_pass": not row_fail and not unsound,
        })
    report = {
        "milestone": data.get("milestone"), "commit": data.get("commit"),
        "wave_budget_mib": data.get("wave_budget_mib"), "unsound": unsound,
        "gate_pass": not failures, "gate_failures": failures, "closures": rows,
    }
    return (0 if not failures else 1), report


def render_markdown(rep: dict[str, Any]) -> str:
    lines = [
        f"# Lazy RSS Report ({rep.get('milestone') or 'unknown'} @ {rep.get('commit') or 'unknown'})",
        "",
        f"- Wave budget: `{rep.get('wave_budget_mib')}` MiB | Unsound: `{len(rep['unsound'])}` | Gate: **{'PASS' if rep['gate_pass'] else 'FAIL'}**",
        "",
        "| Module | Decls | Waves | Eager RSS (MiB) | Lazy RSS (MiB) | Computed Drop (%) | Expr Retention | Kernel Check | Gate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for r in rep["closures"]:
        lines.append(
            f"| {r['module']} | {r['decls']} | {r['waves']} | {r['eager_peak_rss_mib']:.1f} | {r['lazy_peak_rss_mib']:.1f} | {r['computed_rss_drop_pct']:.2f}% | {r['expr_retention_ratio']:.4f} | {r['post_strip_kernel_check']} | {'PASS' if r['gate_pass'] else 'FAIL'} |"
        )
    if rep["gate_failures"]:
        lines.extend(["", f"Failures: {', '.join(rep['gate_failures'])}"])
    return "\n".join(lines) + "\n"


def self_test() -> int:
    sample = {
        "milestone": "test", "commit": "abc1234", "wave_budget_mib": 24, "unsound": [],
        "closures": [{"module": "Init", "modules": 10, "decls": 100, "waves": 2, "eager_retained_exprs": 1000, "lazy_retained_exprs": 200, "lazy_peak_exprs": 300, "lazy_reclaimed_exprs": 800, "eager_peak_rss_mib": 500.0, "lazy_peak_rss_mib": 200.0, "post_strip_kernel_check": "ACCEPTED"}],
    }
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        ok_p, bad_p, nan_p, out_md, out_js = root / "ok.json", root / "unsound.json", root / "nan.json", root / "r.md", root / "r.json"
        ok_p.write_text(json.dumps(sample), encoding="utf-8")
        assert main(["--input", str(ok_p), "--min-rss-drop-pct", "50", "--max-peak-rss-gib", "2.5", "--require-accepted", "-o", str(out_md)]) == 0
        assert "| Init |" in out_md.read_text(encoding="utf-8")
        assert main(["--input", str(ok_p), "--min-rss-drop-pct", "70", "--json", "-o", str(out_js)]) == 1
        assert json.loads(out_js.read_text(encoding="utf-8"))["closures"][0]["computed_rss_drop_pct"] == 60.0
        bad_p.write_text(json.dumps({**sample, "unsound": ["bad_thm"]}), encoding="utf-8")
        assert main(["--input", str(bad_p)]) == 1
        nan_p.write_text('{"closures":[{"module":"X","eager_peak_rss_mib":NaN,"lazy_peak_rss_mib":1,"eager_retained_exprs":1,"lazy_retained_exprs":1}]}', encoding="utf-8")
        assert main(["--input", str(nan_p)]) == 2
        assert main(["--input", str(root / "missing.json")]) == 2
        repo_baseline = Path(__file__).resolve().parent.parent / DEFAULT_INPUT
        if repo_baseline.is_file():
            assert main(["--input", str(repo_baseline), "--min-rss-drop-pct", "45", "--max-peak-rss-gib", "2.5", "--require-accepted", "--json", "-o", str(root / "lazy_rss_self_test.json")]) == 0
    print("render_lazy_rss_report self-test OK")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render and gate-check lazy olean RSS report.")
    p.add_argument("--input", default=DEFAULT_INPUT, help=f"Input baseline JSON (default: {DEFAULT_INPUT})")
    p.add_argument("--min-rss-drop-pct", type=float, default=None, help="Minimum required RSS drop percentage")
    p.add_argument("--max-peak-rss-gib", type=float, default=None, help="Maximum allowed lazy peak RSS in GiB")
    p.add_argument("--require-accepted", action="store_true", help="Require post_strip_kernel_check == ACCEPTED")
    p.add_argument("--json", action="store_true", help="Output JSON instead of Markdown")
    p.add_argument("-o", "--output", default=None, help="Write report to file")
    p.add_argument("--self-test", action="store_true", help="Run built-in offline self-test")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return self_test()
    path = Path(args.input)
    if not path.is_file():
        print(f"error: input file not found: {args.input}", file=sys.stderr)
        return 2
    try:
        data = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_json_constant)
        code, report = evaluate(data, args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    text = (json.dumps(report, indent=2) + "\n") if args.json else render_markdown(report)
    Path(args.output).write_text(text, encoding="utf-8") if args.output else sys.stdout.write(text)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
