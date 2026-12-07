#!/usr/bin/env python3
"""Assemble Arena and optional benchmark reports into a Demo 2.0 release dashboard."""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


def require(condition, message):
    if not condition:
        raise ValueError(message)


def label(value):
    require(isinstance(value, str) and value.strip(), "expected non-empty text")
    return value.strip()


def number(value):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0, "invalid metric")
    return value


def rows(value):
    require(isinstance(value, list) and value and all(isinstance(r, dict) for r in value), "expected report rows")
    return value


def counts(value):
    require(isinstance(value, dict) and value and all(label(k) and type(n) is int and n >= 0
            for k, n in value.items()) and sum(value.values()) > 0, "invalid status counts")
    return value


def arena(data):
    s, paths = data["summary"], data["unsound"]
    require(isinstance(paths, list) and all(label(p) for p in paths), "invalid unsound list")
    result = {"total_wall_s": number(s["total_wall_s"])}
    for group in ("bad", "good"):
        statuses = counts(s[group])
        result[group] = {"passed": statuses.get("PASS", 0), "total": sum(statuses.values())}
    total = sum(result[g]["total"] for g in ("bad", "good"))
    if "total_tests" in s:
        require(type(s["total_tests"]) is int and s["total_tests"] == total, "inconsistent total_tests")
    passed = sum(result[g]["passed"] for g in ("bad", "good"))
    false = max(len(paths), s["bad"].get("UNSOUND_FALSE_ACCEPT", 0))
    return dict(result, total=total, passed=passed, false_accepts=false, ok=passed == total and not false)


def profile(data):
    latency = {k: number(number(data["latency_s"][k]) * 1000) for k in ("p50", "p90", "p99", "max")}
    cases = rows(data["cases"] if "cases" in data else data["top"])
    slow = [{"path": label(r["path"]), "ms": number(number(r["seconds"]) * 1000)} for r in cases]
    result = {"latency_ms": latency, "top": sorted(slow, key=lambda r: (-r["ms"], r["path"]))[:3]}
    if "status_counts" in data:
        statuses = counts(data["status_counts"])
        result["ok"] = statuses.get("PASS", 0) == sum(statuses.values())
    return result


def scaling(data):
    points = rows(data["rows"])
    for r in points:
        require(type(r["threads"]) is int and r["threads"] > 0, "invalid threads")
        number(r["speedup"])
        number(r["efficiency_pct"])
    best = max(points, key=lambda r: r["speedup"])
    return dict(module=label(data["module"]), max_threads=max(r["threads"] for r in points),
                best_threads=best["threads"], speedup=best["speedup"], efficiency_pct=best["efficiency_pct"])


def pk(data):
    total = data["total"]
    return dict(modules=len(rows(data["modules"])), speedup=number(total["speedup"]), mem_ratio=number(total["mem_ratio"]),
                ours_const_per_s=number(total["ours"]["const_per_s"]), leck_const_per_s=number(total["leck"]["const_per_s"]))


def leaderboard(data):
    summary = []
    for r in rows(data["summary"]):
        rate, speed = r["win_rate"], r["geomean_speedup"]
        require(rate is None or number(rate) <= 1, "invalid win rate")
        summary.append(dict(checker=label(r["checker"]), win_rate=rate, geomean_speedup=None if speed is None else number(speed)))
    return {"summary": summary}


def md(value):
    return re.sub(r"([\\|\[\]*_<>~&\x60])", r"\\\1", " ".join(value.split()))


def markdown(report):
    a = report["arena"]
    state = "✅ RELEASE READY" if report["ok"] else "🔴 BLOCKED"
    lines = [f"# {md(report['title'])}", "",
             f"**{state}** · commit {md(report['commit'])} · Arena 238 通过 {a['passed']}/{a['total']} · "
             f"误放行 {a['false_accepts']}（红线 0） · 总耗时 {a['total_wall_s']:g} s",
             "", "## 1. Arena 238 正确性与延迟", "",
             f"bad 拒收 {a['bad']['passed']}/{a['bad']['total']} · good 通过 {a['good']['passed']}/{a['good']['total']}"]
    if "profile" in report:
        p = report["profile"]
        lines += ["", " · ".join(f"{k.upper()} {v:.3f} ms" for k, v in p["latency_ms"].items()), "", "最慢用例", ""]
        lines.extend(f"- {md(r['path'])} · {r['ms']:.3f} ms" for r in p["top"])
    if "leaderboard" in report:
        lines += ["", "## 2. 全球检查器对照榜", "", "| 检查器 | 胜率 | 几何平均加速比 |", "| --- | ---: | ---: |"]
        for r in report["leaderboard"]["summary"]:
            rate = "—" if r["win_rate"] is None else f"{r['win_rate']:.1%}"
            speed = "—" if r["geomean_speedup"] is None else f"{r['geomean_speedup']:.2f}×"
            lines.append(f"| {md(r['checker'])} | {rate} | {speed} |")
    if "scaling" in report:
        s = report["scaling"]
        lines += ["", "## 3. 多核扩展性曲线摘要", "", f"{md(s['module'])} · 最高 {s['max_threads']} 线程 · "
                  f"最大加速 {s['speedup']:.2f}×（{s['best_threads']} 线程，效率 {s['efficiency_pct']:.1f}%）"]
    if "pk" in report:
        p = report["pk"]
        lines += ["", "## 4. vs 官方 leck 核验对比", "", f"{p['modules']} 个模块 · 总加速 {p['speedup']:.2f}× · "
                  f"总吞吐（本项目 / leck）{p['ours_const_per_s']:g} / {p['leck_const_per_s']:g} constants/s · "
                  f"内存比（本项目 / leck）{p['mem_ratio']:.2f}×"]
    return "\n".join(lines)


def self_test():
    reports = dict(arena={"summary": {"bad": {"PASS": 98}, "good": {"PASS": 140}, "total_wall_s": 2}, "unsound": []},
                   profile={"latency_s": dict.fromkeys(("p50", "p90", "p99", "max"), .1), "status_counts": {"PASS": 4},
                            "top": [{"path": str(i), "seconds": i / 1000} for i in range(4)]},
                   scaling={"module": "Init", "all_ok": True, "rows": [
                       {"threads": t, "speedup": s, "efficiency_pct": e} for t, s, e in [(4, 3, 75), (8, 2, 25)]]},
                   pk={"modules": [{"module": "Init"}], "total": {"ok": True, "speedup": 2, "mem_ratio": .5,
                       "ours": {"const_per_s": 6}, "leck": {"const_per_s": 3}}},
                   leaderboard={"ok": True, "summary": [{"checker": "ref", "win_rate": .5, "geomean_speedup": 2}]})
    with TemporaryDirectory() as tmp:
        def save(name, data):
            (Path(tmp) / name).write_text(json.dumps(data), encoding="utf-8-sig")
        def run(code, *args):
            proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), *args], cwd=tmp, capture_output=True)
            require(proc.returncode == code, f"{args}: expected {code}, got {proc.returncode}, {proc.stderr!r}")
            return proc.stdout.decode("utf-8")
        for name, data in reports.items():
            save(name, data)
        base = ["--arena", "arena"]
        full = [arg for name in reports for arg in ("--" + name, name)]
        assert "238/238" in run(0, *base)
        assert "✅ RELEASE READY" in run(0, *full, "--strict")
        result = json.loads(run(0, *full, "--json"))
        assert result["profile"]["top"][0]["ms"] == 3 and len(result["profile"]["top"]) == 3
        assert result["scaling"]["efficiency_pct"] == 75 and result["scaling"]["max_threads"] == 8
        save("scaling", dict(reports["scaling"], all_ok=False))
        assert "🔴 BLOCKED" in run(1, *full, "--strict")
        save("arena", dict(reports["arena"], unsound=["bad/example"]))
        assert json.loads(run(1, *base, "--json", "--strict"))["arena"]["false_accepts"] == 1
        run(0, *base)
        (Path(tmp) / "broken").write_text("{", encoding="utf-8")
        for args in ([], ["--arena", "missing"], ["--arena", "broken"], [*base, "--title", " "], [*base, "--commit", ""]):
            run(2, *args)
        for name, field in (("arena", "unsound"), ("profile", "latency_s"), ("pk", "total"),
                            ("scaling", "all_ok"), ("leaderboard", "summary")):
            save("invalid", dict(reports[name], **{field: None}))
            run(2, *base, "--" + name, "invalid")
    print("self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    readers = dict(arena=arena, profile=profile, scaling=scaling, pk=pk, leaderboard=leaderboard)
    for name in readers:
        parser.add_argument("--" + name, type=Path, metavar=name.upper() + ".json")
    parser.add_argument("--title", default="Demo 2.0 + M4 终极全景战报")
    parser.add_argument("--commit", default="未指定")
    for flag in ("json", "strict", "self-test"):
        parser.add_argument("--" + flag, action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    try:
        require(args.arena, "--arena is required")
        report = dict(title=label(args.title), commit=label(args.commit), ok=True)
        for name, reader in readers.items():
            path = getattr(args, name)
            if path is None:
                continue
            data = json.loads(path.resolve().read_text(encoding="utf-8-sig"), parse_constant=number)
            section = reader(data)
            flags = [obj["ok"] for obj in (section, data, data.get("total", {})) if "ok" in obj]
            if name == "scaling" and "all_ok" in data:
                flags.append(data["all_ok"])
            require(flags and all(type(f) is bool for f in flags), f"invalid {name} status")
            section["ok"] = all(flags)
            report[name] = section
            report["ok"] &= section["ok"]
        print(json.dumps(report, ensure_ascii=False, indent=2) if args.json else markdown(report))
    except (ValueError, KeyError, TypeError, OSError, OverflowError, RecursionError) as exc:
        parser.error(str(exc))
    return int(args.strict and not report["ok"])

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
