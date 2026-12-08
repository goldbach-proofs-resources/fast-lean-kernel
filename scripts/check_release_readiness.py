#!/usr/bin/env python3
"""Aggregate lean-kernel-arena release readiness gates into a GO/NO-GO report."""

from __future__ import annotations

import argparse, contextlib, io, json, math, re, sys, tempfile
from pathlib import Path
from typing import Any

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
FORBIDDEN_DEP_RE = re.compile(r"(?m)^\s*serde(?:_json)?\s*=")


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda t: (_ for _ in ()).throw(ValueError(f"non-finite JSON: {t}")))
    if not isinstance(data, dict):
        raise ValueError(f"expected JSON object in {path}")
    return data


def pos_finite(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val) and val > 0


def parse_yaml_scalars(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        if not line or line[0].isspace() or line.lstrip().startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        out[k.strip()] = v.strip()
    return out


def check_all(args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    root = Path(args.repo_root)
    cargo_path = root / "Cargo.toml"
    yaml_path = Path(args.yaml) if Path(args.yaml).is_absolute() or Path(args.yaml).is_file() else (root / args.yaml)
    if not cargo_path.is_file():
        raise FileNotFoundError(f"Cargo.toml not found: {cargo_path}")
    if not yaml_path.is_file():
        raise FileNotFoundError(f"YAML file not found: {yaml_path}")
    arena = load_json(Path(args.arena))
    profile = load_json(Path(args.profile)) if args.profile else None
    lazy_rss = load_json(Path(args.lazy_rss)) if args.lazy_rss else None
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, evidence: str) -> None:
        checks.append({"name": name, "status": "PASS" if ok else "FAIL", "evidence": evidence})

    summary = arena.get("summary") or {}
    bad = summary.get("bad") or {}
    good = summary.get("good") or {}
    unsound = arena.get("unsound")
    bad_pass, bad_unsound = bad.get("PASS"), bad.get("UNSOUND_FALSE_ACCEPT", 0)
    add("soundness_bad98", bad_pass == 98 and bad_unsound == 0 and isinstance(unsound, list) and len(unsound) == 0, f"bad.PASS={bad_pass}, bad.UNSOUND_FALSE_ACCEPT={bad_unsound}, unsound={len(unsound) if isinstance(unsound, list) else 'invalid'}")
    good_pass, total_tests = good.get("PASS"), summary.get("total_tests")
    add("correctness_good140", good_pass == 140 and total_tests == 238, f"good.PASS={good_pass}, total_tests={total_tests}")

    if profile is not None:
        sc = profile.get("status_counts")
        lat = profile.get("latency_s") or {}
        p50, p90 = lat.get("p50"), lat.get("p90")
        add("profile_zero_fail", sc == {"PASS": 238} and pos_finite(p50) and pos_finite(p90), f"status_counts={sc}, p50={p50}, p90={p90}")

    cargo_txt = cargo_path.read_text(encoding="utf-8")
    has_abort = bool(re.search(r'(?m)^\s*panic\s*=\s*"abort"', cargo_txt))
    has_lto = bool(re.search(r'(?m)^\s*lto\s*=\s*"fat"', cargo_txt))
    has_serde = bool(FORBIDDEN_DEP_RE.search(cargo_txt))
    add("cargo_release_safety", has_abort and has_lto and not has_serde, f"panic_abort={has_abort}, lto_fat={has_lto}, forbidden_serde={has_serde}")

    ym = parse_yaml_scalars(yaml_path.read_text(encoding="utf-8"))
    lang, rev, build, run = ym.get("language", ""), ym.get("rev", ""), ym.get("build", ""), ym.get("run", "")
    y_ok = (lang == "rust" and bool(HEX40_RE.match(rev)) and "--strict-arena" in run and '"$IN"' in run and "scripts/pgo.sh" not in build and "rustup" not in build)
    add("arena_yaml_contract", y_ok, f"language={lang}, rev_hex40={bool(HEX40_RE.match(rev))}, build={build!r}, run={run!r}")

    if lazy_rss is not None:
        l_unsound = lazy_rss.get("unsound")
        closures = lazy_rss.get("closures")
        drops_ok = isinstance(closures, list) and len(closures) > 0 and all(
            isinstance(c, dict) and pos_finite(c.get("eager_peak_rss_mib")) and pos_finite(c.get("lazy_peak_rss_mib")) and c["lazy_peak_rss_mib"] < c["eager_peak_rss_mib"]
            for c in closures
        )
        add("lazy_rss_sound", isinstance(l_unsound, list) and len(l_unsound) == 0 and drops_ok, f"unsound={len(l_unsound) if isinstance(l_unsound, list) else 'invalid'}, closures={len(closures) if isinstance(closures, list) else 0}, all_drop_gt_0={drops_ok}")

    all_ok = all(c["status"] == "PASS" for c in checks)
    return (0 if all_ok else 1), {"verdict": "GO" if all_ok else "NO-GO", "checks": checks}


def render_markdown(rep: dict[str, Any]) -> str:
    lines = [f"# Release Readiness: **{rep['verdict']}**", "", "| Check | Status | Evidence |", "| --- | --- | --- |"]
    for c in rep["checks"]:
        lines.append(f"| `{c['name']}` | {c['status']} | {c['evidence']} |")
    return "\n".join(lines) + "\n"


def self_test() -> int:
    def run(*argv: str) -> int:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return main(list(argv))
    arena_ok = {"summary": {"bad": {"PASS": 98}, "good": {"PASS": 140}, "total_tests": 238}, "unsound": []}
    prof_ok = {"status_counts": {"PASS": 238}, "latency_s": {"p50": 0.001, "p90": 0.01}}
    lazy_ok = {"unsound": [], "closures": [{"module": "Init", "eager_peak_rss_mib": 500.0, "lazy_peak_rss_mib": 200.0}]}
    cargo_ok = '[profile.release]\npanic = "abort"\nlto = "fat"\n'
    yaml_ok = 'language: rust\nrev: ' + ('a' * 40) + '\nbuild: cargo build --release --locked\nrun: ./target/release/fast-lean-kernel --strict-arena -j 4 "$IN"\n'
    with tempfile.TemporaryDirectory() as td:
        r = Path(td)
        (r / "Cargo.toml").write_text(cargo_ok, encoding="utf-8")
        (r / "k.yaml").write_text(yaml_ok, encoding="utf-8")
        (r / "a.json").write_text(json.dumps(arena_ok), encoding="utf-8")
        (r / "p.json").write_text(json.dumps(prof_ok), encoding="utf-8")
        (r / "l.json").write_text(json.dumps(lazy_ok), encoding="utf-8")
        out = r / "out.json"
        base = ["--repo-root", str(r), "--arena", str(r / "a.json"), "--profile", str(r / "p.json"), "--yaml", str(r / "k.yaml"), "--lazy-rss", str(r / "l.json")]
        assert run(*base, "--json", "-o", str(out)) == 0 and json.loads(out.read_text(encoding="utf-8"))["verdict"] == "GO"
        (r / "a.json").write_text(json.dumps({**arena_ok, "unsound": ["x"]}), encoding="utf-8")
        assert run(*base) == 1
        (r / "a.json").write_text(json.dumps(arena_ok), encoding="utf-8")
        (r / "Cargo.toml").write_text('[profile.release]\nlto = "fat"\n', encoding="utf-8")
        assert run(*base) == 1
        (r / "Cargo.toml").write_text(cargo_ok + 'serde = "1"\n', encoding="utf-8")
        assert run(*base) == 1
        (r / "Cargo.toml").write_text(cargo_ok, encoding="utf-8")
        (r / "k.yaml").write_text(yaml_ok.replace("cargo build", "rustup run stable cargo build"), encoding="utf-8")
        assert run(*base) == 1
        assert run("--repo-root", str(r), "--arena", str(r / "missing.json")) == 2
        (r / "bad.json").write_text("{bad", encoding="utf-8")
        assert run("--repo-root", str(r), "--arena", str(r / "bad.json"), "--yaml", str(r / "k.yaml")) == 2
    repo = Path(__file__).resolve().parent.parent
    a_real, p_real = repo / "bench_data/baselines/m5_cp08_32c_arena238.json", repo / "bench_data/baselines/m5_cp08_32c_profile238.json"
    if a_real.is_file() and p_real.is_file():
        assert run("--repo-root", str(repo), "--arena", str(a_real), "--profile", str(p_real)) == 0
    print("check_release_readiness self-test OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Aggregate lean-kernel-arena release readiness gates.")
    p.add_argument("--repo-root", default=".", help="Repository root directory (default: .)")
    p.add_argument("--arena", help="Path to Arena 238 JSON report (required)")
    p.add_argument("--profile", default=None, help="Optional path to profile 238 JSON report")
    p.add_argument("--yaml", default="docs/arena/fast-lean-kernel.yaml", help="Path to arena checker YAML")
    p.add_argument("--lazy-rss", default=None, help="Optional path to lazy RSS baseline JSON")
    p.add_argument("--json", action="store_true", help="Output JSON instead of Markdown")
    p.add_argument("-o", "--output", default=None, help="Write report to file")
    p.add_argument("--self-test", action="store_true", help="Run built-in offline self-test")
    args = p.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.arena:
        print("error: --arena is required", file=sys.stderr)
        return 2
    try:
        code, report = check_all(args)
    except (FileNotFoundError, ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    text = (json.dumps(report, indent=2) + "\n") if args.json else render_markdown(report)
    Path(args.output).write_text(text, encoding="utf-8") if args.output else sys.stdout.write(text)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
