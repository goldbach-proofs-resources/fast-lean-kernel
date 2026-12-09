#!/usr/bin/env python3
"""Offline schema and soundness validator for bench_data JSON/JSONL artifacts."""

import argparse
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

REQUIRED_HISTORY_KEYS = ("timestamp", "label", "commit", "arena_238")
REQUIRED_LAZY_MODE = "end_to_end_streaming_full_proofs_verified"
INTERNAL_HOST_RE = re.compile(
    r"^(?:dm-|pod-|k8s-|ip-\d)"
    r"|-[0-9a-f]{8,10}-[a-z0-9]{5}$"
    r"|\.(?:internal|local|corp|lan|cluster\.local)\b"
    r"|^(?:10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)$",
    re.IGNORECASE,
)


def _reject_const(token: str) -> None:
    raise ValueError(f"forbidden non-finite JSON constant: {token}")


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key!r}")
        obj[key] = val
    return obj


def _loads(raw: str, strict: bool) -> object:
    return json.loads(raw, parse_constant=_reject_const, object_pairs_hook=_unique_pairs if strict else None)


def _check_budget_numbers(obj: object, prefix: str = "") -> None:
    if isinstance(obj, dict):
        if not obj:
            raise ValueError(f"empty budget object at {prefix or '<root>'}")
        for key, val in obj.items():
            _check_budget_numbers(val, f"{prefix}.{key}" if prefix else str(key))
    elif isinstance(obj, list):
        for idx, val in enumerate(obj):
            _check_budget_numbers(val, f"{prefix}[{idx}]")
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool) and (not math.isfinite(obj) or obj <= 0):
        raise ValueError(f"budget {prefix} must be finite positive number, got {obj!r}")


def _parse_iso_utc(ts: str) -> datetime:
    if "T" not in ts or not (ts.endswith("Z") or re.search(r"[+-]\d{2}:\d{2}$", ts)):
        raise ValueError(f"timestamp must be ISO-8601 with timezone, got {ts!r}")
    norm = ts[:-1] + "+00:00" if ts.endswith("Z") else ts
    dt = datetime.fromisoformat(norm)
    if dt.tzinfo is None:
        raise ValueError(f"timestamp missing timezone: {ts!r}")
    return dt.astimezone(timezone.utc)


def _validate_history(text: str, strict: bool) -> list[str]:
    records = 0
    warnings: list[str] = []
    prev_dt: datetime | None = None
    prev_ts: str | None = None
    now_utc = datetime.now(timezone.utc)
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        records += 1
        row = _loads(line, strict)
        if not isinstance(row, dict):
            raise ValueError(f"line {lineno}: expected JSON object")
        missing = [k for k in REQUIRED_HISTORY_KEYS if k not in row]
        if missing:
            raise ValueError(f"line {lineno}: missing keys {missing}")
        for key in ("timestamp", "label", "commit"):
            if not isinstance(row[key], str) or not row[key].strip():
                raise ValueError(f"line {lineno}: {key} must be non-empty string")
        ts = row["timestamp"]
        try:
            dt = _parse_iso_utc(ts)
        except ValueError as exc:
            raise ValueError(f"line {lineno}: {exc}") from None
        if prev_dt is not None and dt <= prev_dt:
            warnings.append(f"line {lineno}: non-monotonic or duplicate timestamp ({ts} <= {prev_ts})")
        if dt > now_utc + timedelta(days=1):
            warnings.append(
                f"line {lineno}: future timestamp ({ts} > {now_utc.strftime('%Y-%m-%dT%H:%M:%SZ')})"
            )
        prev_dt, prev_ts = dt, ts

        if "host" in row:
            host = row["host"]
            if not isinstance(host, str) or not host.strip():
                raise ValueError(f"line {lineno}: host must be non-empty string")
            if INTERNAL_HOST_RE.search(host):
                warnings.append(f"line {lineno}: internal/ephemeral hostname detected ({host!r})")

        arena = row["arena_238"]
        if not isinstance(arena, dict) or type(arena.get("bad_unsound")) is not int or arena["bad_unsound"] != 0:
            raise ValueError(f"line {lineno}: arena_238.bad_unsound must be 0")
        for num_key in ("wall_s", "p50_ms", "p90_ms", "bad_pass", "good_pass"):
            if num_key in arena:
                val = arena[num_key]
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0:
                    raise ValueError(f"line {lineno}: arena_238.{num_key} must be finite non-negative number")
    if records == 0:
        raise ValueError("history.jsonl has no non-empty records")
    return warnings


def _validate_lazy_rss_baseline(data: dict[str, object]) -> list[str]:
    warnings: list[str] = []
    v_mode = data.get("verification_mode")
    if v_mode != REQUIRED_LAZY_MODE:
        raise ValueError(
            f"lazy_rss baseline verification_mode must be {REQUIRED_LAZY_MODE!r}, got {v_mode!r}"
        )
    closures = data.get("closures")
    if not isinstance(closures, list) or not closures:
        raise ValueError("lazy_rss baseline must have non-empty closures list")
    for idx, c in enumerate(closures):
        if not isinstance(c, dict):
            raise ValueError(f"lazy_rss closures[{idx}] must be JSON object")
        mod = c.get("module", f"closures[{idx}]")
        fpv = c.get("full_proof_verification")
        if fpv != "ACCEPTED":
            raise ValueError(
                f"lazy_rss {mod}: full_proof_verification must be 'ACCEPTED', got {fpv!r}"
            )
        if c.get("post_strip_kernel_check") == "LOAD_ONLY":
            raise ValueError(f"lazy_rss {mod}: forbidden LOAD_ONLY post_strip_kernel_check")
        thms = c.get("theorems_verified_and_stripped")
        if isinstance(thms, bool) or not isinstance(thms, int) or thms <= 0:
            raise ValueError(
                f"lazy_rss {mod}: theorems_verified_and_stripped must be positive int, got {thms!r}"
            )
        se = c.get("safe_checked_eager")
        sl = c.get("safe_checked_lazy")
        # Multi-wave lazy streaming conservatively re-checks cross-wave re-exported
        # theorems whose prior proof body was already stripped, so `sl >= se` is the
        # exact soundness invariant (`sl == se` in 1-wave mode; `sl < se` is an error).
        if (
            not isinstance(se, bool) and isinstance(se, int)
            and not isinstance(sl, bool) and isinstance(sl, int)
            and sl < se
        ):
            warnings.append(f"{mod}: safe_checked_lazy({sl}) < safe_checked_eager({se})")
    return warnings


def _validate_file(rel: Path, text: str, strict: bool) -> tuple[str, list[str]]:
    if rel.as_posix() == "history.jsonl":
        return "history", _validate_history(text, strict)
    if len(rel.parts) >= 2 and rel.parts[0] == "budgets" and rel.suffix == ".json":
        data = _loads(text, strict)
        if not isinstance(data, dict) or not data:
            raise ValueError("budget must be a non-empty JSON object")
        _check_budget_numbers(data)
        return "budget", []
    if len(rel.parts) >= 2 and rel.parts[0] == "baselines" and rel.suffix == ".json":
        data = _loads(text, strict)
        if not isinstance(data, (dict, list)) or not data:
            raise ValueError("baseline must be a non-empty JSON dict or list")
        if isinstance(data, dict) and "unsound" in data and (not isinstance(data["unsound"], list) or data["unsound"]):
            raise ValueError(f"baseline unsound must be [], got {data['unsound']!r}")
        if isinstance(data, dict) and ("lazy_rss" in rel.name or "closures" in data):
            return "baseline_lazy_rss", _validate_lazy_rss_baseline(data)
        return "baseline", []
    if rel.suffix == ".jsonl":
        for line in text.splitlines():
            if line.strip():
                _loads(line, strict)
    else:
        _loads(text, strict)
    return "generic", []


def validate_root(root: Path, strict: bool = False, fail_on_warnings: bool = False) -> dict[str, object]:
    resolved_root = root.resolve()
    files = sorted(
        (p for p in resolved_root.rglob("*") if p.is_file() and p.suffix in {".json", ".jsonl"}),
        key=lambda p: p.relative_to(resolved_root).as_posix(),
    )
    results, errors, warnings = [], [], []
    passed = failed = 0
    for file_path in files:
        rel = file_path.relative_to(resolved_root)
        rel_posix = rel.as_posix()
        kind = "generic"
        try:
            kind, file_warnings = _validate_file(rel, file_path.resolve().read_text(encoding="utf-8"), strict)
            for w in file_warnings:
                warnings.append({"file": rel_posix, "warning": w})
            passed += 1
            detail = "ok" if not file_warnings else f"ok ({len(file_warnings)} warning(s))"
            results.append({"file": rel_posix, "kind": kind, "status": "PASS", "detail": detail})
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            failed += 1
            errors.append({"file": rel_posix, "error": str(exc)})
            results.append({"file": rel_posix, "kind": kind, "status": "FAIL", "detail": str(exc)})
    if not files:
        errors.append({"file": ".", "error": "no *.json or *.jsonl files found"})
    ok = len(files) > 0 and failed == 0 and not errors and (not fail_on_warnings or not warnings)
    return {"root": str(resolved_root), "checked_files": len(files), "passed": passed,
            "failed": failed, "warnings": warnings, "errors": errors, "ok": ok, "results": results}


def render_markdown(report: dict[str, object]) -> str:
    state = "PASS" if report["ok"] else "FAIL"
    lines = [f"Bench data validation: {state} (checked_files={report['checked_files']}, "
             f"passed={report['passed']}, failed={report['failed']}, warnings={len(report['warnings'])}, ok={report['ok']})",
             "", "| File | Kind | Status | Detail |", "|---|---|---|---|"]
    for row in report["results"]:
        detail = row["detail"].replace("\n", " ").replace("|", "\\|")
        lines.append(f"| {row['file']} | {row['kind']} | {row['status']} | {detail} |")
    if not report["results"] and report["errors"]:
        lines.append(f"| . | root | FAIL | {report['errors'][0]['error']} |")
    if report["warnings"]:
        lines.append("")
        lines.append("## Warnings")
        for w in report["warnings"]:
            lines.append(f"- `{w['file']}`: {w['warning']}")
    return "\n".join(lines)


def _run_cli(*cli_args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(Path(__file__).resolve()), *cli_args],
                          shell=False, capture_output=True, text=True, errors="replace")


def self_test() -> None:
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        (root / "budgets").mkdir()
        (root / "baselines").mkdir()
        h = (root / "history.jsonl").resolve()
        b = (root / "budgets" / "b.json").resolve()
        a = (root / "baselines" / "a.json").resolve()
        lz = (root / "baselines" / "test_lazy_rss.json").resolve()
        valid_row = '{"timestamp":"2026-12-08T00:00:00Z","label":"ok","commit":"abc","host":"32c-linux-x86_64","arena_238":{"bad_unsound":0,"wall_s":1.2}}\n'
        valid_lazy = {
            "verification_mode": REQUIRED_LAZY_MODE,
            "unsound": [],
            "closures": [{
                "module": "Init",
                "theorems_verified_and_stripped": 45588,
                "safe_checked_eager": 66020,
                "safe_checked_lazy": 66020,
                "post_strip_kernel_check": "ACCEPTED",
                "full_proof_verification": "ACCEPTED",
            }],
        }
        h.write_text(valid_row, encoding="utf-8")
        b.write_text('{"max_wall_s": 10.5, "per_case": {"c1": 2.0}}', encoding="utf-8")
        a.write_text('{"summary": {"total": 1}, "unsound": []}', encoding="utf-8")
        lz.write_text(json.dumps(valid_lazy), encoding="utf-8")

        r_ok = _run_cli("--root", str(root), "--strict", "--json")
        assert r_ok.returncode == 0 and json.loads(r_ok.stdout)["ok"] is True, r_ok.stdout
        r_md = _run_cli("--root", str(root))
        assert r_md.returncode == 0 and "| File | Kind | Status | Detail |" in r_md.stdout

        # lazy_rss baseline negative tests: LOAD_ONLY / missing or bad full_proof_verification / 0 stripped theorems must FAIL
        for bad_lz in (
            {**valid_lazy, "verification_mode": "LOAD_ONLY"},
            {**valid_lazy, "closures": [{**valid_lazy["closures"][0], "full_proof_verification": "LOAD_ONLY"}]},
            {**valid_lazy, "closures": [{k: v for k, v in valid_lazy["closures"][0].items() if k != "full_proof_verification"}]},
            {**valid_lazy, "closures": [{**valid_lazy["closures"][0], "theorems_verified_and_stripped": 0}]},
        ):
            lz.write_text(json.dumps(bad_lz), encoding="utf-8")
            assert _run_cli("--root", str(root), "--strict", "--json").returncode == 1, bad_lz
        lz.write_text(json.dumps(valid_lazy), encoding="utf-8")

        # history.jsonl anomaly warnings (duplicate timestamp + internal k8s hostname)
        row_warn = (
            valid_row
            + '{"timestamp":"2026-12-08T00:00:00Z","label":"dup","commit":"def","host":"dm-demo-1234567-abcdef1234-xyz99","arena_238":{"bad_unsound":0}}\n'
        )
        h.write_text(row_warn, encoding="utf-8")
        r_warn = _run_cli("--root", str(root), "--strict", "--json")
        warn_data = json.loads(r_warn.stdout)
        assert r_warn.returncode == 0 and len(warn_data["warnings"]) >= 2, warn_data
        assert any("non-monotonic or duplicate timestamp" in w["warning"] for w in warn_data["warnings"])
        assert any("internal/ephemeral hostname" in w["warning"] for w in warn_data["warnings"])
        assert _run_cli("--root", str(root), "--strict", "--fail-on-warnings", "--json").returncode == 1

        # history.jsonl invalid timestamp must FAIL
        h.write_text(valid_row.replace("2026-12-08T00:00:00Z", "not-a-timestamp"), encoding="utf-8")
        assert _run_cli("--root", str(root), "--strict", "--json").returncode == 1
        h.write_text(valid_row, encoding="utf-8")

        for bad_a in ("{bad json", '{"unsound": ["bad_case"]}'):
            a.write_text(bad_a, encoding="utf-8")
            assert _run_cli("--root", str(root), "--json").returncode == 1
        a.write_text('{"summary": {"total": 1}, "unsound": []}', encoding="utf-8")

        for bad_b in ('{"max_wall_s": NaN}', '{"max_wall_s": Infinity}', '{"max_wall_s": -1}'):
            b.write_text(bad_b, encoding="utf-8")
            assert _run_cli("--root", str(root)).returncode == 1
        b.write_text('{"max_wall_s": 10.5}', encoding="utf-8")
        h.write_text(valid_row.replace('"bad_unsound":0', '"bad_unsound":1'), encoding="utf-8")
        r_uns = _run_cli("--root", str(root), "--json")
        assert r_uns.returncode == 1 and json.loads(r_uns.stdout)["failed"] == 1
        assert _run_cli("--root", str(root / "missing")).returncode == 2
    repo_bench = Path(__file__).resolve().parents[1] / "bench_data"
    if repo_bench.is_dir():
        r_real = _run_cli("--root", str(repo_bench), "--strict", "--json")
        assert r_real.returncode == 0 and json.loads(r_real.stdout)["ok"] is True, r_real.stdout
    print("Self-test passed")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("bench_data"), help="bench_data directory")
    ap.add_argument("--json", action="store_true", help="output JSON summary")
    ap.add_argument("--strict", action="store_true", help="enable strict duplicate-key checks")
    ap.add_argument("--fail-on-warnings", action="store_true", help="exit 1 if any warnings are emitted")
    ap.add_argument("--self-test", action="store_true", help="run built-in self-tests")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return 0
    resolved_root = args.root.resolve()
    if not resolved_root.is_dir():
        print(f"error: root directory not found: {resolved_root}", file=sys.stderr)
        return 2
    report = validate_root(resolved_root, strict=args.strict, fail_on_warnings=args.fail_on_warnings)
    print(json.dumps(report, ensure_ascii=False, indent=2) if args.json else render_markdown(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
