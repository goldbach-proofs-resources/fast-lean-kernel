#!/usr/bin/env python3
"""Reconcile the A-I taxonomy with Arena bad/ files and optional benchmark results."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory


TAXONOMY = Path(__file__).resolve().parents[1] / "docs/audits/BAD_98_TAXONOMY.md"
DOMAINS = "ABCDEFGHI"
OUTCOMES = ("PASS", "UNSOUND", "DECLINED", "CRASH")


def taxonomy(path):
    catalog = {}
    domain = None
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.startswith("#"):
            heading = re.match(r"^### ([A-I])\s*类", line)
            domain = heading[1] if heading else None
        if domain and re.match(r"^\|\s*\d+\s*\|", line):
            cell = line.split("|", 3)[2].strip()
            match = re.fullmatch(r"`([^`]+\.ndjson)`", cell)
            if not match:
                raise ValueError(f"invalid taxonomy path: {cell}")
            rel = PurePosixPath(match[1])
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"expected a relative taxonomy path: {rel}")
            name = str(rel if rel.parts[0] == "bad" else "bad" / rel)
            if name in catalog:
                raise ValueError(f"duplicate taxonomy path: {name}")
            catalog[name] = domain
    if set(catalog.values()) != set(DOMAINS) or len(catalog) != 98:
        raise ValueError("expected all nine taxonomy domains and 98 unique cases")
    return catalog


def bench_data(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    summary = data.get("summary") if isinstance(data, dict) else None
    bad = summary.get("bad") if isinstance(summary, dict) else None
    if not isinstance(bad, dict) or not isinstance(data.get("unsound"), list):
        raise ValueError("expected run_arena_bench JSON with summary.bad and unsound")
    totals = Counter()
    for label, count in bad.items():
        if type(count) is not int or count < 0:
            raise ValueError(f"invalid count for {label}")
        if label == "TIMEOUT" or re.fullmatch(r"CRASH\(-?\d+\)", label):
            label = "CRASH"
        elif label == "UNSOUND_FALSE_ACCEPT":
            label = "UNSOUND"
        elif label not in ("PASS", "DECLINED"):
            raise ValueError(f"unexpected bad-case status: {label}")
        totals[label] += count
    unsound = set()
    for raw in data["unsound"]:
        normalized = raw.replace("\\", "/") if isinstance(raw, str) else ""
        _, marker, relative = ("/" + normalized).rpartition("/bad/")
        if not marker or not relative.endswith(".ndjson") or ".." in relative.split("/"):
            raise ValueError(f"invalid unsound case path: {raw!r}")
        # The benchmark may have been produced under another OS or asset root.
        unsound.add("bad/" + relative)
    if len(unsound) != len(data["unsound"]) or len(unsound) != totals["UNSOUND"]:
        raise ValueError("unsound paths and summary count disagree")
    return totals, unsound


def audit(catalog, actual, bench):
    totals, unsound = bench if bench is not None else ({}, set())
    missing = sorted(catalog.keys() - actual)
    extra = sorted(actual - catalog.keys())
    rows = {}
    # Aggregate counts can constrain a domain only if the run fits the supplied corpus.
    compatible = unsound <= actual and sum(totals.values()) <= len(actual)
    pool = len(actual - unsound)
    for domain in DOMAINS:
        listed = {name for name in catalog if catalog[name] == domain}
        present = listed & actual
        row = {"listed": len(listed), "present": len(present)}
        for status in OUTCOMES:
            value = None
            if bench is not None and status == "UNSOUND":
                value = len(listed & unsound)
            elif bench is not None and compatible:
                # Among the non-unsound cases, only the global outcome totals are known.
                slots = len(present - unsound)
                count = totals.get(status, 0)
                low, high = max(0, count - (pool - slots)), min(count, slots)
                value = low if low == high else [low, high]
            row[status] = value
        rows[domain] = row
    return {"domains": rows, "missing_on_disk": missing, "unlisted_on_disk": extra,
            "bench_totals": dict(totals) if bench is not None else None,
            "unsound": sorted(unsound), "bench_fits_corpus": compatible if bench is not None else None}


def fmt(value):
    if isinstance(value, list):
        return f"{value[0]}–{value[1]}"
    return "—" if value is None else str(value)


def markdown(report):
    lines = ["| Domain | Files present / listed | File coverage | PASS | UNSOUND | DECLINED | CRASH |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for domain, row in report["domains"].items():
        counts = " | ".join(fmt(row[s]) for s in OUTCOMES)
        lines.append(f"| {domain} | {row['present']} / {row['listed']} | "
                     f"{100 * row['present'] / row['listed']:.1f}% | {counts} |")
    if report["bench_totals"] is not None:
        lines += ["", "Global bad-case counts: " + ", ".join(
            f"{s} {report['bench_totals'].get(s, 0)}" for s in OUTCOMES),
            "Ranges are possible counts given the aggregate results and supplied corpus. CRASH includes timeouts."]
        if not report["bench_fits_corpus"]:
            lines.append("The run does not fit this corpus. Unattributable outcomes are marked —.")
    for key in ("missing_on_disk", "unlisted_on_disk", "unsound"):
        if report[key]:
            lines.extend(["", f"**{key}**", ""] + [f"- {p}" for p in report[key]])
    return "\n".join(lines)


def self_test():
    catalog = taxonomy(TAXONOMY)
    actual = set(catalog)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "bench.json"
        name = next(iter(catalog))
        path.write_text(json.dumps({"summary": {"bad": {"PASS": 95, "UNSOUND_FALSE_ACCEPT": 1,
            "TIMEOUT": 1, "CRASH(-9)": 1}}, "unsound": ["C:\\assets\\" + name.replace("/", "\\")]}))
        bench = bench_data(path)
    report = audit(catalog, actual, bench)
    row = report["domains"][catalog[name]]
    assert row["UNSOUND"] == 1 and row["CRASH"] == [0, 2]
    assert row["PASS"] == [row["listed"] - 3, row["listed"] - 1]
    assert report["bench_totals"]["CRASH"] == 2 and not report["missing_on_disk"]
    mismatch = audit(catalog, (actual - {name}) | {"bad/extra.ndjson"}, None)
    assert mismatch["missing_on_disk"] == [name] and mismatch["unlisted_on_disk"] == ["bad/extra.ndjson"]
    passed = audit(catalog, actual, ({"PASS": len(actual)}, set()))
    assert all(row["PASS"] == row["listed"] for row in passed["domains"].values())
    print("self-test passed")


def raise_walk_error(exc):
    raise exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests", type=Path, default=Path.home() / "arena-assets", help="Arena assets directory")
    parser.add_argument("--bench-json", type=Path, help="optional run_arena_bench.py JSON")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of Markdown")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    try:
        catalog = taxonomy(TAXONOMY)
        root = args.tests.expanduser()
        if not (root / "bad").is_dir():
            raise ValueError(f"missing bad directory under {root}")
        actual = {(Path(folder) / file).relative_to(root).as_posix()
                  for folder, _, files in os.walk(root / "bad", onerror=raise_walk_error)
                  for file in files if file.endswith(".ndjson") and (Path(folder) / file).is_file()}
        report = audit(catalog, actual, bench_data(args.bench_json) if args.bench_json else None)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2) if args.json else markdown(report))
    return int(bool(report["missing_on_disk"] or report["unlisted_on_disk"] or report["unsound"]
                    or report["bench_fits_corpus"] is False))


if __name__ == "__main__":
    raise SystemExit(main())
