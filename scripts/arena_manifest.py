#!/usr/bin/env python3
"""Arena test set manifest: index every bad/ + good/ *.ndjson case under a test root
(same globs as run_arena_bench.py, so `total` equals the bench's test count) with size
statistics and `meta` header metadata.

Usage:
  python3 scripts/arena_manifest.py ~/arena-assets          # Markdown index on stdout
  python3 scripts/arena_manifest.py ~/arena-assets --json   # machine-readable manifest

Exit status: 0 = the root holds the expected 98 bad + 140 good cases, 1 = count mismatch,
2 = tests_root is not a directory.
"""
import argparse, json, statistics, sys
from collections import Counter
from pathlib import Path

EXPECTED = {"bad": 98, "good": 140}
TOP_N = 10

def scan_file(root: Path, category: str, path: Path) -> dict:
    """Build the index record of one case: size, NDJSON line count and `meta` header fields."""
    raw = path.read_bytes()
    lines = raw.splitlines()
    rel = path.relative_to(root)
    record = {"category": category, "group": "/".join(rel.parts[1:-1]) or "(root)",
              "path": rel.as_posix(), "bytes": len(raw), "lines": len(lines),
              "exporter": None, "format": None, "lean": None}
    try:
        meta = json.loads(lines[0])["meta"]
        record["exporter"] = "@".join(filter(None, (meta["exporter"]["name"], meta["exporter"].get("version"))))
        record["format"] = meta["format"]["version"]
        record["lean"] = meta["lean"].get("version")
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        pass  # unreadable `meta` header: the three fields stay None and are counted in the summary
    return record

def size_stats(files: list) -> dict:
    """Aggregate size stats (in bytes) and line count of a list of case records."""
    sizes = sorted(f["bytes"] for f in files)
    return {"files": len(sizes), "bytes": sum(sizes), "min_bytes": min(sizes, default=0),
            "median_bytes": statistics.median(sizes) if sizes else 0, "max_bytes": max(sizes, default=0),
            "lines": sum(f["lines"] for f in files)}

def build_manifest(root: Path) -> dict:
    """Scan `root` and return the manifest: per-case records plus aggregate stats."""
    files = [scan_file(root, cat, p) for cat in EXPECTED for p in sorted(root.glob(f"{cat}/**/*.ndjson"))]
    stats = {cat: size_stats([f for f in files if f["category"] == cat]) for cat in EXPECTED}
    stats["total"] = size_stats(files)
    counts = {cat: stats[cat]["files"] for cat in EXPECTED}
    return {"root": str(root), "expected": EXPECTED, "counts": counts, "ok": counts == EXPECTED,
            "stats": stats, "files": files}

def human_size(n: float) -> str:
    """Format a byte count for people, e.g. 1048576 -> '1.0 MB'."""
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024

def row(cells: list) -> str:
    """Join cells into one GitHub Markdown table row."""
    return "| " + " | ".join(str(c) for c in cells) + " |"

def render_markdown(m: dict) -> str:
    """Render the manifest as a GitHub Markdown document."""
    files, stats = m["files"], m["stats"]
    got = " ".join(f"{cat}={m['counts'][cat]}" for cat in m["counts"])
    want = " ".join(f"{cat}={n}" for cat, n in m["expected"].items())
    with_meta = sum(f["exporter"] is not None for f in files)
    out = [f"=== Arena Test Set Manifest ({m['root']}) ===",
           f"counts: {got} total={stats['total']['files']} (expected {want}) {'[OK]' if m['ok'] else '[MISMATCH]'}",
           f"meta:   {with_meta}/{len(files)} files carry a readable `meta` header"]

    out += ["", "## Size by category", "",
            row(["Category", "Files", "Bytes", "Min", "Median", "Max", "Lines"]), "|---|---:|---:|---:|---:|---:|---:|"]
    out += [row([name, s["files"], s["bytes"], human_size(s["min_bytes"]), human_size(s["median_bytes"]),
                 human_size(s["max_bytes"]), s["lines"]]) for name, s in stats.items()]

    group_files, group_bytes = Counter(), Counter()
    for f in files:
        key = (f["category"], f["group"])
        group_files[key] += 1
        group_bytes[key] += f["bytes"]
    out += ["", "## Size by group", "", row(["Category", "Group", "Files", "Bytes"]), "|---|---|---:|---:|"]
    out += [row([cat, group, group_files[cat, group], group_bytes[cat, group]]) for cat, group in group_files]

    out += ["", "## `meta` header variants", "",
            row(["Exporter", "Format", "Lean", "Files"]), "|---|---|---|---:|"]
    out += [row([exporter or "-", fmt or "-", lean or "-", n]) for (exporter, fmt, lean), n in
            Counter((f["exporter"], f["format"], f["lean"]) for f in files).most_common()]

    out += ["", f"## Top {TOP_N} largest cases", "", row(["#", "Case", "Bytes", "Lines"]), "|---:|---|---:|---:|"]
    out += [row([i, f["path"], f["bytes"], f["lines"]])
            for i, f in enumerate(sorted(files, key=lambda f: -f["bytes"])[:TOP_N], 1)]

    out += ["", f"## Case index ({len(files)})", "",
            row(["#", "Category", "Case", "Bytes", "Lines", "Exporter", "Format", "Lean"]),
            "|---:|---|---|---:|---:|---|---|---|"]
    out += [row([i, f["category"], f["path"], f["bytes"], f["lines"], f["exporter"] or "-", f["format"] or "-",
                 f["lean"] or "-"]) for i, f in enumerate(files, 1)]
    return "\n".join(out)

def main():
    ap = argparse.ArgumentParser(description="Index the Arena bad/ + good/ test set with size stats and meta headers.")
    ap.add_argument("tests_root", help="Directory holding bad/ and good/ (same layout as run_arena_bench.py --tests)")
    ap.add_argument("--json", action="store_true", help="Print a JSON manifest instead of Markdown")
    args = ap.parse_args()
    root = Path(args.tests_root)
    if not root.is_dir():
        print(f"error: tests_root is not a directory: {root}", file=sys.stderr)
        sys.exit(2)
    m = build_manifest(root)
    print(json.dumps(m, indent=2) if args.json else render_markdown(m))
    if not m["ok"]:
        print(f"[MISMATCH] expected counts {EXPECTED}, got {m['counts']}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
