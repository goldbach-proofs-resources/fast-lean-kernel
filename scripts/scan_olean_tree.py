#!/usr/bin/env python3
"""Summarize Lean .olean headers, toolchains and largest files in a directory."""

import argparse
from collections import Counter
import heapq
from io import BytesIO
import json
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory

from inspect_olean_header import HeaderError, LAYOUTS, inspect


# The shared inspector also hashes its input. Limit it to the largest supported
# header: this report needs header fields and filesystem sizes, not payload hashes.
HEADER_LIMIT = 6 + max(layout.size for layout in LAYOUTS.values())


def walk_error(exc):
    raise exc


def scan(root, top):
    if top < 0:
        raise ValueError("--top must be nonnegative")
    if not root.is_dir():
        raise ValueError(f"expected a directory: {root}")
    versions = {"v1": 0, "v2": 0}
    builds = Counter()
    damaged = []
    sizes = []
    total_bytes = 0
    for folder, _, names in os.walk(root, onerror=walk_error):
        for name in names:
            if not name.endswith(".olean"):
                continue
            path = Path(folder) / name
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                continue
            relative = path.relative_to(root).as_posix()
            sizes.append((info.st_size, relative))
            total_bytes += info.st_size
            try:
                with path.open("rb") as stream:
                    header = inspect(BytesIO(stream.read(HEADER_LIMIT)))
            except HeaderError as exc:
                damaged.append({"path": relative, "code": exc.code, "message": str(exc)})
                continue
            versions[f"v{header['format_version']}"] += 1
            builds[(header["lean_version"], header["git_hash"])] += 1
    if not sizes:
        raise ValueError(f"no .olean files found under {root}")

    # v1 has no lean_version field. Keep its null distinct from an empty v2 string.
    ordered_builds = sorted(builds, key=lambda b: (b[0] is not None, b[0] or "", b[1]))
    return {
        "total_files": len(sizes), "total_bytes": total_bytes, "versions": versions,
        "toolchains": [{"lean_version": v, "git_hash": h, "files": builds[v, h]} for v, h in ordered_builds],
        "mixed_toolchains": len(builds) > 1,
        "damaged": sorted(damaged, key=lambda row: row["path"]),
        "largest": [{"path": p, "bytes": n} for n, p in
                    heapq.nsmallest(top, sizes, key=lambda pair: (-pair[0], pair[1]))],
    }


def cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def markdown(report):
    builds = report["toolchains"]
    label = "MIXED" if report["mixed_toolchains"] else ("single" if builds else "unknown")
    versions = report["versions"]
    lines = [
        f"{report['total_files']} .olean files, {report['total_bytes']} bytes. "
        f"Headers: {versions['v1']} v1, {versions['v2']} v2, {len(report['damaged'])} damaged.",
        f"\nToolchains: **{label}** ({len(builds)} distinct).",
        "", "| Lean version | Git hash | Files |", "| --- | --- | ---: |",
    ]
    for build in builds:
        version = build["lean_version"]
        lines.append(f"| {cell(version) if version is not None else '— (v1)'} | "
                     f"{cell(build['git_hash'])} | {build['files']} |")
    if report["damaged"]:
        lines += ["", "### Damaged headers", "", "| File | Error |", "| --- | --- |"]
        for row in report["damaged"]:
            lines.append(f"| {cell(row['path'])} | {cell(row['code'])}: {cell(row['message'])} |")
    if report["largest"]:
        lines += ["", "### Largest files", "", "| File | Bytes |", "| --- | ---: |"]
        lines.extend(f"| {cell(row['path'])} | {row['bytes']} |" for row in report["largest"])
    return "\n".join(lines)


def self_test():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        try:
            scan(root, 10)
        except ValueError:
            pass
        else:
            raise AssertionError("empty directory accepted")
        sub = root / "sub"
        sub.mkdir()
        v2 = b"olean\x02\x01" + b"4.36.0".ljust(33, b"\0") + b"a" * 40 + bytes(8)
        (root / "b.olean").write_bytes(v2)
        (sub / "a.olean").write_bytes(v2)
        (sub / "ignored.olean.private").touch()
        healthy = scan(root, 1)
        assert not healthy["mixed_toolchains"] and healthy["toolchains"][0]["files"] == 2
        assert healthy["largest"] == [{"path": "b.olean", "bytes": len(v2)}]
        v1 = b"olean\x01" + b"b" * 40 + bytes(10)
        (root / "legacy.olean").write_bytes(v1)
        (sub / "bad.olean").write_bytes(b"bogus" + bytes(100))
        report = scan(root, 10)
        assert report["total_files"] == 4 and report["total_bytes"] == 2 * len(v2) + len(v1) + 105
        assert report["versions"] == {"v1": 1, "v2": 2} and report["mixed_toolchains"]
        assert report["toolchains"][0]["lean_version"] is None
        assert report["damaged"][0]["code"] == "bad_magic"
        assert report["largest"][0] == {"path": "sub/bad.olean", "bytes": 105}
        assert "MIXED" in markdown(report) and not scan(root, 0)["largest"]
    print("self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="tree to scan recursively")
    parser.add_argument("--top", type=int, default=10, help="number of largest files (default: 10)")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of Markdown")
    parser.add_argument("--self-test", action="store_true", help="run the built-in fixture checks")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.directory is None:
        parser.error("provide the directory to scan")
    try:
        report = scan(args.directory.expanduser(), args.top)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2) if args.json else markdown(report))
    return int(bool(report["damaged"]))


if __name__ == "__main__":
    raise SystemExit(main())
