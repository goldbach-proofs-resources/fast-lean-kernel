#!/usr/bin/env python3
"""Module-level import DAG of the .olean files under a directory (Lean 4 v1/v2 Compact Region, read-only).

A file's module name comes from its path (`Init/Prelude.olean` -> `Init.Prelude`); its imports are read
from `ModuleData.imports` (object field 0 of the region root ctor; `isModule` is a scalar), whose elements
are `Import` ctors whose first field is the module `Name`. Object walking reuses inspect_olean_region.py.
Usage: python3 scripts/analyze_olean_imports.py DIR [--top K] [--json] | --self-test
Exit status: 0 ok, 1 unreadable .olean or import cycle, 2 invalid directory or no .olean files.
"""
import argparse, io, json, struct, sys
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import inspect_olean_header
import inspect_olean_region as region


def string_of(reg, ptr):
    n = region.node(reg, ptr, 0)
    if n["kind"] != "string":
        raise region.RegionError("bad_name", "Name.str field is not a String")
    return reg.take(n["offset"] + 32, n["size"], "string data")[:-1].decode("utf-8")


def name_of(reg, ptr):
    """Dotted text of a `Name` object: .anonymous is a scalar, .str is tag 1 (pre, str), .num is tag 2 (pre, i)."""
    parts = []
    while not ptr & 1:
        n = region.node(reg, ptr, 0)
        if n["tag"] not in (1, 2):
            raise region.RegionError("bad_name", f"unexpected Name tag {n['tag']}")
        parts.append(string_of(reg, reg.word(n["offset"] + 16)) if n["tag"] == 1 else "<num>")
        ptr = reg.word(n["offset"] + 8)            # pre
    return ".".join(reversed(parts))


def read_imports(path):
    """Imported module names stored in one .olean file; raises HeaderError / RegionError."""
    data = path.read_bytes()
    report = region.analyse(io.BytesIO(data), data, 0)
    start = report["region_base"] - report["base_addr"]
    reg = region.Region(data, report["region_base"], start, start + report["region_bytes"])
    root = report["root"]
    if root["kind"] != "ctor" or root["other"] < 1:
        raise region.RegionError("bad_module_data", "region root is not a ModuleData constructor")
    imports = region.node(reg, reg.word(root["offset"] + 8), 0)
    if imports["kind"] != "array":
        raise region.RegionError("bad_module_data", "ModuleData.imports is not an array")
    names = []
    for i in range(imports["size"]):
        entry = region.node(reg, reg.word(imports["offset"] + 24 + 8 * i), 1)
        if entry["kind"] != "ctor" or not entry.get("fields"):
            raise region.RegionError("bad_import", f"import {i} is not an Import constructor")
        names.append(name_of(reg, entry["fields"][0]["address"]))
    return names


def dag(edges):
    """(longest import chain in modules, one cycle as a module list or []) for module -> imports edges."""
    state, depth, stack = {}, {}, []
    for start in sorted(edges):
        if state.get(start) != 2:
            stack.append((start, iter(edges[start])))
        while stack:
            node, it = stack[-1]
            state.setdefault(node, 1)
            nxt = next(it, None)
            if nxt is None:
                state[node] = 2
                depth[node] = 1 + max((depth[x] for x in edges[node] if x in depth), default=0)
                stack.pop()
            elif nxt in edges and state.get(nxt) != 2:
                if nxt in state:                          # back edge: nxt is on the current path
                    path = [x for x, _ in stack]
                    return None, path[path.index(nxt):]
                state[nxt] = 1
                stack.append((nxt, iter(edges[nxt])))
    return max(depth.values(), default=0), []


def scan(root, top):
    """Scan `root` recursively for .olean files and return the report dict."""
    files = sorted(root.rglob("*.olean"))
    if not files:
        raise ValueError(f"no .olean files under {root}")
    imports, unreadable = {}, []
    for path in files:
        module = ".".join(path.relative_to(root).with_suffix("").parts)
        try:
            imports[module] = sorted(set(read_imports(path)))
        except (inspect_olean_header.HeaderError, region.RegionError, OSError) as exc:
            unreadable.append({"path": path.relative_to(root).as_posix(), "code": getattr(exc, "code", "file_error")})
    chain, cycle = dag(imports)
    imported = Counter(x for xs in imports.values() for x in xs)
    ranked = sorted(imported.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
    return {"root": str(root), "modules": len(imports), "edges": sum(map(len, imports.values())),
            "missing": sorted(x for x in imported if x not in imports), "cycle": bool(cycle), "cycle_modules": cycle,
            "max_chain": chain, "top": [{"module": m, "imported_by": n, "present": m in imports} for m, n in ranked],
            "unreadable": unreadable, "imports": imports}


def markdown(r):
    chain = r["max_chain"] if r["max_chain"] is not None else "n/a (cycle)"
    lines = [f"=== .olean Module Import DAG ({r['root']}) ===",
             f"modules: {r['modules']}  import edges: {r['edges']}  missing external modules: {len(r['missing'])}  "
             f"import cycle: {'yes' if r['cycle'] else 'no'}  max import chain: {chain}",
             "", f"## Top {len(r['top'])} most imported modules", "",
             "| # | Module | Imported by | In scan |", "| ---: | --- | ---: | --- |"]
    lines += [f"| {i} | {t['module']} | {t['imported_by']} | {'yes' if t['present'] else 'no'} |" for i, t in enumerate(r["top"], 1)]
    sections = (("Missing modules", [f"- {m}" for m in r["missing"]]),
                ("Unreadable files", [f"- {u['path']}: {u['code']}" for u in r["unreadable"]]),
                ("Import cycle", [" -> ".join(r["cycle_modules"] + r["cycle_modules"][:1])] if r["cycle"] else []))
    for title, rows in sections:
        if rows:
            lines += ["", f"## {title}", ""] + rows
    return "\n".join(lines)


def self_test():
    """Synthetic multi-module .olean tree built independently of the reader; checks DAG metrics and exit codes."""
    base, word = 0x00007F0000000000, lambda x: struct.pack("<Q", x)

    def build_olean(imports):                  # v2 header + region whose ModuleData.imports is `imports`
        blob = b""

        def add(payload):
            nonlocal blob
            addr = base + 96 + len(blob)
            blob += payload + bytes(-len(payload) % 8)
            return addr

        obj = lambda tag, cs_sz, other, payload=b"": add(struct.pack("<iHBB", 0, cs_sz, other, tag) + payload)
        array = lambda ptrs: obj(246, 1, 0, word(len(ptrs)) + word(len(ptrs)) + b"".join(map(word, ptrs)))

        def name(text):
            ptr = 1                           # Name.anonymous
            for part in text.split("."):
                data = part.encode() + b"\0"
                ptr = obj(1, 32, 2, word(ptr) + word(obj(249, 1, 0, word(len(data)) * 2 + word(len(part)) + data)) + word(0))
            return ptr

        entries = [obj(0, 24, 1, word(name(m)) + bytes(5)) for m in imports]
        empty = array([])
        root = obj(0, 56, 5, word(array(entries)) + word(empty) * 4 + b"\x01" + bytes(7))
        return b"olean\x02\x00" + b"4.36.0".ljust(33, b"\0") + b"abcde01234" * 4 + word(base) + word(root) + blob

    def status(*argv):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return main(argv)

    with TemporaryDirectory() as temp:
        root = Path(temp)
        for module, imports in (("A", ["B"]), ("B", ["C"]), ("C", []), ("D", ["C", "Ext"])):
            (root / f"{module}.olean").write_bytes(build_olean(imports))
        r = scan(root, 10)
        assert (r["modules"], r["edges"], r["missing"], r["cycle"], r["max_chain"]) == (4, 4, ["Ext"], False, 3)
        assert [t["module"] for t in r["top"]] == ["C", "B", "Ext"] and status(str(root)) == 0
        for module, imports in (("X", ["Y"]), ("Y", ["X"])):
            (root / f"{module}.olean").write_bytes(build_olean(imports))
        assert scan(root, 10)["cycle_modules"] == ["X", "Y"] and status(str(root)) == 1
        (root / "bad.olean").write_bytes(b"olean\x09" + bytes(100))
        assert scan(root, 10)["unreadable"] == [{"path": "bad.olean", "code": "unsupported_version"}] and status(str(root)) == 1
        (root / "empty").mkdir()
        for argv in ((str(root / "empty"),), (str(root / "absent"),)):
            try:
                status(*argv)
            except SystemExit as exc:
                assert exc.code == 2, argv
            else:
                raise AssertionError(f"expected exit 2: {argv}")
    print("self-test passed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", nargs="?", type=Path, help="directory scanned recursively for .olean files")
    parser.add_argument("--top", type=int, default=10, help="most imported modules to list (default 10)")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument("--self-test", action="store_true", help="build synthetic .olean modules and check the DAG")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if args.root is None or args.top < 1:
        parser.error("provide a directory and --top >= 1")
    if not args.root.is_dir():
        parser.error(f"not a directory: {args.root}")
    try:
        result = scan(args.root, args.top)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2) if args.json else markdown(result))
    return 1 if result["cycle"] or result["unreadable"] else 0


if __name__ == "__main__":
    sys.exit(main())
