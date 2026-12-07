#!/usr/bin/env python3
"""Read-only viewer of the Compact Region root of a 64-bit little-endian Lean .olean (v1/v2 header).
Reuses inspect_olean_header.py for the header. Layout per Lean `lean.h` / `runtime/compact.cpp` (4.12 ... 4.36):
object header {m_rc:i32, m_cs_sz:u16, m_other:u8, m_tag:u8}; ctors keep their byte size in m_cs_sz with m_other
object fields; arrays and strings are "big": m_size, m_capacity at +8/+16, string m_length at +24, data after.
Pointers are base_addr + header_bytes (+8 for the v1 data_size word) + region offset, 8-byte aligned, or tagged
scalars (ptr & 1). Nothing is executed or relocated.
Usage: python3 scripts/inspect_olean_region.py FILE [--max-depth N] [--json] | --self-test
Exit status: 0 ok, 1 malformed header or region, 2 file error or bad usage.
"""
import argparse, io, json, mmap, os, struct, sys, tempfile
from pathlib import Path
from typing import NamedTuple
import inspect_olean_header

MAX_CTOR_TAG, CHILD_LIMIT, TEXT_LIMIT, MAX_DEPTH = 243, 16, 64, 64
TAGS = {244: "promise", 245: "closure", 246: "array", 247: "struct_array", 248: "scalar_array",
        249: "string", 250: "mpz", 251: "thunk", 252: "task", 253: "ref", 254: "external", 255: "reserved"}

class RegionError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code

class Region(NamedTuple):
    """Compact Region: `data[start:end]` of the file, mapped at address `base`."""
    data: object
    base: int
    start: int
    end: int

    def take(self, off, size, what):
        if off < 0 or size < 0 or self.start + off + size > self.end:
            raise RegionError("truncated_object", f"{what} at region offset {off} needs {size} bytes, region has {self.end - self.start}")
        return self.data[self.start + off:self.start + off + size]

    def word(self, off, what="pointer"):
        return struct.unpack("<Q", self.take(off, 8, what))[0]

def relocate(region, ptr):
    """Region offset of an object pointer; rejects anything that is neither a scalar nor an aligned in-region pointer."""
    off, size = ptr - region.base, region.end - region.start
    if not ptr & 1 and (off < 0 or off >= size or off % 8):
        raise RegionError("bad_pointer", f"0x{ptr:016x} is neither a scalar nor an 8-byte aligned pointer inside the region")
    return off

def children(region, off, count, depth):
    """Summaries of the first CHILD_LIMIT pointers; every pointer is still validated."""
    ptrs = [region.word(off + 8 * i) for i in range(count)]
    out = [node(region, p, depth) for p in ptrs[:CHILD_LIMIT]]
    for p in ptrs[CHILD_LIMIT:]:
        relocate(region, p)
    return out + ([{"kind": "elided", "count": count - CHILD_LIMIT, "summary": f"... {count - CHILD_LIMIT} more pointers (validated)"}] if count > CHILD_LIMIT else [])

def node(region, ptr, depth):
    """Summary of the scalar or object behind one stored pointer."""
    if ptr & 1:
        return {"kind": "scalar", "value": ptr >> 1, "summary": f"scalar {ptr >> 1}"}
    off = relocate(region, ptr)
    rc, cs_sz, other, tag = struct.unpack("<iHBB", region.take(off, 8, "object header"))
    kind = "ctor" if tag <= MAX_CTOR_TAG else TAGS.get(tag, "unsupported")
    n = {"kind": kind, "tag": tag, "address": ptr, "offset": off, "rc": rc, "cs_sz": cs_sz, "other": other,
         "summary": f"{kind} tag={tag} addr=0x{ptr:016x} off={off} rc={rc} cs_sz={cs_sz} other={other}"}
    if kind == "ctor":
        if cs_sz < 8 + 8 * other or cs_sz % 8:
            raise RegionError("bad_ctor", f"ctor at offset {off} has cs_sz={cs_sz} for {other} object fields")
        region.take(off, cs_sz, "ctor")
        n["scalar_bytes"] = cs_sz - 8 - 8 * other
        n["summary"] += f" scalar_bytes={n['scalar_bytes']}"
        if depth:
            n["fields"] = children(region, off + 8, other, depth - 1)
    elif kind == "array":
        size, capacity = struct.unpack("<QQ", region.take(off + 8, 16, "array size"))
        region.take(off + 24, 8 * size, "array elements")
        n.update(size=size, capacity=capacity, summary=n["summary"] + f" size={size} capacity={capacity}")
        if depth:
            n["elements"] = children(region, off + 24, size, depth - 1)
    elif kind == "string":
        size, capacity, length = struct.unpack("<QQQ", region.take(off + 8, 24, "string size"))
        raw = region.take(off + 32, size, "string data")
        if not size or raw[-1]:
            raise RegionError("bad_string", f"string at offset {off} is not NUL terminated")
        n.update(size=size, capacity=capacity, length=length, text=raw[:-1].decode("utf-8", "replace")[:TEXT_LIMIT])
        n["summary"] += f" size={size} length={length} text={json.dumps(n['text'])}"
    return n

def analyse(stream, data, max_depth):
    """Header fields from `stream` plus a summary of the Compact Region root in `data` (the whole file)."""
    report = inspect_olean_header.inspect(stream)
    start, end = report["header_bytes"], len(data)
    if report["format_version"] == 1:          # v1: data_size word, then the compacted data
        size = Region(data, report["base_addr"], 0, end).word(start, "data_size")
        start, end = start + 8, start + 8 + size
        if end > len(data):
            raise RegionError("truncated_object", f"v1 data_size {size} exceeds the file")
    region = Region(data, report["base_addr"] + start, start, end)
    report.update(region_base=region.base, region_bytes=end - start, root=node(region, region.word(0, "root pointer"), max_depth))
    return report

def run(path, max_depth):
    report = {"file": str(path)}
    try:
        with path.open("rb") as fh:
            data = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) if os.fstat(fh.fileno()).st_size else b""
            report.update(analyse(fh, data, max_depth))
        return report, 0
    except (inspect_olean_header.HeaderError, RegionError) as exc:
        report["error"] = {"code": exc.code, "message": str(exc)}
        return report, 1
    except OSError as exc:
        report["error"] = {"code": "file_error", "message": str(exc)}
        return report, 2

def markdown(report):
    lines = ["| Field | Value |", "| --- | --- |"]
    for key, value in report.items():
        if key != "root":
            rows = value.items() if key == "error" else [(key, f"0x{value:016x}" if key.endswith(("base", "addr")) else value)]
            lines += [f"| {k} | {v} |" for k, v in rows]

    def render(n, indent):
        return ["  " * indent + "- " + n["summary"]] + [l for c in n.get("fields", []) + n.get("elements", []) for l in render(c, indent + 1)]

    if "root" in report:
        lines += ["", "## Root object", "", *render(report["root"], 0)]
    return "\n".join(lines)

def self_test():
    """Synthetic v1/v2 regions built independently of the parser; also checks the exit codes."""
    base = 0x00007F1234000000
    obj = lambda tag, cs_sz, other: struct.pack("<iHBB", 0, cs_sz, other, tag)

    def build(region_base):                    # region bytes (root pointer first) whose pointers are region_base + offset
        blob = b""
        def add(payload):
            nonlocal blob
            blob += payload
            return region_base + 8 + len(blob) - len(payload)
        text = add(obj(249, 1, 0) + struct.pack("<QQQ", 4, 4, 3) + b"abc\0\0\0\0\0")
        inner = add(obj(7, 16, 1) + struct.pack("<Q", 15))
        arr = add(obj(246, 1, 0) + struct.pack("<QQ", 2, 2) + struct.pack("<QQ", inner, 85))
        return struct.pack("<Q", add(obj(0, 32, 2) + struct.pack("<QQ", text, arr) + b"\x01" * 8)) + blob

    v2 = b"olean\x02\x00" + b"4.36.0".ljust(33, b"\0") + b"abcde01234" * 4 + struct.pack("<Q", base)
    v1 = b"olean\x01" + b"abcde01234" * 4 + b"\0\0" + struct.pack("<Q", base)
    parse = lambda data, depth=3: analyse(io.BytesIO(data), data, depth)
    good = build(base + 88)
    r = parse(v2 + good)
    top, arr = r["root"], r["root"]["fields"][1]
    assert r["region_base"] == base + 88 and r["region_bytes"] == len(good) and top["offset"] == len(good) - 32
    assert (top["kind"], top["tag"], top["scalar_bytes"], top["fields"][0]["text"]) == ("ctor", 0, 8, "abc")
    assert (arr["kind"], arr["size"], arr["elements"][0]["fields"][0]["value"], arr["elements"][1]["value"]) == ("array", 2, 7, 42)
    assert "fields" not in parse(v2 + good, 0)["root"] and "elements" not in parse(v2 + good, 1)["root"]["fields"][1]
    v1_region = build(base + 64)
    assert parse(v1 + struct.pack("<Q", len(v1_region)) + v1_region)["root"]["fields"][0]["text"] == "abc"
    assert parse(v2 + struct.pack("<Q", 5))["root"]["value"] == 2
    wide = obj(246, 1, 0) + struct.pack("<QQ", 20, 20) + struct.pack("<20Q", *([85] * 20))
    elements = parse(v2 + struct.pack("<Q", base + 88 + 8) + wide)["root"]["elements"]
    assert [e["kind"] for e in elements] == ["scalar"] * 16 + ["elided"] and elements[-1]["count"] == 4
    for data, code in ((v2 + struct.pack("<Q", base + 88 + len(good) + 8), "bad_pointer"),
                       (v2 + struct.pack("<Q", base + 88 + 12), "bad_pointer"),
                       (v2 + struct.pack("<Q", base + 88 + 8) + obj(0, 4096, 0), "truncated_object"),
                       (v2 + struct.pack("<Q", base + 88 + 8) + obj(249, 1, 0) + struct.pack("<QQQ", 0, 0, 0), "bad_string")):
        try:
            parse(data)
        except (RegionError, inspect_olean_header.HeaderError) as exc:
            assert exc.code == code, exc
        else:
            raise AssertionError(f"expected {code}")
    with tempfile.TemporaryDirectory() as tmp:
        for name, data, status in (("good.olean", v2 + good, 0), ("bad.olean", v2 + struct.pack("<Q", base + 88 + 12), 1)):
            Path(tmp, name).write_bytes(data)
            assert run(Path(tmp, name), 3)[1] == status
        assert run(Path(tmp, "missing.olean"), 3)[1] == 2
    print("self-test passed")

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", nargs="?", help="input .olean file")
    parser.add_argument("--max-depth", type=int, default=3, metavar="N", help=f"levels below the root to expand, 0..{MAX_DEPTH} (default 3)")
    parser.add_argument("--json", action="store_true", help="print structured JSON")
    parser.add_argument("--self-test", action="store_true", help="test synthetic v1/v2 Compact Regions in memory")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if args.file is None or not 0 <= args.max_depth <= MAX_DEPTH:
        parser.error(f"provide an .olean file and --max-depth between 0 and {MAX_DEPTH}")
    report, status = run(Path(args.file), args.max_depth)
    sys.stdout.reconfigure(errors="replace")     # a console code page that cannot encode a character must not crash the tool
    print(json.dumps(report, indent=2) if args.json else markdown(report))
    return status

if __name__ == "__main__":
    raise SystemExit(main())
