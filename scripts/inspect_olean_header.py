#!/usr/bin/env python3
"""Inspect a 64-bit little-endian Lean .olean v1/v2 header and hash the file."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import struct


# After the common six-byte prefix; see Lean src/library/module.cpp (olean_header).
LAYOUTS = {1: struct.Struct("<42sQ"), 2: struct.Struct("<B33s40sQ")}


class HeaderError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def read_exact(stream, count, offset):
    data = stream.read(count)
    if len(data) != count:
        raise HeaderError("truncated_header",
                          f"expected at least {offset + count} bytes, got {offset + len(data)}")
    return data


def field_text(raw, field):
    value, _, padding = raw.partition(b"\0")
    if any(padding):
        raise HeaderError("invalid_text", f"{field} has nonzero bytes after its terminator")
    try:
        text = value.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HeaderError("invalid_text", f"{field} contains invalid UTF-8") from exc
    if text and not text.isprintable():
        raise HeaderError("invalid_text", f"{field} contains a control character")
    return text


def inspect(stream):
    magic = read_exact(stream, 5, 0)
    if magic != b"olean":
        raise HeaderError("bad_magic", f"expected olean, got 0x{magic.hex()}")
    version_byte = read_exact(stream, 1, 5)
    version = version_byte[0]
    if version not in LAYOUTS:
        raise HeaderError("unsupported_version", f"unsupported .olean format version {version}")
    layout = LAYOUTS[version]
    raw = read_exact(stream, layout.size, 6)
    flags = lean_version = None
    if version == 1:
        git_raw, base_addr = layout.unpack(raw)
    else:
        flags, lean_raw, git_raw, base_addr = layout.unpack(raw)
        if flags & ~1:
            raise HeaderError("invalid_flags", f"reserved v2 flags set in 0x{flags:02x}")
        lean_version = field_text(lean_raw, "lean_version")
    git_hash = field_text(git_raw, "git_hash")
    header = magic + version_byte + raw
    digest = hashlib.sha256(header)
    size = len(header)
    while chunk := stream.read(1024 * 1024):
        size += len(chunk)
        digest.update(chunk)
    return {"magic": "olean", "format_version": version, "flags": flags, "lean_version": lean_version,
            "git_hash": git_hash, "base_addr": base_addr, "header_bytes": len(header),
            "file_bytes": size, "sha256": digest.hexdigest()}


def markdown(report):
    def cell(value):
        if value is None:
            return "—"
        return str(value).replace("|", "\\|").replace("\n", " ").replace("\r", " ")

    lines = ["| Field | Value |", "| --- | --- |"]
    for key, value in report.items():
        if key == "error":
            lines.extend(f"| {k} | {cell(v)} |" for k, v in value.items())
        else:
            if key == "base_addr":
                value = f"0x{value:016x}"
            lines.append(f"| {key} | {cell(value)} |")
    return "\n".join(lines)


def self_test():
    # Construct bytes independently of the parser's struct layout.
    address = bytes.fromhex("00 00 11 22 33 44 00 00")
    commit = b"abcde01234" * 4
    v1 = b"olean\x01" + commit + b"\0\0" + address
    v2 = b"olean\x02\x01" + b"4.36.0".ljust(33, b"\0") + commit + address
    payload = b"payload" * 160000
    for header, version, expected_flags, lean in ((v1, 1, None, None), (v2, 2, 1, "4.36.0")):
        report = inspect(BytesIO(header + payload))
        assert (report["format_version"], report["flags"], report["lean_version"]) == (version, expected_flags, lean)
        assert report["git_hash"] == commit.decode() and report["base_addr"] == 0x443322110000
        assert report["header_bytes"] == len(header) and report["file_bytes"] == len(header + payload)
        assert report["sha256"] == hashlib.sha256(header + payload).hexdigest()
        for end in range(len(header)):
            expect_error(header[:end], "truncated_header")
    full = b"olean\x02\x00" + b"v" * 33 + bytes(40) + address
    assert inspect(BytesIO(full))["lean_version"] == "v" * 33
    expect_error(b"bogus", "bad_magic")
    expect_error(b"olean\x03", "unsupported_version")
    expect_error(v2[:6] + b"\x02" + v2[7:], "invalid_flags")
    for bad in (b"\xff", b"a\0b", b"\n"):
        expect_error(v2[:7] + bad.ljust(33, b"\0") + v2[40:], "invalid_text")
    print("self-test passed")


def expect_error(data, code):
    try:
        inspect(BytesIO(data))
    except HeaderError as exc:
        assert exc.code == code, exc
    else:
        raise AssertionError(f"expected {code}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", type=Path, help="input .olean file")
    parser.add_argument("--json", action="store_true", help="print structured JSON")
    parser.add_argument("--self-test", action="store_true", help="test both header versions in memory")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if args.file is None:
        parser.error("provide an .olean file")
    report = {"file": str(args.file)}
    try:
        with args.file.open("rb") as stream:
            report.update(inspect(stream))
        status = 0
    except HeaderError as exc:
        report["error"] = {"code": exc.code, "message": str(exc)}
        status = 1
    except OSError as exc:
        report["error"] = {"code": "file_error", "message": str(exc)}
        status = 2
    print(json.dumps(report, indent=2) if args.json else markdown(report))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
