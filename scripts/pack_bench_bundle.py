#!/usr/bin/env python3
"""Reproducible benchmark evidence bundle: deterministic .tar.gz packing and read-only SHA-256 verification.

Usage: python3 scripts/pack_bench_bundle.py pack -o OUT.tar.gz --tag TAG [--commit SHA] [--json] FILE ...
       python3 scripts/pack_bench_bundle.py verify [--json] BUNDLE.tar.gz | --self-test
pack stores every input under its base name plus a manifest.json (tag, commit, per-file bytes and SHA-256); the
archive is byte-reproducible (tar mtime/uid/gid = 0, gzip mtime = 0). verify never extracts: it only reads members.
Exit status: 0 ok, 1 verify found tampering / a missing or unexpected member / an unsafe member, 2 bad usage,
unreadable input or not a readable .tar.gz.
"""
import argparse, gzip, hashlib, io, json, sys, tarfile, zlib
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

MANIFEST = "manifest.json"


def safe_name(name):
    """True for a plain relative member name: no absolute path, no '..', no backslash and no drive colon."""
    return (bool(name) and name not in (".", "..") and not name.startswith("/") and "\\" not in name
            and ":" not in name and ".." not in name.split("/"))


def parse_manifest(raw):
    """manifest.json bytes (None when absent) -> {name: (bytes, sha256)}; ValueError unless it is a manifest from pack()."""
    data = json.loads(raw.decode("utf-8")) if raw is not None else None
    if not isinstance(data, dict) or not isinstance(data.get("files"), list):
        raise ValueError("missing" if raw is None else "expected an object with a 'files' list")
    table = {}
    for entry in data["files"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str) or type(entry.get("bytes")) is not int \
                or entry["bytes"] < 0 or not isinstance(entry.get("sha256"), str):
            raise ValueError("each entry needs name (str), bytes (int >= 0) and sha256 (str)")
        table[entry["name"]] = (entry["bytes"], entry["sha256"])
    return table


def pack(out, tag, commit, files):
    """Write the bundle and return its report; ValueError on an unusable output path, tag or input file."""
    if ".." in out.parts or not tag.strip() or (commit is not None and not commit.strip()):
        raise ValueError("the output path must not contain '..'; --tag and --commit must not be empty")
    payloads, entries = {}, []
    for path in sorted(files, key=lambda path: path.name):
        with open(path, "rb") as fh:
            data = fh.read()
        name = path.name
        if not safe_name(name) or name in payloads or name == MANIFEST:
            raise ValueError(f"cannot pack {path}: unsafe, duplicate or reserved member name {name!r}")
        if path.suffix.lower() == ".json":
            try:
                json.loads(data.decode("utf-8-sig"))
            except ValueError as exc:
                raise ValueError(f"{path} is not valid JSON: {exc}") from exc
        payloads[name] = data
        entries.append({"name": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    manifest = json.dumps({"tag": tag, "commit": commit, "files": entries}, indent=2, sort_keys=True) + "\n"
    payloads[MANIFEST] = manifest.encode("utf-8")
    with open(out, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for name in sorted(payloads):
                info = tarfile.TarInfo(name)
                info.size, info.mtime, info.uid, info.gid = len(payloads[name]), 0, 0, 0
                tar.addfile(info, io.BytesIO(payloads[name]))
    blob = out.read_bytes()
    return {"bundle": str(out), "tag": tag, "commit": commit, "files": entries, "bundle_bytes": len(blob),
            "bundle_sha256": hashlib.sha256(blob).hexdigest()}


def verify(bundle):
    """Read-only check of a bundle -> report dict; ValueError if it is not a readable .tar.gz."""
    problems, found, raw = [], {}, None
    try:
        with tarfile.open(bundle, "r:gz") as tar:
            for member in tar.getmembers():
                if not member.isreg() or not safe_name(member.name):
                    problems.append(f"unsafe member: {member.name}")
                elif member.name in found:
                    problems.append(f"duplicate member: {member.name}")
                else:
                    with tar.extractfile(member) as fh:
                        data = fh.read()
                    found[member.name] = (member.size, hashlib.sha256(data).hexdigest())
                    if member.name == MANIFEST:
                        raw = data
            tar.fileobj.read()          # reach the end of the stream so gzip checks its CRC and trailer
    except (tarfile.TarError, OSError, EOFError, zlib.error) as exc:   # truncated or corrupt gzip / tar input
        raise ValueError(f"not a readable .tar.gz: {exc}") from exc
    try:
        manifest = parse_manifest(raw)
    except ValueError as exc:
        manifest = {}
        problems.append(f"{MANIFEST} is unusable: {exc}")
    for name, expected in sorted(manifest.items()):
        if name not in found:
            problems.append(f"{name}: listed in the manifest but missing from the bundle")
        elif found[name] != expected:
            problems.append(f"{name}: content does not match the manifest")
    problems += [f"{name}: in the bundle but not in the manifest" for name in sorted(set(found) - set(manifest) - {MANIFEST})]
    return {"bundle": str(bundle), "ok": not problems, "files": len(manifest), "problems": problems}


def text_report(mode, report):
    """Human-readable pack summary or verify verdict."""
    if mode == "pack":
        head = (f"tag: {report['tag']}  commit: {report['commit'] or '-'}  files: {len(report['files'])}  "
                f"bundle: {report['bundle_bytes']} bytes  sha256: {report['bundle_sha256']}")
        rows = [f"- {f['name']}  {f['bytes']} bytes  {f['sha256']}" for f in report["files"]]
    else:
        verdict = "PASS" if report["ok"] else f"FAIL ({len(report['problems'])} problem(s))"
        head, rows = f"files in manifest: {report['files']}  result: {verdict}", [f"- {p}" for p in report["problems"]]
    return "\n".join([f"=== Bench Bundle {mode.title()} ({report['bundle']}) ===", head, ""] + rows)


def self_test():
    """Same inputs pack to identical bytes; verify rejects tampering, traversal, symlinks and bad bundles."""
    def run(*argv):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            try:
                return main(argv)
            except SystemExit as exc:
                return exc.code

    def repack(src, dst, change):      # "name" edits a member, "-name" drops it, "+name" adds one, "+sym" adds a symlink
        with tarfile.open(src, "r:gz") as old, tarfile.open(dst, "w:gz") as new:
            for member in old.getmembers():
                with old.extractfile(member) as fh:
                    data = fh.read()
                if change == "-" + member.name:
                    continue
                if change == member.name:
                    data, member.size = data + b" tampered", len(data) + 9
                new.addfile(member, io.BytesIO(data))
            if change.startswith("+"):
                extra = tarfile.TarInfo("link" if change == "+sym" else change[1:])
                extra.size = 0 if change == "+sym" else 3
                if change == "+sym":
                    extra.type, extra.linkname = tarfile.SYMTYPE, "/etc/passwd"
                new.addfile(extra, io.BytesIO(b"bad"))

    with TemporaryDirectory() as temp:
        root = Path(temp)
        for name, text in (("arena.json", '{"summary": {"bad": {"PASS": 98}}}'), ("profile.json", '{"p50": 0.01}'),
                           ("notes.txt", "bench notes\n"), ("garbage.tar.gz", "not a tar"), ("broken.json", "{")):
            (root / name).write_text(text, encoding="utf-8")
        files = [str(root / name) for name in ("notes.txt", "arena.json", "profile.json")]
        first, other = root / "first.tar.gz", root / "other.tar.gz"
        base = ("pack", "--tag", "demo-1.0", "--commit", "abc1234", *files)
        assert run(*base, "-o", str(first)) == 0 and run(*base, "-o", str(other), "--json") == 0
        assert first.read_bytes() == other.read_bytes() and len(first.read_bytes()) > 0
        assert run("verify", str(first)) == 0 and run("--json", "verify", str(other)) == 0
        before = sorted(item.name for item in root.iterdir())
        for change in ("notes.txt", "-profile.json", "+../evil.txt", "+extra.txt", "+sym", "manifest.json"):
            repack(first, other, change)
            assert run("verify", str(other)) == 1, change
        assert sorted(item.name for item in root.iterdir()) == before          # verify wrote nothing
        blob = first.read_bytes()
        (root / "cut.tar.gz").write_bytes(blob[:120])                                    # truncated gzip stream
        (root / "flip.tar.gz").write_bytes(blob[:60] + bytes([blob[60] ^ 0xFF]) + blob[61:])   # corrupt deflate body
        out = ("pack", "-o", str(root / "x.tar.gz"), "--tag", "t")
        for argv in (("verify", str(root / "garbage.tar.gz")), ("verify", str(root / "cut.tar.gz")), ("verify", str(root / "flip.tar.gz")),
                     ("verify", str(root / "absent.tar.gz")), (*out, str(root / "broken.json")), (*out, *files, files[0]),
                     (*out, str(root / "absent.json")), (*out[:-1], " ", *files), ("pack", "-o", str(root / ".." / "x.tar.gz"), "--tag", "t", *files),
                     (*out,), ()):
            assert run(*argv) == 2, argv
        assert not (root / "x.tar.gz").exists()     # a rejected pack leaves no output behind
    print("self-test passed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    parser.add_argument("--self-test", action="store_true", help="run built-in regression checks")
    sub = parser.add_subparsers(dest="mode", metavar="{pack,verify}")
    packer = sub.add_parser("pack", help="pack evidence files into a reproducible .tar.gz")
    packer.add_argument("-o", "--out", required=True, type=Path, help="bundle to write")
    packer.add_argument("--tag", required=True, help="milestone tag recorded in the manifest")
    packer.add_argument("--commit", help="commit sha recorded in the manifest")
    packer.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="print the result as JSON")
    packer.add_argument("files", nargs="+", type=Path, help="evidence files, stored under their base name")
    checker = sub.add_parser("verify", help="check a bundle against its manifest (read-only)")
    checker.add_argument("bundle", type=Path, help="bundle written by 'pack'")
    checker.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="print the result as JSON")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if args.mode is None:
        parser.error("choose 'pack' or 'verify'")
    try:
        report = pack(args.out, args.tag, args.commit, args.files) if args.mode == "pack" else verify(args.bundle)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2) if args.json else text_report(args.mode, report))
    return 1 if args.mode == "verify" and not report["ok"] else 0


if __name__ == "__main__":
    sys.exit(main())
