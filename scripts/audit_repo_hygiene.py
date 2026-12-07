#!/usr/bin/env python3
"""Read-only pre-release repository hygiene audit (Python 3.11+)."""
import argparse
import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib


CHECKS = ("Cargo dependencies", "Rust unsafe", "Secret patterns", "Python scripts")
IGNORED = {".git", "target", "__pycache__"}
SECRET = re.compile(r"-{5}BEGIN [^\r\n]*?PRIVATE KEY-{5}|AKID[A-Za-z0-9]{20,}")
DEP_TABLES = {"dependencies", "dev-dependencies", "build-dependencies",
              "dev_dependencies", "build_dependencies"}
BANNED = {"serde", "serde_json"}


def dependencies(doc):
    groups = [doc, doc.get("workspace", {}), *doc.get("target", {}).values()]
    for group in groups:
        for table in DEP_TABLES.intersection(group):
            for name, spec in group[table].items():
                package = spec.get("package", name) if isinstance(spec, dict) else name
                if name in BANNED or package in BANNED:
                    yield name, package


def cargo_findings(source):
    try:
        pending = set(dependencies(tomllib.loads(source)))
    except (tomllib.TOMLDecodeError, AttributeError, TypeError):
        yield 1, "invalid dependency manifest"
        return
    # Locate each parsed dependency at its first complete TOML declaration.
    lines = source.splitlines(keepends=True)
    for number in range(1, len(lines) + 1):
        if not pending:
            break
        try:
            found = pending.intersection(dependencies(tomllib.loads("".join(lines[:number]))))
        except tomllib.TOMLDecodeError:
            continue
        for dep in sorted(found):
            yield number, "forbidden dependency " + next(x for x in dep if x in BANNED)
        pending -= found


# Match literals before interpreting their contents as Rust punctuation or keywords.
RUST = re.compile(r'''//[^\n]*|/\*|\b(?:br|cr|r)(?P<h>\#*)".*?"(?P=h)|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\\n])'|\bunsafe\b''', re.S)
DELIMITER = re.compile(r"/\*|\*/")
MMAP = re.compile(r"\s*\{\s*Mmap\s*::\s*map\s*\(\s*&\s*\w+\s*\)\s*\}")


def rust_findings(source, path):
    pos = 0
    while match := RUST.search(source, pos):
        pos = match.end()
        if match[0] == "/*":
            depth = 1
            for mark in DELIMITER.finditer(source, pos):
                depth += 1 if mark[0] == "/*" else -1
                if depth == 0:
                    pos = mark.end()
                    break
            else:
                break
        elif match[0] == "unsafe":
            if path != "src/kernel/decl.rs" or not MMAP.match(source, pos):
                yield source.count("\n", 0, match.start()) + 1, "unregistered unsafe"


def python_findings(source):
    try:
        tree = ast.parse(source)
        compile(tree, "<audit>", "exec")
    except SyntaxError as error:
        yield error.lineno or 1, "invalid Python syntax"
        return
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "shell":
            if isinstance(node.value, ast.Constant) and node.value.value is True:
                yield node.lineno, "shell=True"


def files(root):
    def unreadable(error):
        raise error

    manifest = root / "Cargo.toml"
    if manifest.resolve() == manifest and manifest.is_file():
        yield manifest
    for folder, suffix in (("src", ".rs"), ("tests", ".rs"), ("scripts", ".py")):
        start = root / folder
        if start.resolve() != start or not start.is_dir():
            continue
        for directory, dirs, names in os.walk(start, onerror=unreadable):
            base = Path(directory)
            dirs[:] = sorted(d for d in dirs if d not in IGNORED and
                             (base / d).resolve() == base / d)
            for name in sorted(names):
                path = base / name
                if path.suffix == suffix and path.resolve() == path and path.is_file():
                    yield path


def audit(root, allowed):
    violations = []
    for file in files(root):
        path = file.relative_to(root).as_posix()
        source = file.resolve().read_text(encoding="utf-8", errors="replace")
        checks = [(CHECKS[2], ((i, "possible hardcoded secret") for i, line in
                               enumerate(source.splitlines(), 1) if SECRET.search(line)))]
        if path == "Cargo.toml":
            checks.append((CHECKS[0], cargo_findings(source)))
        elif path.startswith("src/") and path not in allowed:
            checks.append((CHECKS[1], rust_findings(source, path)))
        elif path.startswith("scripts/"):
            checks.append((CHECKS[3], python_findings(source)))
        for check, hits in checks:
            violations.extend(dict(check=check, path=path, line=n, reason=r) for n, r in hits)
    summary = []
    for name in CHECKS:
        count = sum(v["check"] == name for v in violations)
        summary.append(dict(check=name, status="FAIL" if count else "PASS", findings=count))
    return dict(root=str(root), ok=not violations, checks=summary, violations=violations)


def self_test():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        kernel = root / "src/kernel"
        kernel.mkdir(parents=True)
        (kernel / "decl.rs").write_text("let m = unsafe { Mmap::map(&file) };", encoding="utf-8")
        cases = [(None, "", 0), ("Cargo.toml", '[dependencies]\nserde="1"', 1),
                 ("src/lib.rs", "unsafe fn example() {}", 1),
                 ("tests/test.rs", "// " + "-" * 5 + "BEGIN PRIVATE KEY-----", 1),
                 ("scripts/job.py", "run(shell=True)", 1), ("scripts/job.py", "def (", 1)]
        for name, sample, expected in cases:
            if name:
                file = root / name
                file.parent.mkdir(exist_ok=True)
                file.write_text(sample, encoding="utf-8")
            cmd = [sys.executable, __file__, "--strict", "--json", "--root"]
            result = subprocess.run([*cmd, tmp], capture_output=True)
            if result.returncode != expected or json.loads(result.stdout)["ok"] != (expected == 0):
                raise RuntimeError(f"self-test failed for {name}")
            if name:
                file.unlink()
        if subprocess.run([*cmd, root / "missing"], capture_output=True).returncode != 2:
            raise RuntimeError("missing root accepted")
    print("Self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."), help="repository directory")
    parser.add_argument("--allow-unsafe-file", action="extend", nargs="+", default=[],
                        metavar="RELPATH", help="allow unsafe in these additional Rust files")
    parser.add_argument("--strict", action="store_true", help="exit 1 on findings")
    parser.add_argument("--json", action="store_true", help="emit a JSON report")
    parser.add_argument("--self-test", action="store_true", help="exercise synthetic repositories")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    root = args.root.resolve()
    if not root.is_dir():
        parser.error("--root must be an existing directory")
    allowed = set()
    for entry in map(Path, args.allow_unsafe_file):
        if entry.anchor or ".." in entry.parts:
            parser.error("--allow-unsafe-file requires repository-relative paths")
        allowed.add(entry.as_posix())
    try:
        report = audit(root, allowed)
    except OSError:
        parser.error("could not read repository inputs")
    if args.json:
        print(json.dumps(report, ensure_ascii=False))
    else:
        print("# Repository hygiene audit\n\n| Check | Status | Findings |\n|---|---|---:|")
        for row in report["checks"]:
            print("| {check} | {status} | {findings} |".format(**row))
        if report["violations"]:
            print("\n## Violations (first 20)\n")
            for hit in report["violations"][:20]:
                print("- {path}:{line}: {reason}".format(**hit))
    return int(args.strict and not report["ok"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
