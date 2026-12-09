#!/usr/bin/env python3
"""Compile scripts/*.py, check scripts/*.sh syntax, and check local script/document paths in README.md and docs/**/*.md."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import py_compile
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


SUFFIXES = {".py", ".sh", ".bash", ".ps1", ".bat", ".cmd", ".md", ".rst"}
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
SPAN = re.compile(r"(?<![\\`])(`+)(?!`)(.+?)(?<!`)\1(?!`)")
TOKEN = re.compile(r'''"([^"]+)"|'([^']+)'|([^\s"']+)''')


def local_path(text):
    value = text.strip().partition("#")[0].replace("\\", "/")
    if (not value or value.startswith(("/", "~", "-", "$")) or ":" in value
            or any(ch in value for ch in "*?[]{}<>|;&=$")):
        return None
    return value if Path(value).suffix.lower() in SUFFIXES else None


def references(doc):
    fence = ""
    for number, line in enumerate(doc.read_text(encoding="utf-8-sig").splitlines(), 1):
        marker = FENCE.match(line)
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
            continue
        if marker:
            fence = marker[1]
            continue
        for span in SPAN.finditer(line):
            content = span[2].strip()
            # An inline path can include spaces. Command snippets can also contain
            # several paths, optionally quoted, e.g. python scripts/run.py docs/a.md.
            words = [next(part for part in m.groups() if part is not None)
                     for m in TOKEN.finditer(content)]
            paths = [p for word in words if (p := local_path(word))]
            literal = local_path(content)
            if (literal and len(words) > 1 and not local_path(words[0])
                    and re.match(r"^(?:\.{1,2}/|docs/|scripts/|tests/)", literal)):
                paths = [literal]
            for path in paths:
                yield number, path


def resolve(root, doc, value, by_name):
    if value.startswith(("./", "../")):
        candidates = [doc.parent / value]
    else:
        candidates = [doc.parent / value, root / value]
        if "/" not in value and len(by_name[value]) == 1:
            candidates.extend(by_name[value])
    for candidate in candidates:
        full = candidate.resolve()
        if root in full.parents and full.is_file():
            return full.relative_to(root).as_posix()
    return None


def check(root):
    root = root.resolve()
    scripts_dir, docs_dir = root / "scripts", root / "docs"
    if not scripts_dir.is_dir() or not docs_dir.is_dir():
        raise ValueError(f"expected scripts/ and docs/ under {root}")
    docs = sorted(docs_dir.rglob("*.md"))
    readme = root / "README.md"
    if readme.is_file():
        docs = [readme, *docs]
    py_scripts = sorted(scripts_dir.glob("*.py"))
    sh_scripts = sorted(scripts_dir.glob("*.sh"))
    by_name = defaultdict(list)
    if readme.is_file():
        by_name[readme.name].append(readme)
    for directory in (scripts_dir, docs_dir):
        for path in directory.rglob("*"):
            if path.suffix.lower() in SUFFIXES and path.is_file():
                by_name[path.name].append(path)

    errors = []
    with TemporaryDirectory() as temp:
        for script in py_scripts:
            try:
                py_compile.compile(str(script), cfile=str(Path(temp) / "check.pyc"), doraise=True)
            except py_compile.PyCompileError as exc:
                errors.append({"script": script.relative_to(root).as_posix(), "error": str(exc)})
    bash_bin = shutil.which("bash")
    if bash_bin is not None:
        for script in sh_scripts:
            if os.name == "nt":
                script_bytes = script.read_bytes().replace(b"\r\n", b"\n")
                proc = subprocess.run(
                    [bash_bin, "-n"],
                    input=script_bytes,
                    shell=False, capture_output=True,
                )
                stderr_txt = (proc.stderr or b"").decode("utf-8", errors="replace")
                stdout_txt = (proc.stdout or b"").decode("utf-8", errors="replace")
            else:
                proc = subprocess.run(
                    [bash_bin, "-n", str(script)],
                    shell=False, capture_output=True, text=True, errors="replace",
                )
                stderr_txt = proc.stderr or ""
                stdout_txt = proc.stdout or ""
            if proc.returncode != 0:
                err = (stderr_txt or stdout_txt or "bash -n failed").strip()
                lines = [ln for ln in err.splitlines() if ln.strip() and not ln.strip().startswith("wsl:")]
                msg = "\n".join(lines) if lines else err
                errors.append({"script": script.relative_to(root).as_posix(), "error": msg})

    present, missing = [], []
    for doc in docs:
        for number, target in references(doc):
            item = {"doc": doc.relative_to(root).as_posix(), "line": number, "target": target}
            resolved = resolve(root, doc, target, by_name)
            if resolved is None:
                missing.append(item)
            else:
                present.append({**item, "resolved": resolved})
    return {
        "scripts_checked": len(py_scripts) + len(sh_scripts),
        "python_scripts_checked": len(py_scripts),
        "shell_scripts_checked": len(sh_scripts),
        "docs_checked": len(docs),
        "syntax_errors": errors,
        "present": present,
        "missing": missing,
        "healthy": not (errors or missing),
    }


def render(report):
    print(
        f"{report['scripts_checked']} scripts "
        f"({report['python_scripts_checked']} Python, {report['shell_scripts_checked']} shell), "
        f"{len(report['syntax_errors'])} syntax errors"
    )
    print(f"{report['docs_checked']} documents, {len(report['present'])} resolved references, "
          f"{len(report['missing'])} missing references")
    for entry in report["syntax_errors"]:
        print(f"{entry['script']}: {entry['error']}")
    for entry in report["missing"]:
        print(f"{entry['doc']}:{entry['line']}: missing {entry['target']}")


def self_test():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        scripts, docs = root / "scripts", root / "docs"
        scripts.mkdir()
        docs.mkdir()
        script = scripts / "check.py"
        script.write_text("raise RuntimeError('must never execute')\n", encoding="utf-8")
        sh_script = scripts / "helper.sh"
        sh_script.write_text("#!/usr/bin/env bash\nset -euo pipefail\necho ok\n", encoding="utf-8")
        (docs / "guide one.md").touch()
        doc = docs / "index.md"
        doc.write_text('`python scripts/check.py` and `./guide one.md#intro`\n'
                       '`https://example.org/remote.md` and `scripts/*.py`\n'
                       '```text\n`missing-example.md`\n```\n', encoding="utf-8")
        readme = root / "README.md"
        readme.write_text("See `docs/index.md` and `scripts/helper.sh`.\n", encoding="utf-8")
        report = check(root)
        assert report["healthy"] and len(report["present"]) == 4 and report["docs_checked"] == 3
        assert report["python_scripts_checked"] == 1 and report["shell_scripts_checked"] == 1
        assert not list(root.rglob("*.pyc"))
        script.write_text("if :\n", encoding="utf-8")
        sh_script.write_text("#!/usr/bin/env bash\nif [ 1 -eq 1 ; then\n", encoding="utf-8")
        doc.write_text("`docs/absent.md`\n", encoding="utf-8")
        readme.write_text("Broken `docs/ghost.md`\n", encoding="utf-8")
        report = check(root)
        assert not report["healthy"]
        err_scripts = {e["script"] for e in report["syntax_errors"]}
        assert "scripts/check.py" in err_scripts
        if shutil.which("bash") is not None:
            assert "scripts/helper.sh" in err_scripts
        assert {"doc": "docs/index.md", "line": 1, "target": "docs/absent.md"} in report["missing"]
        assert {"doc": "README.md", "line": 1, "target": "docs/ghost.md"} in report["missing"]
    print("self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="repository root (default: repository containing this script)")
    parser.add_argument("--json", action="store_true", help="include each reference in JSON output")
    parser.add_argument("--self-test", action="store_true", help="run isolated regression checks")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    try:
        report = check(args.root)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        render(report)
    return int(not report["healthy"])


if __name__ == "__main__":
    sys.exit(main())
