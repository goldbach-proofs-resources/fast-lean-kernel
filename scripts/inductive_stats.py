#!/usr/bin/env python3
"""Summarize inductive blocks across lean4export NDJSON v3.1.0 files."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from bench_parse_throughput import input_files

OTHER_DECLS = {"axiom", "def", "thm", "opaque", "quot"}
TABLE_IDS = {"in", "il", "ie"}

def array(obj, field):
    value = obj[field]
    if not isinstance(value, list):
        raise ValueError(f"{field} must be an array")
    return value


def uint(obj, field):
    value = obj[field]
    if type(value) is not int or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer")
    return value


def flag(obj, field):
    value = obj[field]
    if type(value) is not bool:
        raise ValueError(f"{field} must be a boolean")
    return value


def count_block(block, stats):
    types = array(block, "types")
    if not types:
        raise ValueError("inductive.types cannot be empty")
    stats["blocks"] += 1
    stats["mutual_blocks"] += len(types) > 1
    nested = False
    for group, items in (("types", types), ("ctors", array(block, "ctors")), ("recs", array(block, "recs"))):
        for item in items:
            stats["max_numParams"] = max(stats["max_numParams"], uint(item, "numParams"))
            if group == "ctors":
                stats["max_numFields"] = max(stats["max_numFields"], uint(item, "numFields"))
                continue
            stats["max_numIndices"] = max(stats["max_numIndices"], uint(item, "numIndices"))
            if group == "types":
                if uint(item, "numNested") > 0:
                    nested = True
                stats["reflexive_types"] += flag(item, "isReflexive")
            else:
                stats["k_like_recursors"] += flag(item, "k")
                stats["max_rules"] = max(stats["max_rules"], len(array(item, "rules")))
    stats["nested_blocks"] += nested


def summarize(targets):
    paths = input_files(targets)
    stats = dict.fromkeys(("blocks", "mutual_blocks", "nested_blocks", "reflexive_types", "k_like_recursors",
                           "max_numParams", "max_numIndices", "max_numFields", "max_rules"), 0)
    for path in paths:
        header = False
        with path.open(encoding="utf-8-sig") as lines:
            for number, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise ValueError("expected a JSON object")
                    if not header:
                        if set(record) != {"meta"} or record["meta"]["format"]["version"] != "3.1.0":
                            raise ValueError("expected a v3.1.0 meta header")
                        header = True
                    elif set(record) == {"inductive"}:
                        count_block(record["inductive"], stats)
                    elif "meta" in record:
                        raise ValueError("duplicate meta header")
                    elif not ((len(record) == 2 and len(TABLE_IDS.intersection(record)) == 1)
                              or (len(record) == 1 and record.keys() <= OTHER_DECLS)):
                        raise ValueError("unknown record shape")
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc
        if not header:
            raise ValueError(f"{path}: missing meta header")
    return {"files": len(paths), **stats}


def markdown(stats):
    labels = {"files": "NDJSON files", "blocks": "Inductive blocks", "mutual_blocks": "Mutual blocks",
              "nested_blocks": "Nested blocks", "reflexive_types": "Reflexive types",
              "k_like_recursors": "K-like recursors", "max_numParams": "Maximum numParams",
              "max_numIndices": "Maximum numIndices", "max_numFields": "Maximum constructor numFields",
              "max_rules": "Maximum rules per recursor"}
    lines = ["| Metric | Value |", "| --- | ---: |"]
    lines.extend(f"| {label} | {stats[key]} |" for key, label in labels.items())
    return "\n".join(lines)


def self_test():
    header = {"meta": {"format": {"version": "3.1.0"}}}
    typ = {"numParams": 2, "numIndices": 1, "numNested": 3, "isReflexive": True}
    rec = {"numParams": 1, "numIndices": 4, "k": True, "rules": [{}, {}]}
    block = {"types": [typ, typ], "ctors": [{"numParams": 5, "numFields": 7}], "recs": [rec, rec]}
    simple = {"types": [{**typ, "numNested": 0, "isReflexive": False}], "ctors": [], "recs": []}
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        sub = root / "nested"
        sub.mkdir()
        for path, item in ((root / "a.ndjson", block), (sub / "b.ndjson", simple)):
            path.write_text(json.dumps(header) + "\n" + json.dumps({"inductive": item}), encoding="utf-8")
        assert summarize([root, sub]) == {
            "files": 2, "blocks": 2, "mutual_blocks": 1, "nested_blocks": 1, "reflexive_types": 2,
            "k_like_recursors": 2, "max_numParams": 5, "max_numIndices": 4, "max_numFields": 7, "max_rules": 2,
        }
        invalid = root / "invalid.ndjson"
        invalid.write_text(json.dumps(header) + '\n{"inductive": {}}', encoding="utf-8")
        for path in (invalid, root / "missing"):
            result = subprocess.run([sys.executable, __file__, str(path)], capture_output=True)
            if result.returncode != 2:
                raise AssertionError(f"expected exit 2 for {path}")
    print("self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="*", type=Path, help="NDJSON files or directories (recursive)")
    parser.add_argument("--json", action="store_true", help="print a machine-readable summary")
    parser.add_argument("--self-test", action="store_true", help="run built-in fixture checks")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.targets:
        parser.error("provide at least one file or directory")
    try:
        stats = summarize(args.targets)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(stats, indent=2) if args.json else markdown(stats))


if __name__ == "__main__":
    main()
