#!/usr/bin/env python3
"""Rank the heaviest declarations of one lean4export NDJSON v3.1.0 file by reachable `ie` nodes.

The cost of a top-level declaration (`axiom` / `def` / `thm` / `opaque` / `quot`, or a whole
`inductive` block) is the number of distinct expression nodes reachable from its type, value and
recursor-rule roots. The walk is iterative, so a deep chain cannot overflow the stack.
Exit status: 0 = done, 2 = unreadable file or malformed input.
"""

import argparse
from itertools import chain
import json
from pathlib import Path
import subprocess
import sys
import tempfile


# Only these fields in expression records refer to other expressions.
CHILDREN = {
    "app": ("fn", "arg"), "lam": ("type", "body"), "forallE": ("type", "body"),
    "const": (), "bvar": (), "letE": ("type", "value", "body"), "proj": ("struct",),
    "sort": (), "natVal": (), "strVal": (), "mdata": ("expr",),
}
KINDS = ("axiom", "quot", "def", "thm", "opaque")  # single declarations; `inductive` is a block


def dotted(names, idx):
    """Dotted name for a name index; 0 is the anonymous root and is never exported."""
    parts = []
    while idx:
        if len(parts) >= len(names) or idx not in names:
            raise ValueError(f"undefined or cyclic name ID {idx!r}")
        idx, seg = names[idx]
        parts.append(seg)
    return ".".join(reversed(parts))


def declaration(tag, data, names):
    """(name, expression roots) of one top-level declaration; an inductive block counts as a whole."""
    if tag == "inductive":
        roots = [member["type"] for group in ("types", "ctors", "recs") for member in data[group]]
        roots += [rule["rhs"] for rec in data["recs"] for rule in rec["rules"]]
        return ", ".join(dotted(names, t["name"]) for t in data["types"]), roots
    if tag not in KINDS:
        raise ValueError(f"unknown declaration {tag!r}")
    roots = [data["type"]] + ([data["value"]] if tag in ("def", "thm", "opaque") else [])
    return dotted(names, data["name"]), roots


def reachable(roots, exprs):
    """Number of distinct expression IDs reachable from `roots`; every node is visited once."""
    seen, stack = set(), list(roots)
    while stack:
        idx = stack.pop()
        if idx not in seen:
            seen.add(idx)
            stack.extend(exprs[idx])
    return len(seen)


def scan(lines):
    """Rank the declarations of one file: dicts with `reachable_ie`, `share` and `rank`, heaviest first."""
    names, exprs, decls, header = {}, {}, [], False
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            if not isinstance(rec, dict):
                raise ValueError("expected an object")
            if not header:
                if set(rec) != {"meta"} or rec["meta"]["format"]["version"] != "3.1.0":
                    raise ValueError("expected a v3.1.0 meta header")
                header = True
            elif {"in", "il", "ie"} & rec.keys():
                table, = {"in", "il", "ie"} & rec.keys()
                tag, = rec.keys() - {table}
                idx = rec[table]
                if table == "in":
                    if type(idx) is not int or idx in names:
                        raise ValueError(f"invalid or duplicate name ID {idx!r}")
                    names[idx] = (rec[tag]["pre"], str(rec[tag]["i" if tag == "num" else "str"]))
                elif table == "ie":
                    if type(idx) is not int or idx < 0 or idx in exprs:
                        raise ValueError(f"invalid or duplicate expression ID {idx!r}")
                    exprs[idx] = tuple(rec[tag][k] for k in CHILDREN[tag])
            else:
                tag, = rec
                decls.append((tag, *declaration(tag, rec[tag], names), number))
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"line {number}: {exc}") from exc
    if not header:
        raise ValueError("missing meta header")
    refs = chain(((f"expression {idx}", kids) for idx, kids in exprs.items()),
                 ((f"declaration {name}", roots) for _, name, roots, _ in decls))
    for owner, ids in refs:
        bad = [idx for idx in ids if type(idx) is not int or idx not in exprs]
        if bad:
            raise ValueError(f"{owner} references undefined expression ID {bad[0]!r}")
    total = len(exprs)
    rows = [{"kind": kind, "name": name, "line": line, "reachable_ie": reachable(roots, exprs)}
            for kind, name, roots, line in decls]
    rows.sort(key=lambda row: -row["reachable_ie"])  # stable: ties keep file order
    for rank, row in enumerate(rows, 1):
        row.update(rank=rank, share=row["reachable_ie"] / total if total else 0.0)
    return {"total_ie": total, "total_decls": len(rows), "declarations": rows}


def markdown(report):
    lines = [f"=== {report['file']} ===",
             f"declarations: {report['total_decls']}   ie records: {report['total_ie']}   "
             f"top {len(report['declarations'])} by reachable ie nodes", "",
             "| # | Kind | Name | Line | Reachable ie | Share |", "| ---: | --- | --- | ---: | ---: | ---: |"]
    for row in report["declarations"]:
        name = row["name"].replace("|", "\\|").replace("\n", " ").replace("\r", " ")
        lines.append(f"| {row['rank']} | {row['kind']} | {name} | {row['line']} | "
                     f"{row['reachable_ie']} | {row['share']:.2%} |")
    return "\n".join(lines)


def self_test():
    meta = {"meta": {"format": {"version": "3.1.0"}}}
    records = [
        meta, {"in": 1, "str": {"pre": 0, "str": "Shared"}}, {"in": 2, "str": {"pre": 0, "str": "Ind"}},
        {"in": 3, "str": {"pre": 2, "str": "mk"}}, {"in": 4, "str": {"pre": 0, "str": "Aaa"}},
        {"in": 5, "num": {"pre": 2, "i": 1}}, {"il": 1, "succ": 0},
        {"ie": 0, "sort": 1}, {"ie": 1, "app": {"fn": 0, "arg": 0}}, {"ie": 2, "app": {"fn": 1, "arg": 1}},
        {"ie": 3, "mdata": {"expr": 0, "data": 2}}, {"def": {"name": 1, "levelParams": [], "type": 2, "value": 3}},
        {"inductive": {"types": [{"name": 2, "type": 0}, {"name": 5, "type": 0}], "ctors": [{"name": 3, "type": 1}],
                       "recs": [{"name": 4, "type": 0, "rules": [{"ctor": 3, "nfields": 0, "rhs": 3}]}]}},
        {"thm": {"name": 4, "levelParams": [], "type": 3, "value": 1}},
        {"axiom": {"name": 1, "levelParams": [], "isUnsafe": False, "type": 1}},
    ]
    # Shared nodes count once per declaration; an inductive block is one entry; ties keep file order
    # ("Aaa" sorts before "Ind, Ind.1", so sorting by name would change the table).
    rows = scan(map(json.dumps, records))["declarations"]
    assert [(r["rank"], r["kind"], r["name"], r["line"], r["reachable_ie"], r["share"]) for r in rows] == [
        (1, "def", "Shared", 12, 4, 1.0), (2, "inductive", "Ind, Ind.1", 13, 3, 0.75),
        (3, "thm", "Aaa", 14, 3, 0.75), (4, "axiom", "Shared", 15, 2, 0.5)]
    table = markdown({"file": "case.ndjson", "total_ie": 4, "total_decls": 4, "declarations": rows[:2]})
    assert table.splitlines() == [
        "=== case.ndjson ===", "declarations: 4   ie records: 4   top 2 by reachable ie nodes", "",
        "| # | Kind | Name | Line | Reachable ie | Share |", "| ---: | --- | --- | ---: | ---: | ---: |",
        "| 1 | def | Shared | 12 | 4 | 100.00% |", "| 2 | inductive | Ind, Ind.1 | 13 | 3 | 75.00% |"]
    # A 50,000-deep chain is far beyond the recursion limit.
    depth = 50000
    deep = [json.dumps(meta), json.dumps({"in": 1, "str": {"pre": 0, "str": "Deep"}}), json.dumps({"ie": 0, "sort": 0})]
    deep += [json.dumps({"ie": i, "app": {"fn": i - 1, "arg": 0}}) for i in range(1, depth)]
    deep.append(json.dumps({"axiom": {"name": 1, "levelParams": [], "isUnsafe": False, "type": depth - 1}}))
    assert scan(deep)["declarations"] == [{"kind": "axiom", "name": "Deep", "line": depth + 3,
                                           "reachable_ie": depth, "rank": 1, "share": 1.0}]
    # Malformed input exits with 2: a file without the header, then bad fragments after a valid file.
    good = "".join(json.dumps(rec) + "\n" for rec in records)
    bad = ["not json\n", json.dumps(meta) + "\n", json.dumps({"ie": 0, "sort": 0}) + "\n",
           json.dumps({"ie": 4, "app": {"fn": 0, "arg": 9}}) + "\n",
           json.dumps({"axiom": {"name": 1, "type": 9}}) + "\n", json.dumps({"opaque": {"name": 1}}) + "\n"]

    def run(*args):
        return subprocess.run([sys.executable, str(Path(__file__).resolve()), *map(str, args)],
                              capture_output=True, text=True)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "case.ndjson"
        for prefix, text in [("", '{"def": {}}\n')] + [(good, text) for text in bad]:
            path.write_text(prefix + text, encoding="utf-8")
            assert run(path).returncode == 2, text
        path.write_text(good, encoding="utf-8")
        assert run(path).returncode == 0 and run(path, "--top", -1).returncode == 2
        assert run().returncode == 2 and run(path.parent / "missing.ndjson").returncode == 2
        out = run(path, "--top", "2", "--json")
        assert out.returncode == 0 and len(json.loads(out.stdout)["declarations"]) == 2
    print("self-test passed")


def main():
    sys.stdout.reconfigure(errors="backslashreplace")  # names may not fit a GBK console
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", help="lean4export NDJSON v3.1.0 file")
    parser.add_argument("--top", type=int, default=20, metavar="N", help="rows to show (default: 20)")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of Markdown")
    parser.add_argument("--self-test", action="store_true", help="run built-in checks")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.path is None or args.top < 0:
        parser.error("provide an NDJSON file path and a non-negative --top")
    try:
        with args.path.open(encoding="utf-8-sig") as stream:
            report = {"file": str(args.path), **scan(stream)}
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    report["declarations"] = report["declarations"][:args.top]
    print(json.dumps(report, indent=2) if args.json else markdown(report))


if __name__ == "__main__":
    main()
