#!/usr/bin/env python3
"""Count lean4export 3.1.0 records, expression tags and shared expression nodes."""

import argparse
from collections import Counter
import json
from pathlib import Path

from bench_parse_throughput import input_files


# Only these fields in expression records refer to other expressions.
CHILDREN = {
    "app": ("fn", "arg"), "lam": ("type", "body"), "forallE": ("type", "body"),
    "const": (), "bvar": (), "letE": ("type", "value", "body"), "proj": ("struct",),
    "sort": (), "natVal": (), "strVal": (), "mdata": ("expr",),
}


def declaration_roots(tag, data):
    if tag == "inductive":
        for group in ("types", "ctors", "recs"):
            for member in data[group]:
                yield member["type"]
                if group == "recs":
                    for rule in member["rules"]:
                        yield rule["rhs"]
    elif tag in ("axiom", "quot", "def", "opaque", "thm"):
        yield data["type"]
        if tag in ("def", "opaque", "thm"):
            yield data["value"]
    else:
        raise ValueError(f"unknown declaration {tag!r}")


def count_references(refs, degrees, target):
    for idx in refs:
        if type(idx) is not int or idx not in degrees:
            raise ValueError(f"undefined expression ID {idx!r}")
        target[idx] += 1


def ratio(count, total):
    return count / total if total else 0.0


def sharing(degrees):
    shared = sum(value >= 2 for value in degrees.values())
    return {"max_indegree": max(degrees.values(), default=0), "shared_nodes": shared,
            "shared_ratio": ratio(shared, len(degrees))}


def scan(lines):
    counts = {"in": 0, "il": 0, "ie": 0}
    tags = dict.fromkeys(CHILDREN, 0)
    degrees, roots = {}, Counter()
    header = False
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
                continue
            tables = counts.keys() & rec.keys()
            if not tables:
                tag, = rec
                count_references(declaration_roots(tag, rec[tag]), degrees, roots)
                continue
            table, = tables
            tag, = rec.keys() - {table}
            counts[table] += 1
            if table == "ie":
                idx = rec[table]
                if type(idx) is not int or idx < 0 or idx in degrees:
                    raise ValueError(f"invalid or duplicate expression ID {idx!r}")
                count_references((rec[tag][k] for k in CHILDREN[tag]), degrees, degrees)
                degrees[idx] = 0
                tags[tag] += 1
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError(f"line {number}: {exc}") from exc
    if not header:
        raise ValueError("missing meta header")
    result = {"records": counts, "tags": tags, "expression_dag": sharing(degrees)}
    for idx, n in roots.items():
        degrees[idx] += n
    result["including_declarations"] = sharing(degrees)
    return result


def aggregate(reports):
    result = {key: {k: sum(row[key][k] for row in reports) for k in reports[0][key]}
              for key in ("records", "tags")}
    for key in ("expression_dag", "including_declarations"):
        shared = sum(row[key]["shared_nodes"] for row in reports)
        result[key] = {"shared_nodes": shared, "shared_ratio": ratio(shared, result["records"]["ie"]),
                       "max_indegree": max(row[key]["max_indegree"] for row in reports)}
    return result


def markdown(files, total):
    lines = ["| File | in | il | ie | Max DAG indegree | DAG shared | Max incl. decls | Shared incl. decls |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    rows = [*files, {"file": "Total", **total}]
    for row in rows:
        name = row["file"].replace("|", "\\|").replace("\n", " ").replace("\r", " ")
        c, d, a = row["records"], row["expression_dag"], row["including_declarations"]
        lines.append(f"| {name} | {c['in']} | {c['il']} | {c['ie']} | {d['max_indegree']} | "
                     f"{d['shared_nodes']} ({d['shared_ratio']:.2%}) | {a['max_indegree']} | "
                     f"{a['shared_nodes']} ({a['shared_ratio']:.2%}) |")
    lines += ["", "DAG indegree counts expression operand slots. The last two columns also count "
              "declaration type, value and recursor rule references.",
              "", "| Expression tag | Total |", "| --- | ---: |"]
    lines.extend(f"| {tag} | {n} |" for tag, n in total["tags"].items())
    return "\n".join(lines)


def self_test():
    records = [
        {"meta": {"format": {"version": "3.1.0"}}}, {"in": 1, "str": {"pre": 0, "str": "A"}},
        {"il": 8, "succ": 0}, {"sort": 8, "ie": 3}, {"ie": 0, "app": {"fn": 3, "arg": 3}},
        {"ie": 12, "mdata": {"expr": 0, "data": {"expr": 3}}},
        {"axiom": {"name": 1, "levelParams": [], "isUnsafe": False, "type": 0}},
    ]
    row = scan(map(json.dumps, records))
    assert row["records"] == {"in": 1, "il": 1, "ie": 3}
    assert row["tags"] == {k: int(k in ("sort", "app", "mdata")) for k in CHILDREN}
    assert row["expression_dag"] == {"max_indegree": 2, "shared_nodes": 1, "shared_ratio": 1 / 3}
    assert row["including_declarations"]["shared_ratio"] == 2 / 3
    empty = scan([json.dumps(records[0])])
    assert aggregate([row, empty]) == row
    print("self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", type=Path, nargs="*", help="NDJSON files or directories (recursive)")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of Markdown")
    parser.add_argument("--self-test", action="store_true", help="run built-in checks")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.targets:
        parser.error("provide at least one file or directory")
    reports = []
    try:
        for path in input_files(args.targets):
            with path.open(encoding="utf-8-sig") as stream:
                try:
                    reports.append({"file": str(path), **scan(stream)})
                except ValueError as exc:
                    raise ValueError(f"{path}: {exc}") from exc
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    total = aggregate(reports)
    print(json.dumps({"files": reports, "total": total}, indent=2) if args.json else markdown(reports, total))


if __name__ == "__main__":
    main()
