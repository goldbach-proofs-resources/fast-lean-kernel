#!/usr/bin/env python3
"""Check table references in a lean4export 3.1.0 NDJSON stream."""

import argparse
import json
from pathlib import Path


TABLE_TAGS = {
    "in": {"str", "num"},
    "il": {"succ", "param", "max", "imax"},
    "ie": {"bvar", "sort", "const", "app", "lam", "forallE", "letE", "proj",
           "natVal", "strVal", "mdata"},
}
DECLS = {"def", "opaque", "thm", "axiom", "quot", "inductive"}


def array(value):
    if not isinstance(value, list):
        raise ValueError("expected a JSON array")
    return value


def integer(value):
    if type(value) is not int or not 0 <= value < 2 ** 64:
        raise ValueError(f"expected an unsigned 64-bit ID, got {value!r}")
    return value


def unique_fields(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON field {key!r}")
        obj[key] = value
    return obj


class ReferenceCheck:
    def __init__(self):
        self.seen = {"in": {0}, "il": {0}, "ie": set()}

    def require(self, table, value):
        if integer(value) not in self.seen[table]:
            raise ValueError(f"undefined {table} ID {value}")

    def fields(self, obj, table, *keys):
        for key in keys:
            self.require(table, obj[key])

    def names(self, obj, key):
        for name in array(obj[key]):
            self.require("in", name)

    def payload(self, tag, obj):
        if tag in ("str", "num"):
            self.fields(obj, "in", "pre")
        elif tag in ("sort", "succ"):
            self.require("il", obj)
        elif tag == "param":
            self.require("in", obj)
        elif tag in ("max", "imax"):
            if len(array(obj)) != 2:
                raise ValueError(f"{tag} requires two levels")
            for level in obj:
                self.require("il", level)
        elif tag == "const":
            self.fields(obj, "in", "name")
            for level in array(obj["us"]):
                self.require("il", level)
        elif tag == "app":
            self.fields(obj, "ie", "fn", "arg")
        elif tag in ("lam", "forallE", "letE"):
            self.fields(obj, "in", "name")
            self.fields(obj, "ie", "type", "body")
            if tag == "letE":
                self.fields(obj, "ie", "value")
        elif tag == "proj":
            self.fields(obj, "in", "typeName")
            self.fields(obj, "ie", "struct")
        elif tag == "mdata":
            self.fields(obj, "ie", "expr")
        # bvar, natVal and strVal contain literals, with no table references.

    def declaration(self, tag, obj):
        self.fields(obj, "in", "name")
        self.names(obj, "levelParams")
        self.fields(obj, "ie", "type")
        if tag in ("def", "thm", "opaque"):
            self.fields(obj, "ie", "value")
        if tag in ("def", "thm", "opaque", "types", "recs"):
            self.names(obj, "all")
        if tag == "types":
            self.names(obj, "ctors")
        elif tag == "ctors":
            self.fields(obj, "in", "induct")
        elif tag == "recs":
            for rule in array(obj["rules"]):
                self.fields(rule, "in", "ctor")
                self.fields(rule, "ie", "rhs")

    def record(self, obj):
        tables = TABLE_TAGS.keys() & obj.keys()
        if len(tables) == 1 and len(obj) == 2:
            table = tables.pop()
            tag, = obj.keys() - {table}
            if tag not in TABLE_TAGS[table]:
                raise ValueError(f"unknown {table} tag {tag}")
            idx = integer(obj[table])
            if idx in self.seen[table]:
                raise ValueError(f"duplicate {table} ID {idx}")
            self.payload(tag, obj[tag])
            self.seen[table].add(idx)
        elif len(obj) == 1 and obj.keys() <= DECLS:
            tag, = obj
            if tag == "inductive":
                for group in ("types", "ctors", "recs"):
                    for item in array(obj[tag][group]):
                        self.declaration(group, item)
            else:
                self.declaration(tag, obj[tag])
        else:
            raise ValueError("unknown record shape")


def validate(lines):
    checker = ReferenceCheck()
    count = 0
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line, object_pairs_hook=unique_fields)
            if not isinstance(record, dict):
                raise ValueError("expected a JSON object")
            if count == 0:
                if set(record) != {"meta"} or record["meta"]["format"]["version"] != "3.1.0":
                    raise ValueError("expected a lean4export 3.1.0 meta header")
            else:
                checker.record(record)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"line {number}: {exc}") from exc
        count += 1
    if not count:
        raise ValueError("missing meta header")
    return count


def self_test():
    header = '{"meta":{"format":{"version":"3.1.0"}}}'
    lines = [header, '{"sort":0,"ie":0}', '{"in":9,"str":{"pre":0,"str":"T"}}',
             '{"axiom":{"name":9,"type":0,"levelParams":[],"isUnsafe":false}}']
    if validate(lines) != len(lines):
        raise AssertionError("unexpected record count")
    for row, diagnostic in (
        ('{"il":3,"param":2}', "undefined in ID 2"),
        ('{"ie":1,"sort":5}', "undefined il ID 5"),
        ('{"ie":1,"app":{"fn":1,"arg":0}}', "undefined ie ID 1"),
        ('{"ie":0,"sort":0}', "duplicate ie ID 0"),
        ('{"ie":3,"sort":2,"sort":0}', "duplicate JSON field 'sort'"),
        ('{"ie":18446744073709551616,"sort":0}', "expected an unsigned 64-bit ID, got 18446744073709551616"),
    ):
        try:
            validate([*lines, row])
        except ValueError as exc:
            if str(exc) != f"line 5: {diagnostic}":
                raise
        else:
            raise AssertionError(diagnostic)
    print("self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", type=Path, metavar="FILE", help="validate references in file order")
    group.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    try:
        with args.check.open(encoding="utf-8") as stream:
            print(f"Checked {validate(stream)} records.")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{args.check}: {exc}\n")


if __name__ == "__main__":
    main()
