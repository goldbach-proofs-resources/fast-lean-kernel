#!/usr/bin/env python3
"""Static dependency slicer for lean4export NDJSON v3.1.0 (pure Python 3 stdlib, no kernel binary).
Keeps the `meta` header, the declarations in the transitive closure of `--decl <name>` (or of the first
`--max-decls N` declarations; every `inductive` block is atomic) and exactly the `in` / `il` / `ie`
records they use, in original order and with original IDs; slicing never introduces a dangling reference.
Usage: python3 scripts/minimize_ndjson.py case.ndjson (--decl NAME | --max-decls N) [-o out.ndjson]
       python3 scripts/minimize_ndjson.py --check case.ndjson     # static dangling-reference check only
       python3 scripts/minimize_ndjson.py --self-test           # exit: 0 ok, 1 dangling refs, 2 bad input
"""
import argparse, json, sys

KINDS = ("def", "thm", "axiom", "opaque", "quot", "inductive")
REF_KEYS = {k: "in" for k in ("pre", "name", "param", "levelParams", "all", "ctors", "induct", "ctor", "typeName")}
REF_KEYS.update({k: "il" for k in ("succ", "max", "imax", "sort", "us")})
REF_KEYS.update({k: "ie" for k in ("fn", "arg", "type", "body", "value", "struct", "expr", "rhs")})

def refs(rec):
    """Yield (table, id) for every in/il/ie reference one record makes (its own definition excluded)."""
    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in REF_KEYS:
                    for x in v if isinstance(v, list) else [v]:
                        if isinstance(x, int) and not isinstance(x, bool):
                            yield REF_KEYS[k], x
                        else:                     # e.g. `ctors` of an inductive block: a list of objects
                            yield from walk(x)
                elif k != "data":          # mdata.data is opaque
                    yield from walk(v)
        elif isinstance(o, list):
            for v in o:
                yield from walk(v)
    yield from walk({k: v for k, v in rec.items() if k not in ("in", "il", "ie", "meta")})

def decl_names(rec):
    """Name ids declared by one top-level declaration record (every name of an inductive block)."""
    body = rec[next(k for k in KINDS if k in rec)]
    return [x["name"] for g in ("types", "ctors", "recs") for x in (body.get(g) or [])] if "inductive" in rec else [body["name"]]

def load(text):
    """Parse NDJSON text into (lines, records) of non-blank lines; raise ValueError on a bad record."""
    lines, records = [], []
    for n, line in enumerate(text.split("\n"), 1):
        if line.strip():
            try:
                rec = json.loads(line)
                if not isinstance(rec, dict) or not any(k in rec for k in ("meta", "in", "il", "ie") + KINDS):
                    raise ValueError("unknown record")
                if any(k in rec for k in KINDS):
                    decl_names(rec)
            except (ValueError, KeyError, TypeError, StopIteration) as exc:
                raise ValueError(f"line {n}: cannot parse record ({exc!r})") from None
            lines.append(line)
            records.append(rec)
    return lines, records

def slice_ndjson(text, decl=None, max_decls=None):
    """Slice `text` to the closure of one declaration (by name) or of the first `max_decls` ones.

    Returns (slice text, stats with *in/*out counts of lines, declarations and in/il/ie records).
    """
    lines, records = load(text)
    defs, reach, names, owner, decls = {"in": {}, "il": {}, "ie": {}}, [], {0: ""}, {}, []
    for i, rec in enumerate(records):
        own = {rec["const"]["name"]} if "const" in rec else set()
        for t, x in refs(rec):
            if x in defs[t]:
                own |= reach[defs[t][x]]
        reach.append(frozenset(own))
        for t in filter(rec.__contains__, defs):
            defs[t][rec[t]] = i
        if "in" in rec:
            seg = rec.get("str") or rec["num"]
            names[rec["in"]] = ".".join(filter(None, (names.get(seg["pre"]), str(seg.get("str", seg.get("i"))))))
        elif any(k in rec for k in KINDS):
            owner.update((n, len(decls)) for n in decl_names(rec))
            decls.append(i)
    deps = []
    for d, i in enumerate(decls):
        rec = records[i]
        mutual = set() if "inductive" in rec else set(rec[next(k for k in KINDS if k in rec)].get("all") or [])
        deps.append({owner[n] for n in set(reach[i]) | mutual if n in owner and owner[n] != d})
    if decl is None:
        seeds = set(range(min(max_decls, len(decls))))
    else:
        seeds = {owner[n] for n, s in names.items() if s == decl and n in owner}
        if not seeds:
            raise LookupError(f"declaration not found: {decl}")
    keep, stack = set(seeds), list(seeds)
    while stack:
        for j in deps[stack.pop()] - keep:
            keep.add(j)
            stack.append(j)
    used, stack = set(), [decls[d] for d in keep]
    seen = set(stack)
    while stack:
        for t, x in refs(records[stack.pop()]):
            j = defs[t].get(x)
            if j is not None and j not in seen:
                seen.add(j)
                used.add(j)
                stack.append(j)
    out = sorted(used | {decls[d] for d in keep} | {i for i, r in enumerate(records) if "meta" in r})
    stats = {"lines_in": len(lines), "lines_out": len(out), "decls_in": len(decls), "decls_out": len(keep)}
    stats.update({f"{t}_in": len(defs[t]) for t in defs})
    stats.update({f"{t}_out": sum(t in records[i] for i in used) for t in defs})
    return "\n".join(lines[i] for i in out) + "\n", stats

def check(text):
    """Static check: list (kind, table, id, line) for every dangling in/il/ie reference and undeclared constant."""
    _, records = load(text)
    defined = {"in": {0}, "il": {0}, "ie": set()}
    problems, consts, declared = [], set(), set()
    for n, rec in enumerate(records, 1):
        for t, x in refs(rec):
            if x not in defined[t]:
                problems.append(("dangling", t, x, n))
        if "const" in rec:
            consts.add(rec["const"]["name"])
        if any(k in rec for k in KINDS):
            declared.update(decl_names(rec))
        for t in filter(rec.__contains__, defined):
            defined[t].add(rec[t])
    return problems + [("undeclared constant", "in", x, 0) for x in sorted(consts - declared)]

SAMPLE = """{"meta":{"exporter":{"name":"handcrafted","version":"0.1.0"},"format":{"version":"3.1.0"},"lean":{"githash":"generated","version":"4.29.1"}}}
{"in":1,"str":{"pre":0,"str":"A"}}
{"in":2,"str":{"pre":1,"str":"mk"}}
{"in":3,"str":{"pre":1,"str":"rec"}}
{"in":4,"str":{"pre":0,"str":"f"}}
{"in":5,"str":{"pre":0,"str":"g"}}
{"in":6,"str":{"pre":0,"str":"h"}}
{"il":1,"succ":0}
{"il":2,"succ":1}
{"ie":0,"sort":1}
{"ie":1,"const":{"name":1,"us":[]}}
{"ie":2,"const":{"name":2,"us":[]}}
{"ie":3,"app":{"fn":1,"arg":2}}
{"ie":4,"const":{"name":3,"us":[]}}
{"ie":5,"const":{"name":4,"us":[]}}
{"ie":6,"const":{"name":5,"us":[]}}
{"ie":7,"app":{"fn":5,"arg":4}}
{"ie":8,"const":{"name":6,"us":[]}}
{"inductive":{"types":[{"name":1,"type":0,"all":[1],"ctors":[2]}],"ctors":[{"name":2,"type":3}],"recs":[{"name":3,"type":4,"rules":[{"ctor":2,"nfields":0,"rhs":1}]}]}}
{"def":{"name":4,"type":1,"value":2}}
{"def":{"name":5,"type":1,"value":7}}
{"def":{"name":6,"type":1,"value":8}}"""

def self_test():
    """Slice the built-in sample by name and by count; verify the closure and the reference check."""
    out, st = slice_ndjson(SAMPLE, decl="g")
    dropped = lambda key: "\n".join(l for l in out.split("\n") if key not in l)
    checks = [(st["decls_out"] == 3 and st["lines_out"] == 17, f"--decl g keeps A, f, g only: {st}"),
              (check(out) == [], f"slice has dangling references: {check(out)}"),
              ('"name":6' not in out and '"name":5' in out, "unrelated decl h dropped, g kept"),
              (all(check(dropped(k)) for k in ('"ie":4,', '"in":3,')), "check misses a dangling ie/in reference"),
              (slice_ndjson(SAMPLE, max_decls=2)[1]["lines_out"] == 13, "--max-decls 2 keeps 13 lines"),
              (slice_ndjson(SAMPLE, max_decls=0)[1]["lines_out"] == 1, "--max-decls 0 keeps the meta header only")]
    for ok, msg in checks:
        print(("ok   " if ok else "FAIL ") + msg)
    return 0 if all(ok for ok, _ in checks) else 1

def main():
    ap = argparse.ArgumentParser(description="Statically slice a lean4export NDJSON v3.1.0 file to a minimal dependency closure.")
    ap.add_argument("ndjson", nargs="?", help="Input .ndjson file (omit with --self-test)")
    ap.add_argument("-o", "--out", help="Write the slice here instead of stdout")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--decl", help="Keep this constant and its transitive dependencies")
    mode.add_argument("--max-decls", type=int, metavar="N", help="Keep the first N declarations and their dependencies")
    mode.add_argument("--check", action="store_true", help="Only run the static dangling-reference check on the input")
    mode.add_argument("--self-test", action="store_true", help="Verify slicing and the reference check on a built-in sample")
    args = ap.parse_args()
    if args.self_test:
        sys.exit(self_test())
    if not args.ndjson or args.max_decls is not None and args.max_decls < 0:
        ap.error("ndjson path is required; --max-decls must be >= 0")
    show = lambda p: f"{p[0]} {p[1]}={p[2]}" + (f" at line {p[3]}" if p[3] else "")
    try:
        with open(args.ndjson, encoding="utf-8") as fh:
            text = fh.read()
        out, stats = (text, None) if args.check else slice_ndjson(text, args.decl, args.max_decls)
        found = check(out)
        new = found if args.check else [p for p in found if p[:3] not in {p[:3] for p in check(text)}]
    except (OSError, ValueError, LookupError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
    if new:
        print("error: " + ("dangling references" if args.check else "slicing introduced dangling references"),
              *map(show, new[:20]), sep="\n", file=sys.stderr)
        sys.exit(1)
    if args.check:
        print(f"ok: no dangling references in {args.ndjson}")
        return
    print(" ".join(f"{k}={v}" for k, v in stats.items()), file=sys.stderr)
    if found:
        print(f"warning: {len(found)} dangling reference(s) already in the input are kept as-is", file=sys.stderr)
    (open(args.out, "wb") if args.out else sys.stdout.buffer).write(out.encode("utf-8"))

if __name__ == "__main__":
    main()
