#!/usr/bin/env python3
"""Declaration-level DAG profile of one lean4export NDJSON v3.1.0 file (pure Python 3 stdlib).

Every top-level `def` / `thm` / `axiom` / `opaque` / `quot` record is one node, and every
`inductive` record is one atomic node (the whole mutual/nested block). An edge A -> B means a
constant declared by B is referenced by A's type/value, transitively through the shared `ie`
expression table. Dependencies always point at earlier records, so file order is topological.

Usage:
  python3 scripts/analyze_decl_dag.py case.ndjson           # Markdown summary
  python3 scripts/analyze_decl_dag.py case.ndjson --json    # machine-readable report
  python3 scripts/analyze_decl_dag.py --self-test           # verify metrics on built-in DAGs

Exit status: 0 = report printed / self-test passed, 1 = self-test failed, 2 = bad arguments or file.
"""
import argparse, heapq, json, sys
from collections import Counter

CORES = (4, 8, 16, 32)
KINDS = ("def", "thm", "axiom", "opaque", "quot", "inductive")
CHILD_KEYS = ("fn", "arg", "type", "body", "value", "struct", "expr")
SUBEXPR_KEYS = ("app", "lam", "forallE", "letE", "proj", "mdata")

def parse_ndjson(text):
    """Parse NDJSON text into (nodes, kinds, unresolved).

    nodes[i] = {"name", "kind", "constants", "deps"} with deps = sorted indices of earlier nodes;
    kinds = Counter of node kinds; unresolved = references to constants not declared in the file.
    """
    names, reach, owner, nodes, kinds, unresolved = {0: ""}, {}, {}, [], Counter(), 0
    for lineno, line in enumerate(text.split("\n"), 1):   # not splitlines(): it also breaks on U+2028
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            if "in" in rec:
                seg = rec.get("str") or rec["num"]
                names[rec["in"]] = ".".join(filter(None, (names.get(seg["pre"]), str(seg.get("str", seg.get("i"))))))
            elif "ie" in rec:
                kids = []
                for key in SUBEXPR_KEYS:
                    v = rec.get(key)
                    if isinstance(v, dict):
                        kids += [v[k] for k in CHILD_KEYS if k in v]
                direct = {rec["const"]["name"]} if "const" in rec else set()
                reach[rec["ie"]] = frozenset(direct).union(*(reach.get(k, frozenset()) for k in kids))
            elif "meta" not in rec and "il" not in rec:   # `meta` header and `il` levels carry no constants
                kind = next(k for k in KINDS if k in rec)
                body = rec[kind]
                if kind == "inductive":
                    groups = (body["types"], body["ctors"], body["recs"])
                    decl = [x["name"] for g in groups for x in g]
                    roots = [x["type"] for g in groups for x in g]
                    roots += [r["rhs"] for x in body["recs"] for r in (x.get("rules") or [])]
                else:
                    decl, roots = [body["name"]], [body[k] for k in ("type", "value") if k in body]
                nid = len(nodes)
                owner.update((n, nid) for n in decl)
                refs = set().union(*(reach.get(r, frozenset()) for r in roots))
                deps = sorted({owner[r] for r in refs if r in owner and owner[r] != nid})
                unresolved += sum(r not in owner for r in refs)
                kinds[kind] += 1
                nodes.append({"name": names.get(decl[0], "?"), "kind": kind, "constants": len(decl), "deps": deps})
        except (ValueError, KeyError, TypeError, IndexError, StopIteration) as exc:
            raise ValueError(f"line {lineno}: cannot parse record ({exc!r})") from None
    return nodes, kinds, unresolved

def list_schedule(n, deps, height, kids, procs):
    """Makespan (in unit-cost steps) of a greedy critical-path-first list schedule on `procs` cores."""
    indeg = [len(d) for d in deps]
    ready = [(-height[i], i) for i in range(n) if not indeg[i]]
    heapq.heapify(ready)
    steps = 0
    while ready:
        steps += 1
        for _, i in [heapq.heappop(ready) for _ in range(min(procs, len(ready)))]:
            for k in kids[i]:
                indeg[k] -= 1
                if not indeg[k]:
                    heapq.heappush(ready, (-height[k], k))
    return steps

def analyze(deps):
    """Metrics of a DAG given as deps[i] = set of node indices i depends on (all < i)."""
    n = len(deps)
    if any(j >= i for i, d in enumerate(deps) for j in d):
        raise ValueError("dependencies must point at earlier nodes")
    kids = [[] for _ in range(n)]
    for i, d in enumerate(deps):
        for j in d:
            kids[j].append(i)
    level, height = [0] * n, [1] * n
    for i in range(n):                      # forward pass: longest distance from a source
        level[i] = 1 + max((level[j] for j in deps[i]), default=-1)
    for i in range(n - 1, -1, -1):          # backward pass: longest path to a sink (bottom level)
        height[i] = 1 + max((height[k] for k in kids[i]), default=0)
    depth = 1 + max(level, default=-1)
    sched = []
    for p in CORES:
        m = list_schedule(n, deps, height, kids, p)
        sched.append({"cores": p, "makespan": m, "speedup": round(n / m, 4) if m else 0.0})
    return {"nodes": n, "edges": sum(map(len, deps)), "critical_path": depth,
            "max_width": max(Counter(level).values(), default=0),
            "ideal_speedup": round(n / depth, 4) if depth else 0.0, "scheduling": sched}

def render_markdown(rep):
    """Render the report as a GitHub Markdown summary."""
    lines = [f"=== Declaration DAG Profile ({rep['file']}) ===",
             f"nodes: {rep['nodes']}  edges: {rep['edges']}  unresolved constants: {rep['unresolved_constants']}",
             "kinds: " + " ".join(f"{k}={v}" for k, v in rep["kinds"].items()),
             f"critical path (DAG depth): {rep['critical_path']} steps",
             f"max level width (max concurrency): {rep['max_width']}",
             f"ideal speedup (unbounded cores): {rep['ideal_speedup']:.2f}x",
             "", "## Theoretical list-scheduling speedup (unit cost, critical-path-first)", "",
             "| Cores | Makespan (steps) | Speedup |", "|---:|---:|---:|"]
    lines += [f"| {s['cores']} | {s['makespan']} | {s['speedup']:.2f}x |" for s in rep["scheduling"]]
    return "\n".join(lines)

SAMPLE = """{"meta":{"exporter":{"name":"handcrafted","version":"0.1.0"},"format":{"version":"3.1.0"},"lean":{"githash":"generated","version":"4.29.1"}}}
{"in":1,"str":{"pre":0,"str":"Nat"}}
{"in":2,"str":{"pre":1,"str":"zero"}}
{"in":3,"str":{"pre":1,"str":"succ"}}
{"in":4,"str":{"pre":1,"str":"rec"}}
{"in":5,"str":{"pre":1,"str":"add"}}
{"in":6,"str":{"pre":0,"str":"Eq"}}
{"in":7,"str":{"pre":6,"str":"refl"}}
{"in":8,"str":{"pre":6,"str":"rec"}}
{"in":9,"str":{"pre":0,"str":"id"}}
{"in":10,"str":{"pre":0,"str":"two"}}
{"in":11,"str":{"pre":0,"str":"thm1"}}
{"in":12,"str":{"pre":0,"str":"a"}}
{"il":1,"succ":0}

{"ie":0,"sort":0}
{"in":13,"num":{"pre":0,"i":7}}
{"ie":1,"const":{"name":1,"us":[]}}
{"ie":2,"const":{"name":2,"us":[]}}
{"ie":3,"const":{"name":3,"us":[]}}
{"app":{"fn":1,"arg":2},"ie":4}
{"ie":5,"const":{"name":4,"us":[]}}
{"ie":6,"const":{"name":5,"us":[]}}
{"ie":7,"const":{"name":6,"us":[]}}
{"ie":8,"const":{"name":7,"us":[]}}
{"ie":9,"const":{"name":8,"us":[]}}
{"ie":10,"app":{"fn":6,"arg":4}}
{"ie":11,"const":{"name":9,"us":[]}}
{"ie":12,"app":{"fn":11,"arg":10}}
{"ie":13,"const":{"name":10,"us":[]}}
{"ie":14,"app":{"fn":13,"arg":8}}
{"inductive":{"types":[{"name":1,"type":0}],"ctors":[{"name":2,"type":1},{"name":3,"type":1}],"recs":[{"name":4,"type":5,"rules":[{"ctor":2,"nfields":0,"rhs":1}]}]}}
{"def":{"name":5,"type":1,"value":4}}
{"inductive":{"types":[{"name":6,"type":4}],"ctors":[{"name":7,"type":7}],"recs":[{"name":8,"type":9,"rules":[]}]}}
{"def":{"name":9,"type":1,"value":2}}
{"def":{"name":10,"type":1,"value":12}}
{"def":{"name":12,"type":1,"value":3}}
{"thm":{"name":11,"type":14,"value":8}}"""

def self_test():
    """Verify the extractor and the metrics on the built-in NDJSON sample and a hand-computed DAG."""
    nodes, kinds, unresolved = parse_ndjson(SAMPLE)
    got = ([n["name"] for n in nodes], [n["deps"] for n in nodes], dict(kinds), unresolved)
    want = (["Nat", "Nat.add", "Eq", "id", "two", "a", "thm1"], [[], [0], [0], [0], [0, 1, 3], [0], [2, 4]],
            {"def": 4, "inductive": 2, "thm": 1}, 0)
    checks = [(got == want, f"sample extraction: {got}")]
    fan = [set()] * 8 + [{i, (i + 1) % 8} for i in range(8)] + [{8 + i, 8 + (i + 1) % 8} for i in range(8)] + [set(range(16, 24))]
    for label, deps, exp in (("sample", [set(d) for d in want[1]], (7, 9, 4, 4, [4, 4, 4, 4])),
                             ("fan", fan, (25, 40, 4, 8, [7, 4, 4, 4]))):
        r = analyze(deps)
        got = (r["nodes"], r["edges"], r["critical_path"], r["max_width"], [s["makespan"] for s in r["scheduling"]])
        checks.append((got == exp, f"{label} metrics: {got} (want {exp})"))
    for ok, msg in checks:
        print(("ok   " if ok else "FAIL ") + msg)
    return 0 if all(ok for ok, _ in checks) else 1

def main():
    ap = argparse.ArgumentParser(description="Static declaration-DAG parallelism profile of a lean4export NDJSON v3.1.0 file.")
    ap.add_argument("ndjson", nargs="?", help="Path to one .ndjson file (omit with --self-test)")
    ap.add_argument("--json", action="store_true", help="Print a JSON report instead of Markdown")
    ap.add_argument("--self-test", action="store_true", help="Check node/edge/depth/width/schedule metrics on built-in DAGs")
    args = ap.parse_args()
    if args.self_test:
        sys.exit(self_test())
    if not args.ndjson:
        ap.error("ndjson path is required unless --self-test is given")
    try:
        with open(args.ndjson, encoding="utf-8") as fh:
            nodes, kinds, unresolved = parse_ndjson(fh.read())
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(2)
    rep = analyze([set(n["deps"]) for n in nodes])
    rep.update(file=args.ndjson, kinds=dict(kinds), unresolved_constants=unresolved, declarations=nodes)
    print(json.dumps(rep, indent=2) if args.json else render_markdown(rep))

if __name__ == "__main__":
    main()
