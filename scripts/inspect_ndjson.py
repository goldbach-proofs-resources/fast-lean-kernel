#!/usr/bin/env python3
"""Structural health check and declaration viewer for one lean4export NDJSON v3.1.0 file.

Usage:
  python3 scripts/inspect_ndjson.py FILE                 # summary: `meta` header, Name / Level / Expr totals,
                                                        # declarations per kind, isUnsafe / partial / numNested > 0 lists
  python3 scripts/inspect_ndjson.py FILE --decl NAME [--max-depth N] [--max-nodes N] [--json]

`--decl NAME` matches a dotted name exactly (an inductive type / constructor / recursor name selects
its whole `inductive` block; a name defined twice is printed twice). Expressions are expanded as
trees: a head ending in ` ...` hides the children cut off by `--max-depth` / `--max-nodes`; children
keep the record's field order (app: fn, arg; lam / forallE: binder type, body; letE: type, value,
body). `--json` prints the same report as JSON.

Exit status: 0 = done, 1 = malformed content (invalid UTF-8 / JSON, or a record that does not fit
the v3.1.0 layout), 2 = FILE cannot be read or --decl matches nothing.
"""
import argparse, json, sys
from pathlib import Path

DECL_KINDS = ("axiom", "def", "thm", "opaque", "quot", "inductive")
TABLES = {"in": "names", "il": "levels", "ie": "exprs"}   # id key of a table record -> its table
PARTS = ("types", "ctors", "recs")                        # entry lists packed in one `inductive` record
NESTED = PARTS + ("rules",)                               # entry lists printed as indented sub-entries
NAME_KEYS = ("name", "levelParams", "all", "ctors", "induct", "ctor")   # fields holding NameIdx values (or a list of them)
EXPR_KEYS = ("type", "value", "rhs")                      # fields holding an ExprIdx
KIDS = {"app": ("fn", "arg"), "lam": ("type", "body"), "forallE": ("type", "body"),
        "letE": ("type", "value", "body"), "proj": ("struct",), "mdata": ("expr",)}   # child ExprIdx of an Expr

def load(path: Path) -> dict:
    """Parse `path`: the tables map an index to its payload, `decls` keeps (line, kind, body) in file order, `meta` is (line, body) or None."""
    doc = {"meta": None, "names": {}, "levels": {}, "exprs": {}, "decls": []}
    try:
        lines = [(no, line) for no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1) if line.strip()]
    except OSError as e:
        print(f"error: cannot read {path}: {e.strerror}", file=sys.stderr)
        sys.exit(2)
    except UnicodeDecodeError as e:
        sys.exit(f"error: {path}: malformed content, not valid UTF-8: {e}")
    try:
        for no, line in lines:
            rec = json.loads(line)
            kind = next((k for k in rec if k in TABLES), None)
            (tag, body), = [(k, v) for k, v in rec.items() if k != kind]
            if kind:   # {"in" | "il" | "ie": index, <tag>: payload}
                table = doc[TABLES[kind]]
                if rec[kind] in table:
                    raise ValueError(f"duplicate `{kind}` index {rec[kind]}")
                table[rec[kind]] = (body["pre"], body["i" if tag == "num" else "str"]) if kind == "in" else (tag, body)
            elif tag in DECL_KINDS and isinstance(body, dict):
                doc["decls"].append((no, tag, body))
            elif tag == "meta":
                doc["meta"] = (no, body)
            else:
                raise ValueError(f"unexpected top-level key `{tag}`")
    except json.JSONDecodeError as e:
        sys.exit(f"error: {path}:{no}: malformed JSON: {e}")
    except (ValueError, TypeError, KeyError, AttributeError) as e:
        sys.exit(f"error: {path}:{no}: malformed record: {e}")
    return doc

def name_str(doc: dict, idx) -> str:
    """Dotted form of a NameIdx (`Nat.succ`, `a.1`); index 0 is `[anonymous]`, an undefined one `<name#N>`."""
    parts = []
    while idx in doc["names"] and len(parts) <= len(doc["names"]):  # the bound also ends a cyclic `pre` chain
        idx, seg = doc["names"][idx]
        parts.append(str(seg))
    return ".".join(reversed(parts)) if parts else "[anonymous]" if idx == 0 else f"<name#{idx}>"

def level_str(doc: dict, idx: int) -> str:
    """Render a LevelIdx: `0`, a parameter name, `succ(..)`, `max(.., ..)` or `imax(.., ..)`."""
    kind, arg = doc["levels"].get(idx, (None, idx))
    if kind is None:
        return "0" if arg == 0 else f"<level#{arg}>"   # index 0 is the implicit `Level::Zero`
    if kind == "param":
        return name_str(doc, arg)
    return f"{kind}({', '.join(level_str(doc, a) for a in (arg if isinstance(arg, list) else [arg]))})"

def expr_head(doc: dict, idx: int) -> tuple:
    """Head line and child ExprIdx list (in record field order) of one ExprIdx."""
    tag, b = doc["exprs"].get(idx, (None, None))
    kids = [b[k] for k in KIDS.get(tag, ())]
    if tag in ("lam", "forallE"):
        return f"{tag} {name_str(doc, b['name'])} ({b['binderInfo']})", kids
    if tag == "const":
        return f"const {name_str(doc, b['name'])} (us [{', '.join(level_str(doc, u) for u in b['us'])}])", kids
    if tag == "letE":
        return f"letE {name_str(doc, b['name'])}" + (" nondep" if b["nondep"] else ""), kids
    if tag == "proj":
        return f"proj {name_str(doc, b['typeName'])}[{b['idx']}]", kids
    if tag is None:
        return f"<expr#{idx}>", kids
    return tag if kids else f"{tag} {level_str(doc, b) if tag == 'sort' else b if tag == 'natVal' else json.dumps(b)[:60]}", kids

def expr_tree(doc: dict, root: int, max_depth: int, max_nodes: int) -> list:
    """`[(depth, head), ...]` pre-order tree view of an ExprIdx; a node cut by `max_depth` or `max_nodes` keeps a bare head plus ` ...`."""
    out, stack = [], [(root, 0)]
    while stack:
        idx, depth = stack.pop()
        head, kids = expr_head(doc, idx)
        cut = depth >= max_depth or len(out) >= max_nodes
        out.append((depth, head + (" ..." if cut and kids else "")))
        if not cut and kids:
            stack += [(k, depth + 1) for k in reversed(kids)]
    return out

def resolve(doc: dict, key: str, value, args):
    """Field value for output: expression root -> {"ie": N, "tree": [...]}, name index -> dotted name, nested entry lists recursively."""
    if key in EXPR_KEYS:
        return {"ie": value, "tree": expr_tree(doc, value, args.max_depth, args.max_nodes)}
    if isinstance(value, list) and value and isinstance(value[0], dict):
        return [{k: resolve(doc, k, v, args) for k, v in item.items()} for item in value]
    if key in NAME_KEYS:
        return [name_str(doc, v) for v in value] if isinstance(value, list) else name_str(doc, value)
    return value

def entry_lines(entry: dict, head: str, pad: str) -> list:
    """Text lines of a resolved declaration or nested entry: `head`, then its fields (expression roots as `key = ie N` + tree), nested lists recursing."""
    def order(k):   # name references, scalars, expression roots, then nested entry lists
        return (k in NESTED, k in EXPR_KEYS, k not in NAME_KEYS, NESTED.index(k) if k in NESTED else k)
    out = [pad + head]
    for k in sorted((k for k in entry if k not in ("name", "decl", "line")), key=order):
        v = entry[k]
        if k in EXPR_KEYS:
            out += [f"{pad}  {k} = ie {v['ie']}"] + [f"{pad}    {'  ' * d}{h}" for d, h in v["tree"]]
        elif isinstance(v, list) and v and isinstance(v[0], dict):
            out += [line for j, item in enumerate(v)
                    for line in entry_lines(item, f"{k}[{j}] {item.get('name', '')}".rstrip(), pad + "  ")]
        else:
            out.append(f"{pad}  {k}: " + (f"[{', '.join(v)}]" if isinstance(v, list) else v if isinstance(v, str) else json.dumps(v)))
    return out

def entries(kind: str, body: dict) -> list:
    """`[(label, entry)]` of a declaration: itself, or every type / ctor / rec of its `inductive` block."""
    if kind != "inductive":
        return [(kind, body)]
    return [(f"{kind}.{part}[{i}]", entry) for part in PARTS for i, entry in enumerate(body[part])]

def summarize(doc: dict, path: Path) -> dict:
    """Health summary: `meta` header fields, table sizes, declarations per kind, and the flagged ones as
    `flag -> [{"decl", "name", "line", "via"}]`: unsafe (`isUnsafe` / `safety: unsafe`), `partial`, or `numNested > 0`."""
    flags = {"isUnsafe": [], "partial": [], "numNested>0": []}
    for no, kind, body in doc["decls"]:
        for label, e in entries(kind, body):
            for flag, via in (("isUnsafe", "isUnsafe" if e.get("isUnsafe") else "safety=unsafe" if e.get("safety") == "unsafe" else ""),
                              ("partial", "safety=partial" if e.get("safety") == "partial" else ""),
                              ("numNested>0", f"numNested={e['numNested']}" if e.get("numNested", 0) > 0 else "")):
                if via:
                    flags[flag].append({"decl": label, "name": name_str(doc, e["name"]), "line": no, "via": via})
    s = {"path": str(path), "meta": {"line": doc["meta"][0] if doc["meta"] else None, "exporter": None, "format": None, "lean": None},
         "tables": {t: len(doc[t]) for t in TABLES.values()},
         "decls": {k: sum(kind == k for _, kind, _ in doc["decls"]) for k in DECL_KINDS}, "flags": flags}
    try:
        meta = doc["meta"][1]
        s["meta"].update(exporter="@".join(filter(None, (meta["exporter"]["name"], meta["exporter"].get("version")))),
                         format=meta["format"]["version"], lean=meta["lean"].get("version"))
    except (TypeError, KeyError, AttributeError):
        pass  # unreadable `meta` header: the three fields stay None and render_summary() prints the warning
    return s

def render_summary(s: dict) -> str:
    """Summary text: one `key=value` line per section, then one line per flagged declaration."""
    out = [f"=== {s['path']} ==="] + [f"{sec}:" + "".join(f" {k}={v if v is not None else '-'}" for k, v in s[sec].items())
                                      for sec in ("meta", "tables", "decls")]
    if s["meta"]["format"] != "3.1.0" or s["meta"]["line"] != 1:
        out[1] += "  [WARN] expected a 3.1.0 `meta` header on line 1"
    for flag, hits in s["flags"].items():
        out += [f"{flag} ({len(hits)}):"] + [f"  {h['decl']} {h['name']}  line {h['line']}  {h['via']}" for h in hits]
    return "\n".join(out)

def main():
    ap = argparse.ArgumentParser(description="Structural health check and declaration viewer for one lean4export NDJSON v3.1.0 file.")
    ap.add_argument("path", type=Path, help="NDJSON v3.1.0 file, e.g. one exported by lean4export")
    ap.add_argument("--decl", metavar="NAME", help="print the declaration NAME (type / value / inductive block) instead of the summary")
    ap.add_argument("--max-depth", type=int, default=6, metavar="N", help="expression nesting kept per tree (default: 6)")
    ap.add_argument("--max-nodes", type=int, default=200, metavar="N", help="expression nodes printed per tree (default: 200)")
    ap.add_argument("--json", action="store_true", help="print the same report as JSON")
    args = ap.parse_args()
    getattr(sys.stdout, "reconfigure", lambda **_: None)(errors="backslashreplace")  # never choke on a non-UTF-8 console
    doc = load(args.path)
    try:
        if args.decl is not None:
            found = [hit for hit in doc["decls"] if any(name_str(doc, e["name"]) == args.decl for _, e in entries(hit[1], hit[2]))]
            if not found:
                print(f"error: no declaration named `{args.decl}` in {args.path}", file=sys.stderr)
                sys.exit(2)
            data = [{"decl": kind, "line": no, **{k: resolve(doc, k, v, args) for k, v in body.items()}} for no, kind, body in found]
            text = "\n".join(line for d in data
                             for line in entry_lines(d, f"{d['decl']} {d.get('name', 'block')}  ({args.path}:{d['line']})", ""))
        else:
            data = summarize(doc, args.path)
            text = render_summary(data)
    except (KeyError, TypeError, IndexError, ValueError, AttributeError, RecursionError) as e:
        sys.exit(f"error: {args.path}: malformed record: {e!r}")
    print(json.dumps(data, indent=2) if args.json else text)

if __name__ == "__main__":
    main()
