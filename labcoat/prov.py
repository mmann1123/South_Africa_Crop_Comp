"""labcoat provenance helpers, vendored into <study>/labcoat/prov.py by `lc init`. Stdlib only.

Use from a results-to-paper script:

    import sys; sys.path.insert(0, "labcoat"); import prov
    rows = prov.load("table1")                        # refuses names not in sources.json, files that changed since sources.lock
    n = prov.Numbers()
    n.emit("BestF", source="table1", selector="col=f1; where model==CNN-BiLSTM && level==pixel", fmt="{:.3f}")
    n.emit("GapPts", value=gap * 100, fmt="{:.1f}", sources=["table1"], how="best minus LR, x100")   # derived
    n.write()                                         # numbers file from labcoat/config.json + labcoat/numbers.json
    prov.record_output("paper/figures/fig2.pdf", script=__file__, inputs=["table1"])

Markdown, R Markdown and Quarto manuscripts: write {{BestF}} in the text and run
`python labcoat/prov.py render in.md out.md` before knitting or rendering.

R: source("labcoat/prov.R"). It calls the commands below, so R and Python share one implementation:
    python labcoat/prov.py path NAME                     print the path of a locked source
    python labcoat/prov.py emit SPEC.json                emit and write numbers; prints key<TAB>value lines
    python labcoat/prov.py record OUT SCRIPT [INPUT...]  register a generated figure or table
    python labcoat/prov.py render SRC DST                fill {{Key}} placeholders
"""
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import date


def _root(start=None):
    d = os.path.abspath(start or os.getcwd())
    while True:
        if os.path.isfile(os.path.join(d, "labcoat", "state.json")):
            return d
        if os.path.dirname(d) == d:
            here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            if os.path.isfile(os.path.join(here, "labcoat", "state.json")):
                return here
            raise FileNotFoundError("no labcoat/state.json above the working directory; run lc init")
        d = os.path.dirname(d)


ROOT = None


def root():
    global ROOT
    if ROOT is None:
        ROOT = os.environ.get("LABCOAT_ROOT") or _root()
    return ROOT


def _lc(*p):
    return os.path.join(root(), "labcoat", *p)


def _read(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sources():
    return _read(_lc("sources.json"), {})


def config():
    return _read(_lc("config.json"), {})


def path(name):
    """Absolute path of an allowlisted source after the allowlist and lock checks."""
    src = sources()
    if name not in src:
        raise PermissionError(f"{name!r} is not in labcoat/sources.json; add it with its producing script first")
    p = os.path.join(root(), src[name]["path"])
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    if os.environ.get("LABCOAT_NOLOCK"):
        return p
    lock = _read(_lc("sources.lock"))
    if lock is None:
        raise PermissionError("labcoat/sources.lock missing; review the sources, then run lc lock")
    want, have = lock.get("sources", {}).get(name), sha256(p)
    if want is None:
        raise PermissionError(f"{name!r} is not in sources.lock; review it, then run lc lock")
    if want != have:
        raise PermissionError(f"{src[name]['path']} changed since sources.lock ({want[:12]} -> {have[:12]}); "
                              "review the change, then run lc lock")
    return p


def short(name):
    return sha256(path(name))[:12]


def load(name):
    """Rows of an allowlisted CSV as dicts of strings."""
    with open(path(name), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def select(rows, selector):
    """Evaluate 'col=<c>; where a==x && b!=y; agg=mean|min|max|sum|count|first' on CSV rows."""
    parts = {}
    for p in (s.strip() for s in selector.split(";")):
        if p.startswith("where "):
            parts["where"] = p[6:]
        elif "=" in p:
            k, v = p.split("=", 1)
            parts[k.strip()] = v.strip()
    col = parts.get("col")
    if not col:
        raise ValueError(f"selector needs col=: {selector!r}")
    conds = [c.strip() for c in parts.get("where", "").split("&&") if c.strip()]
    keep = rows
    for c in conds:
        m = re.match(r"(.+?)\s*(==|!=)\s*(.*)", c)
        if not m:
            raise ValueError(f"bad condition {c!r} in {selector!r}")
        k, op, v = m.group(1).strip(), m.group(2), m.group(3).strip()

        def eq(a, b=v):
            na, nb = _num(a), _num(b)
            return na == nb if na is not None and nb is not None else str(a).strip() == b
        keep = [r for r in keep if (eq(r.get(k)) if op == "==" else not eq(r.get(k)))]
    if keep and col not in keep[0]:
        raise KeyError(f"column {col!r} not in source")
    agg = parts.get("agg")
    if not agg:
        if len(keep) != 1:
            raise ValueError(f"selector {selector!r} matched {len(keep)} rows; add conditions or agg=")
        return _num(keep[0][col]) if _num(keep[0][col]) is not None else keep[0][col]
    vals = [_num(r[col]) for r in keep if _num(r[col]) is not None]
    if agg == "count":
        return len(keep)
    if not vals:
        raise ValueError(f"selector {selector!r} found no numeric values")
    return {"mean": sum(vals) / len(vals), "min": min(vals), "max": max(vals), "sum": sum(vals),
            "first": vals[0]}[agg]


def fmt_value(v, fmt="{:.3f}", scale=1):
    if isinstance(v, (int, float)):
        return fmt.format(v * scale)
    return str(v)


def _script_rel(script):
    if not script:
        return None
    return os.path.relpath(os.path.abspath(script), root())


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=root(), capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


class Numbers:
    def __init__(self, script=None):
        self.script = _script_rel(script or (sys.argv[0] if sys.argv and sys.argv[0] else None))
        self.items = {}

    def emit(self, key, source=None, selector=None, fmt="{:.3f}", scale=1, value=None, sources=None, how=None):
        if not re.fullmatch(r"[A-Za-z]+", key):
            raise ValueError(f"macro key {key!r} must be letters only (LaTeX macro names)")
        if key in self.items:
            raise ValueError(f"duplicate key {key!r}")
        if source:
            v = select(load(source), selector)
            self.items[key] = {"value": fmt_value(v, fmt, scale), "kind": "cell", "source": source,
                               "selector": selector, "fmt": fmt, "scale": scale, "sha": short(source)}
        elif value is not None:
            if not sources or not how:
                raise ValueError(f"{key}: a derived number needs sources=[...] and how='...'")
            self.items[key] = {"value": fmt_value(value, fmt, scale), "kind": "derived", "sources": sources,
                               "shas": {s: short(s) for s in sources}, "how": how}
        else:
            raise ValueError(f"{key}: give source+selector or value+sources+how")
        self.items[key]["script"] = self.script
        return self.items[key]["value"]

    def write(self, out=None):
        cfg = config()
        out = os.path.join(root(), out or cfg.get("numbers_file", "paper/numbers.tex"))
        pre = cfg.get("numbers_prefix", "n")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if out.endswith(".tex"):
            lines = [f"%% generated by {self.script} on {date.today()}; do not edit. Sources: labcoat/numbers.json",
                     r"\providecommand{\xspace}{}"]
            for k in sorted(self.items):
                it = self.items[k]
                tag = f"{it['source']}@{it['sha']}" if it["kind"] == "cell" else \
                    ",".join(f"{s}@{h}" for s, h in it["shas"].items())
                val = it["value"].replace("%", r"\%")
                lines.append(f"\\newcommand{{\\{pre}{k}}}{{{val}\\xspace}} % {tag}")
            text = "\n".join(lines) + "\n"
        else:
            text = json.dumps({k: v["value"] for k, v in sorted(self.items.items())}, indent=1) + "\n"
        with open(out, "w", encoding="utf-8") as f:
            f.write(text)
        side = _read(_lc("numbers.json"), {})
        side = {k: v for k, v in side.items() if v.get("script") != self.script}
        side.update(self.items)
        _write(_lc("numbers.json"), dict(sorted(side.items())))
        return out


def record_output(out_path, script=None, inputs=()):
    """Register a generated figure or table in labcoat/manifest.json."""
    p = os.path.abspath(out_path)
    rel = os.path.relpath(p, root())
    s = _script_rel(script or sys.argv[0])
    man = _read(_lc("manifest.json"), {"outputs": {}})
    man["outputs"][rel] = {
        "sha256": sha256(p), "script": s,
        "script_sha": sha256(os.path.join(root(), s))[:12] if s and os.path.exists(os.path.join(root(), s)) else None,
        "head": _git("rev-parse", "--short=12", "HEAD") or "nogit",
        "dirty": bool(_git("status", "--porcelain", "--", s)) if s else True,
        "inputs": {n: short(n) for n in inputs}, "date": str(date.today())}
    _write(_lc("manifest.json"), man)
    return rel


def capture(tag, split, X, columns=None, sample=200_000, seed=0):
    """Profile the matrix the model actually receives (after all preprocessing) into labcoat/inputs/<tag>/<split>.json.
    Capture 'train' first; later splits record the share of their values outside the training range. Accepts a pandas
    DataFrame, a 2-D numpy array (pass columns=) or a list of equal-length lists. Needs numpy."""
    import numpy as np
    if hasattr(X, "columns"):
        names = [str(c) for c in X.columns]
        cols = [np.asarray(X[c].to_numpy(), dtype=float) if _numeric(X[c]) else None for c in X.columns]
    else:
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2:
            raise ValueError("X must be 2-D; flatten time steps into columns (band_month) first")
        names = [str(c) for c in (columns or [f"col{i}" for i in range(arr.shape[1])])]
        cols = [arr[:, j] for j in range(arr.shape[1])]
    if len(set(names)) != len(names):
        raise ValueError("duplicate column names in captured input")
    out_dir = _lc("inputs", tag)
    os.makedirs(out_dir, exist_ok=True)
    train = _read(os.path.join(out_dir, "train.json")) if split != "train" else None
    rng = np.random.default_rng(seed)
    prof = {"tag": tag, "split": split, "order": names, "n_rows": int(len(cols[0])) if cols and cols[0] is not None else 0,
            "date": str(date.today()), "script": _script_rel(sys.argv[0]) if sys.argv and sys.argv[0] else None,
            "columns": {}}
    for name, v in zip(names, cols):
        if v is None:
            prof["columns"][name] = {"type": "non-numeric"}
            continue
        miss = int(np.isnan(v).sum())
        ok = v[~np.isnan(v)]
        rec = {"n": int(v.size), "missing": miss}
        if ok.size:
            s = ok if ok.size <= sample else rng.choice(ok, sample, replace=False)
            vals, counts = np.unique(np.round(s, 9), return_counts=True)
            top = np.argsort(counts)[::-1][:20]
            rec.update(min=float(ok.min()), max=float(ok.max()), mean=float(ok.mean()), std=float(ok.std()),
                       q01=float(np.quantile(s, 0.01)), q50=float(np.quantile(s, 0.5)), q99=float(np.quantile(s, 0.99)),
                       n_unique_sample=int(vals.size), mode=float(vals[top[0]]),
                       mode_share=float(counts[top[0]] / s.size),
                       shares={repr(round(float(vals[i]), 9)): float(counts[i] / s.size) for i in top})
            if train and name in train["columns"] and train["columns"][name].get("min") is not None:
                t = train["columns"][name]
                rec["share_out_of_train_range"] = float(np.mean((ok < t["min"]) | (ok > t["max"])))
        prof["columns"][name] = rec
    _write(os.path.join(out_dir, f"{split}.json"), prof)
    return os.path.join(out_dir, f"{split}.json")


def _numeric(series):
    try:
        return series.dtype.kind in "biuf"
    except AttributeError:
        return True


def render(src, dst):
    """Fill {{Key}} placeholders in a Markdown/Quarto file from labcoat/numbers.json."""
    nums = _read(_lc("numbers.json"), {})
    text = open(src, encoding="utf-8").read()
    missing = sorted(set(re.findall(r"\{\{([A-Za-z]+)\}\}", text)) - set(nums))
    if missing:
        raise KeyError(f"undefined number keys: {missing}")
    with open(dst, "w", encoding="utf-8") as f:
        f.write(re.sub(r"\{\{([A-Za-z]+)\}\}", lambda m: nums[m.group(1)]["value"], text))


def _emit_spec(spec_path):
    """Emit numbers described by a JSON spec (written by prov.R) and write them."""
    spec = _read(spec_path)
    n = Numbers(script=spec.get("script") or None)
    if not spec.get("script"):
        n.script = None
    for it in spec.get("items", []):
        n.emit(it["key"], source=it.get("source"), selector=it.get("selector"), fmt=it.get("fmt") or "{:.3f}",
               scale=it.get("scale", 1), value=it.get("value"), sources=it.get("sources"), how=it.get("how"))
    n.write(spec.get("out"))
    return n.items


def _main(argv):
    cmd, args = (argv[0], argv[1:]) if argv else ("", [])
    if cmd == "render" and len(args) == 2:
        render(*args)
        print("->", args[1])
    elif cmd == "path" and len(args) == 1:
        print(path(args[0]))
    elif cmd == "emit" and len(args) == 1:
        for k, it in sorted(_emit_spec(args[0]).items()):
            print(f"{k}\t{it['value']}")
    elif cmd == "record" and len(args) >= 2:
        print(record_output(args[0], script=args[1] or None, inputs=args[2:]))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(_main(sys.argv[1:]))
    except (PermissionError, FileNotFoundError, KeyError, ValueError) as e:
        print(f"prov: {e}", file=sys.stderr)
        sys.exit(1)
