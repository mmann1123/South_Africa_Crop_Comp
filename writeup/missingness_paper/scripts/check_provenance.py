"""Lint the manuscript folder so that zero-fill results cannot re-enter the paper.

L1  every \\includegraphics in article.tex / supplement.tex names a file in figures/manifest.lock whose hash still matches
L2  no blocklisted path or figure (sources.BLOCK) is mentioned in any .tex, .py or .md here (planning notes excepted)
L3  no result-looking numeric literal (0.xx, 0.xxx, .xx) in prose: numbers must come from numbers.tex macros or \\input tables
    (warning; error with --strict; a line can opt out with the comment % lit-ok, e.g. for alpha = 0.05 or a learning rate)
L4  no em dash in any .tex file
L5  sources.lock matches every allowlisted file, and every tables/*.tex header hash matches its sources
L6  every paragraph of Results and Discussion in article.tex carries a port comment
    %% from cea-article.tex:NN (kept|rewritten|new) ... (warning only)

Run: python scripts/check_provenance.py [--lock] [--strict]
  --lock   write sources.lock from the current files (after reviewing why a source changed)
"""
import json
import os
import re
import sys
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sources as S  # noqa: E402

PAPER = S.PAPER
TEX_MAIN = [os.path.join(PAPER, f) for f in ("article.tex", "supplement.tex") if os.path.exists(os.path.join(PAPER, f))]
SKIP_L2 = {"cea_reuse_plan.md", "todo.md", "SOURCES.md", "sources.py", "check_provenance.py"}
errors, warnings = [], []


def err(rule, msg):
    errors.append(f"[{rule}] {msg}")


def warn(rule, msg):
    warnings.append(f"[{rule}] {msg}")


def l1_figures():
    lock_p = os.path.join(PAPER, "figures", "manifest.lock")
    if not os.path.exists(lock_p):
        err("L1", "figures/manifest.lock missing; run scripts/make_figures.py"); return
    lock = json.load(open(lock_p))
    for p in TEX_MAIN:
        for i, line in enumerate(open(p, encoding="utf-8"), 1):
            if line.lstrip().startswith("%"):
                continue
            for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", line):
                name = os.path.basename(m.group(1))
                if not os.path.splitext(name)[1]:
                    name += ".pdf"
                if name not in lock:
                    err("L1", f"{os.path.basename(p)}:{i} figure {name} is not in figures/manifest.lock")
                    continue
                fp = os.path.join(PAPER, "figures", name)
                if not os.path.exists(fp) or S.sha256(fp) != lock[name]["sha256"]:
                    err("L1", f"figures/{name} differs from manifest.lock; run scripts/make_figures.py")


def l2_blocklist():
    pats = [(re.compile(p), why) for p, why in S.BLOCK]
    for root, dirs, files in os.walk(PAPER):
        dirs[:] = [d for d in dirs if d not in ("figures", "__pycache__")]
        for fn in files:
            if fn in SKIP_L2 or not fn.endswith((".tex", ".py", ".md", ".sh")):
                continue
            p = os.path.join(root, fn)
            for i, line in enumerate(open(p, encoding="utf-8", errors="replace"), 1):
                for pat, why in pats:
                    if pat.search(line):
                        err("L2", f"{os.path.relpath(p, PAPER)}:{i} references a blocklisted source ({pat.pattern}): {why}")


LIT = re.compile(r"(?<![\w.\d\-])[01]?\.\d{2,3}(?![\d])")
WHITELIST = [re.compile(r"p\s*[<>=]\s*0\.0+[15]"), re.compile(r"\\alpha\s*=\s*0\.05"), re.compile(r"\b0\.05\b")]


def l3_literals(strict):
    for p in TEX_MAIN:
        in_tab = 0
        for i, raw in enumerate(open(p, encoding="utf-8"), 1):
            line = raw.split("%")[0] if "\\%" not in raw else re.sub(r"(?<!\\)%.*", "", raw)
            if "lit-ok" in raw or not line.strip():
                continue
            if re.search(r"\\begin\{(tabular|longtable|tabularx)\}", line):
                in_tab += 1
            if in_tab:
                if re.search(r"\\end\{(tabular|longtable|tabularx)\}", line):
                    in_tab -= 1
                continue
            s = re.sub(r"\\includegraphics\[[^\]]*\]", "", line)
            s = re.sub(r"\\(begin|vspace|hspace|setlength|renewcommand|newcommand|rule|parbox|minipage)\*?(\[[^\]]*\]|\{[^}]*\})+", "", s)
            s = re.sub(r"p\{[^}]*\}", "", s)
            s = re.sub(r"\\n[A-Za-z]+", "", s)  # macros
            for w in WHITELIST:
                s = w.sub("", s)
            hits = LIT.findall(s)
            if hits:
                (err if strict else warn)("L3", f"{os.path.basename(p)}:{i} result-looking literal(s) {hits} in prose; use a numbers.tex macro or add % lit-ok with a reason")


def l4_emdash():
    for root, dirs, files in os.walk(PAPER):
        dirs[:] = [d for d in dirs if d not in ("figures", "__pycache__")]
        for fn in files:
            if fn.endswith(".tex"):
                p = os.path.join(root, fn)
                for i, line in enumerate(open(p, encoding="utf-8"), 1):
                    if "\u2014" in line or "---" in line.split("%")[0]:
                        err("L4", f"{os.path.relpath(p, PAPER)}:{i} em dash")


def l5_lock():
    lock = S.read_lock()
    if lock is None:
        err("L5", "sources.lock missing; run check_provenance.py --lock"); return
    for name in S.ALLOW:
        p = S.abspath(name)
        if not os.path.exists(p):
            err("L5", f"allowlisted file missing: {S.ALLOW[name].path}"); continue
        if name not in lock["sources"]:
            err("L5", f"{name} not in sources.lock")
        elif lock["sources"][name] != S.sha256(p):
            err("L5", f"{S.ALLOW[name].path} changed since sources.lock; review, then --lock")
    tabdir = os.path.join(PAPER, "tables")
    if os.path.isdir(tabdir):
        for fn in sorted(os.listdir(tabdir)):
            if not fn.endswith(".tex"):
                continue
            head = open(os.path.join(tabdir, fn), encoding="utf-8").readline()
            for name, h in re.findall(r"(\w+)@([0-9a-f]{12})", head):
                if name in S.ALLOW and S.short_hash(name) != h:
                    err("L5", f"tables/{fn} was generated from an older {name}; run scripts/make_tables.py")


def l6_port_comments():
    p = os.path.join(PAPER, "article.tex")
    if not os.path.exists(p):
        return
    lines = open(p, encoding="utf-8").read().splitlines()
    sec = None
    prev_blank = True
    last_comment = ""
    for i, line in enumerate(lines, 1):
        m = re.match(r"\\section\*?\{([^}]*)\}", line)
        if m:
            sec = m.group(1)
            prev_blank = True
            continue
        if line.strip().startswith("%"):
            last_comment = line
            continue
        if not line.strip():
            prev_blank = True
            continue
        if sec and re.search(r"Results|Discussion", sec) and prev_blank and not line.lstrip().startswith("\\"):
            if not re.match(r"\s*%% from (cea-article\.tex:\d+|new)", last_comment):
                warn("L6", f"article.tex:{i} paragraph without a port comment (%% from cea-article.tex:NN (kept|rewritten) or %% from new)")
        prev_blank = False
        last_comment = "" if not line.strip().startswith("%") else last_comment


def write_lock():
    lock = {"written": str(date.today()), "sources": {n: S.sha256(S.abspath(n)) for n in S.ALLOW}}
    json.dump(lock, open(S.LOCK, "w"), indent=1)
    print(f"sources.lock written for {len(lock['sources'])} files")


def main():
    strict = "--strict" in sys.argv
    if "--lock" in sys.argv:
        write_lock()
    l1_figures(); l2_blocklist(); l3_literals(strict); l4_emdash(); l5_lock(); l6_port_comments()
    for w in warnings:
        print("WARNING", w)
    for e in errors:
        print("ERROR", e)
    print(f"check_provenance: {len(errors)} error(s), {len(warnings)} warning(s)")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
