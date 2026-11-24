#!/usr/bin/env bash
# Build the manuscript: refresh figures and tables from the allowlisted sources, lint provenance,
# compile the supplement, export its float numbers (srefs.tex), compile the article and highlights.
# PY defaults to the deep_field interpreter (pandas, scipy). Use `PY=python ./build.sh` elsewhere.
set -e
cd "$(dirname "$0")"
PY=${PY:-$HOME/miniconda3/envs/deep_field/bin/python}
$PY scripts/make_graphical_abstract.py >/dev/null
$PY scripts/make_figures.py --check
$PY scripts/make_tables.py
tex() { pdflatex -interaction=nonstopmode -halt-on-error "$1.tex" >/dev/null; bibtex "$1" >/dev/null || true;
        pdflatex -interaction=nonstopmode -halt-on-error "$1.tex" >/dev/null; pdflatex -interaction=nonstopmode -halt-on-error "$1.tex" >/dev/null; }
tex supplement
$PY scripts/make_srefs.py
$PY scripts/check_provenance.py --strict
tex article
[ -f highlights.tex ] && pdflatex -interaction=nonstopmode -halt-on-error highlights.tex >/dev/null
echo "Done: supplement.pdf article.pdf"
