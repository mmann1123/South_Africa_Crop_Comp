#!/usr/bin/env bash
# Build the manuscript: refresh figures and tables from the allowlisted sources, lint provenance, compile.
# PY defaults to the deep_field interpreter (pandas, scipy). Use `PY=python ./build.sh` elsewhere.
set -e
cd "$(dirname "$0")"
PY=${PY:-$HOME/miniconda3/envs/deep_field/bin/python}
$PY scripts/make_figures.py --check
$PY scripts/make_tables.py
$PY scripts/check_provenance.py --strict
for doc in article supplement; do
  [ -f "$doc.tex" ] || continue
  pdflatex -interaction=nonstopmode -halt-on-error "$doc.tex" >/dev/null
  bibtex "$doc" >/dev/null || true
  pdflatex -interaction=nonstopmode -halt-on-error "$doc.tex" >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error "$doc.tex" >/dev/null
  echo "Done: $doc.pdf"
done
