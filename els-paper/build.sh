#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode -halt-on-error cas-article.tex
bibtex cas-article
pdflatex -interaction=nonstopmode -halt-on-error cas-article.tex
pdflatex -interaction=nonstopmode -halt-on-error cas-article.tex
