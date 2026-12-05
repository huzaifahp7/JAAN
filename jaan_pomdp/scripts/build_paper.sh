#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../paper"
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
cp main.pdf JAAN_Final_Report.pdf
