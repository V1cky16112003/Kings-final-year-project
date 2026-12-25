#!/bin/bash
# Recompile the dissertation on the HPC with pdfLaTeX and pull the PDF back.
#
# pdfLaTeX specifically, not XeTeX or LuaTeX: the preamble relies on
# \pdfglyphtounicode plus a deliberate T1/TS1 avoidance to keep every embedded
# font Type 1. Compiling with another engine silently reintroduces the Type 3
# bitmap fonts that broke text extraction twice before (27 Jul, 4 Aug).
#
# Usage: bash dissertation/recompile_on_hpc.sh
set -euo pipefail

HPC=k25033735@hpc.create.kcl.ac.uk
# Deliberately no leading ~ or $HOME: an unquoted tilde here expands against the
# LOCAL home before rsync ever runs. Paths given to rsync and ssh over SSH are
# already relative to the remote home directory.
REMOTE=Kings_Final_Year_Project_Sync/dissertation
LOCAL="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "==> Pushing sources"
# No --delete: the remote directory holds build artefacts and figures that are
# not mirrored locally, and removing them would break the build.
rsync -az \
  --include='*/' --include='*.tex' --include='*.cls' --include='*.bib' \
  --include='figures/***' --exclude='*' \
  "$LOCAL/" "$HPC:$REMOTE/"

echo "==> Compiling (pdflatex x3 for refs, TOC and page numbers)"
ssh "$HPC" "cd $REMOTE && \
  for i in 1 2 3; do \
    pdflatex -interaction=nonstopmode -halt-on-error main.tex > /dev/null || \
      { echo 'COMPILE FAILED, last 40 log lines:'; tail -40 main.log; exit 1; }; \
  done; \
  echo '--- warnings ---'; \
  grep -c 'Type 3' main.log || true; \
  grep -iE 'undefined (reference|citation)|multiply.defined' main.log || echo 'no undefined refs or citations'"

echo "==> Pulling PDF back"
scp "$HPC:$REMOTE/main.pdf" "$LOCAL/main.pdf"

echo "==> Verifying"
python3 - "$LOCAL/main.pdf" <<'PY'
import subprocess, sys
pdf = sys.argv[1]
from pypdf import PdfReader
r = PdfReader(pdf)
print("pages:", len(r.pages), "| producer:", r.metadata.get("/Producer"))
t3 = subprocess.run(["pdffonts", pdf], capture_output=True, text=True).stdout
print("Type 3 fonts:", t3.count("Type 3"), "(must be 0)")
PY

echo
echo "==> Body word count. Check the page range still spans Introduction to"
echo "    end of Conclusion before trusting it, since the edits may reflow pages."
pdftotext -f 9 -l 37 "$LOCAL/main.pdf" - | wc -w
echo "    Cover page currently declares 13,829. Update main.tex if this differs."
