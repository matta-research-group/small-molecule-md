#!/bin/bash
# Copy the small analysis outputs of every molecule from CREATE to results/<batch>/<ID>/ for local analysis.
# Set CREATE_USER (your k-number) and CREATE_RUNS (the runs/ folder on CREATE) in the environment first.
#   production_r1/: analysis_live.csv (in-run analysis every 50 ps), progress.json, final_checks.json
#   pack/box_meta.yaml (n_molecules per box)
#   analysis_r1/:   everything except tg_umap_embeddings.npz (post-run analysis: summary.json, series.csv, RDFs, P2(r), e2e, Tg)
# Safe to re-run: only new/changed files are copied. Running molecules give partial files.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
: "${CREATE_USER:?set CREATE_USER to your CREATE k-number, e.g. export CREATE_USER=k1234567}"
: "${CREATE_RUNS:?set CREATE_RUNS to the runs/ folder on CREATE, e.g. /scratch/prj/<project>/<repo>/runs}"
REMOTE="${CREATE_USER}@hpc.create.kcl.ac.uk:${CREATE_RUNS%/}/"
rsync -amHS --prune-empty-dirs \
  --include='*/' \
  --include='batch*/mols/*/production_r1/analysis_live.csv' \
  --include='batch*/mols/*/production_r1/progress.json' \
  --include='batch*/mols/*/production_r1/final_checks.json' \
  --include='batch*/mols/*/production_r1/DONE' \
  --include='batch*/mols/*/pack/box_meta.yaml' \
  --exclude='batch*/mols/*/analysis_r1/tg_umap_embeddings.npz' \
  --include='batch*/mols/*/analysis_r1/**' \
  --exclude='*' \
  "$REMOTE" "$ROOT/results/" 2>&1 | grep -v -e '█' -e 'portal' -e 'authenticate' -e '^$' || true
find "$ROOT/results" -maxdepth 3 -type d -name '*_*' | sort
