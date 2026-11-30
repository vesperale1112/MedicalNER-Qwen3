#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"
export PYTHONPATH="${REPO_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
PYTHON_BIN="${PYTHON_BIN:-python3}"

"${PYTHON_BIN}" -B -m kg_lora.article_cleaning prepare
set +e
"${PYTHON_BIN}" -B -m kg_lora.article_cleaning review \
  --workers "${ARTICLE_CLEANING_WORKERS:-48}" \
  --requests-per-second "${ARTICLE_CLEANING_RPS:-12}"
review_result=$?
set -e
# Even when the API becomes unavailable, export only fully reviewed records.
# Pending, ambiguous, truncated and over-cutoff records remain outside SFT.
"${PYTHON_BIN}" -B -m kg_lora.article_training
exit "${review_result}"
