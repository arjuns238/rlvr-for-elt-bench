#!/usr/bin/env bash
# Runs ON the VM. Grades one rollout with the benchmark's own evaluators, unchanged:
#   evaluation/eva.py                 Stage 1 by row counts, then Stage 2 (data models against ground truth)
#   evaluation/eva_stage1_stored.py   Stage 1 by content (hash of each loaded table against a stored reference)
#
#   grade_official.sh <result folder name> <snowflake database> <task>
#
# The ground truth is the current public copy from Hugging Face (gt_snowflake/<task>/),
# not the older gt.zip that came with the source data.
# The evaluators sign in with the agent's own login, which can read the tables it owns.
set -euo pipefail

FOLDER="${1:?result folder name}"; DATABASE="${2:?snowflake database}"; TASK="${3:?task}"
BENCH_DIR="$HOME/ELT-Bench"
VENV="$HOME/elt-venv"
GT_ROOT="$HOME/gt/gt_snowflake"
HF="https://huggingface.co/datasets/tttjjj/elt_bench/resolve/main/gt_snowflake"

step() {
  local label="$1"; shift
  local start=$SECONDS
  echo "=== $label"
  "$@"
  echo "=== $label: done in $((SECONDS - start)) s"
}

requirements() {
  "$VENV/bin/pip" install --quiet snowflake-connector-python pandas "numpy<2"
}

ground_truth() {
  mkdir -p "$GT_ROOT/$TASK"
  # The data models of a task are the files under evaluation/sql/<task>/.
  for sql in "$BENCH_DIR/evaluation/sql/$TASK"/*.sql; do
    model="$(basename "$sql" .sql)"
    curl -sfL -o "$GT_ROOT/$TASK/$model.csv" "$HF/$TASK/$model.csv"
  done
  ls -l "$GT_ROOT/$TASK"
}

stage_1_and_2() {
  (cd "$BENCH_DIR" && "$VENV/bin/python" evaluation/eva.py --folder "$FOLDER" --db-type snowflake \
      --database "$DATABASE" --gt-folder "$GT_ROOT" --only "$TASK")
}

stage_1_content() {
  (cd "$BENCH_DIR" && "$VENV/bin/python" evaluation/eva_stage1_stored.py evaluate \
      --database "$DATABASE" --folder "$FOLDER" --only "$TASK")
}

show() {
  local results="$BENCH_DIR/evaluation/agent_results/$FOLDER"
  echo "--- Stage 1 by row counts (results.log)"; cat "$results/results.log"
  echo "--- Stage 2 (stage2.json)"; jq -c ".\"$TASK\" | to_entries[] | {model: .key, match: .value.match, matched: (.value.matched | length), unmatched: .value.unmatched, missed: .value.missed, error: .value.error}" "$results/stage2.json"
  echo "--- Stage 1 by content (stage1_stored.json)"; jq -c ".tasks.\"$TASK\"" "$results/stage1_stored.json" | cut -c1-1500
}

rm -rf "$BENCH_DIR/evaluation/agent_results/$FOLDER"
step "evaluator requirements" requirements
step "ground truth from Hugging Face" ground_truth
step "official Stage 1 (row counts) and Stage 2" stage_1_and_2
step "official Stage 1 (content)" stage_1_content
step "results" show
