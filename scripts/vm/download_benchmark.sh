#!/usr/bin/env bash
# Runs ON the VM. Fetches the ELT-Bench repository and its source-data archives,
# and reports their sizes. It does NOT unpack or load anything: the archives hold
# data for all 100 tasks, and we want to see how big they are before deciding
# what to unpack.
#
# The three archive links are the ones in the benchmark's own setup/elt_setup.sh.
# Safe to run again: finished downloads are kept.
#
# From the laptop, once scripts/vm/ has been copied to ~/elt-env/scripts/vm/ (README, "The real stack"):
#   ssh azureuser@<vm ip> 'elt-env/scripts/vm/download_benchmark.sh'
set -euo pipefail

BENCH_REPO="https://github.com/uiuc-kang-lab/ELT-Bench"
BENCH_COMMIT="7bc5f48b57a3127a58ee2b4ba279f87edd653599"   # same commit as third_party/ELT-Bench on the laptop
BENCH_DIR="$HOME/ELT-Bench"
VENV="$HOME/elt-venv"
ARCHIVE_DIR="$BENCH_DIR/setup"
DRIVE_IDS=(
  1qVAzU3kgn_G72QQ4b5zt3e1hwkQcSgDq
  1-Gv5g_Yg_YrR-NxH4s2tSEK3VhJQc2Q0
  11vQqNEWXoPG6sjKytAn7TtFLDMiQa17I
)

step() {
  local label="$1"; shift
  local start=$SECONDS
  echo "=== $label"
  "$@"
  echo "=== $label: done in $((SECONDS - start)) s"
}

clone_benchmark() {
  if [ ! -d "$BENCH_DIR/.git" ]; then
    git clone "$BENCH_REPO" "$BENCH_DIR"
  fi
  git -C "$BENCH_DIR" checkout --quiet "$BENCH_COMMIT"
  git -C "$BENCH_DIR" log -1 --format='benchmark at commit %h (%cd)' --date=short
}

python_environment() {
  # The benchmark's setup helpers need these packages (its setup/requirements.txt).
  [ -d "$VENV" ] || python3 -m venv "$VENV"
  "$VENV/bin/pip" install --quiet --upgrade pip
  "$VENV/bin/pip" install --quiet -r "$BENCH_DIR/setup/requirements.txt"
}

download_archives() {
  cd "$ARCHIVE_DIR"
  if ls data_api.zip data_db.zip gt.zip >/dev/null 2>&1; then
    echo "archives already downloaded"
    return
  fi
  for id in "${DRIVE_IDS[@]}"; do
    "$VENV/bin/gdown" "https://drive.google.com/uc?id=$id"
  done
}

report_sizes() {
  cd "$ARCHIVE_DIR"
  echo "--- archive sizes on disk"
  ls -lh ./*.zip
  echo "--- size once unpacked (from each archive's own listing)"
  for z in ./*.zip; do
    unzip -l "$z" | tail -1 | awk -v name="$z" '{printf "%s: %.1f GB in %s files\n", name, $1 / 1e9, $2}'
  done
  echo "--- what the human_resources task needs"
  unzip -l data_db.zip | grep -i "human_resources" || true
  unzip -l data_api.zip | grep -i "human_resources" || true
  echo "--- free disk"
  df -h / | tail -1
}

step "benchmark repository" clone_benchmark
step "python environment" python_environment
step "download archives" download_archives
step "sizes" report_sizes
