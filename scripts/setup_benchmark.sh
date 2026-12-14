#!/usr/bin/env bash
# Fetch the ELT-Bench code this project reads its grader, prompts and task list from.
# Needs no account and no credentials. Run once after cloning this repository:
#
#     scripts/setup_benchmark.sh
#
# The benchmark is cloned into third_party/ELT-Bench (which git ignores) at the
# exact commit this project was checked against. elt_env/official.py refuses to
# use any other version of the files it depends on. The tests need this checkout.
set -euo pipefail

REPOSITORY="https://github.com/uiuc-kang-lab/ELT-Bench"
COMMIT="7bc5f48b57a3127a58ee2b4ba279f87edd653599"
TARGET="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/third_party/ELT-Bench"

if [[ -d "$TARGET/.git" ]]; then
  FOUND="$(git -C "$TARGET" rev-parse HEAD)"
  if [[ "$FOUND" == "$COMMIT" ]]; then
    echo "ELT-Bench is already at $COMMIT in $TARGET"; exit 0
  fi
  echo "ELT-Bench in $TARGET is at $FOUND; moving it to $COMMIT"
  git -C "$TARGET" fetch --quiet origin "$COMMIT"
else
  mkdir -p "$(dirname "$TARGET")"
  git clone --quiet "$REPOSITORY" "$TARGET"
fi
git -C "$TARGET" checkout --quiet "$COMMIT"
echo "ELT-Bench is at $COMMIT in $TARGET"
