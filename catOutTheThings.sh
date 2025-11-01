#!/usr/bin/env bash
# cat_all_results.sh — print all attack JSONs from results folders
# Usage:
#   bash cat_all_results.sh                      # defaults to the two known dirs
#   bash cat_all_results.sh <dir1> <dir2> ...    # optional custom dirs

set -euo pipefail

# default directories if none provided
if [ "$#" -eq 0 ]; then
  DIRS=("results_defence_base3" "results_distill_student_binary")
else
  DIRS=("$@")
fi

print_file() {
  local f="$1"
  if [ -f "$f" ]; then
    printf '\n\033[1;34m===== %s =====\033[0m\n' "$f"
    if command -v jq >/dev/null 2>&1; then
      jq . "$f"
    else
      cat "$f"
    fi
  else
    printf '\n\033[1;33m[MISSING] %s\033[0m\n' "$f"
  fi
}

for d in "${DIRS[@]}"; do
  for scope in "without_detector" "with_detector"; do
    for atk in "FGSM" "IFGSM" "PGD"; do
      print_file "$d/$scope/$atk.json"
    done
  done
done

