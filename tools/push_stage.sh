#!/usr/bin/env bash
# Commit and push a completed stage.   tools/push_stage.sh <path-or-.> "Stage message"
# Stages only the given path (default: whole repo), refuses huge files, then pushes the current branch.
set -e
cd "$(dirname "$0")/.."
TARGET="${1:-.}"; MSG="$2"
[ -n "$MSG" ] || { echo "usage: $0 <path> \"stage message\""; exit 1; }
git add -A -- "$TARGET"
BIG=$(git diff --cached --name-only -z | xargs -0 -r du -k 2>/dev/null | awk '$1>51200{print $2}')
[ -z "$BIG" ] || { echo "refusing: files >50MB staged (use Git LFS or .gitignore):"; echo "$BIG"; git reset -q; exit 1; }
git diff --cached --quiet && { echo "nothing to commit"; exit 0; }
git commit -m "$MSG"
git push origin HEAD
