#!/usr/bin/env bash
# tools/fetch_assets.sh   Sparse-clone LeKiwi's URDF + meshes (~58 MB, gitignored) at a pinned commit into
# assets/robots/lekiwi/upstream/. Idempotent: re-running checks out the same SHA and does nothing else.
set -euo pipefail
REPO=https://github.com/SIGRobotics-UIUC/LeKiwi
SHA=efa608d7ee5a495a4803b1d28cd0c955b4f1e033
DEST="$(cd "$(dirname "$0")/.." && pwd)/assets/robots/lekiwi/upstream"

if [ ! -d "$DEST/.git" ]; then
  git clone --filter=blob:none --no-checkout "$REPO" "$DEST"
fi
cd "$DEST"
git sparse-checkout init --no-cone
git sparse-checkout set /URDF/ /LICENSE.txt
git cat-file -e "$SHA^{commit}" 2>/dev/null || git fetch origin "$SHA" || git fetch origin
git checkout -q --detach "$SHA"   # always: a --no-checkout clone already has HEAD == SHA but an empty tree
test -f URDF/LeKiwi.urdf || { echo "URDF/LeKiwi.urdf missing after checkout" >&2; exit 1; }
echo "LeKiwi @ $(git rev-parse --short HEAD): $DEST/URDF/LeKiwi.urdf ($(ls URDF/meshes | wc -l | tr -d ' ') meshes)"
