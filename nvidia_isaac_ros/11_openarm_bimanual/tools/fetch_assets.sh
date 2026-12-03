#!/usr/bin/env bash
# tools/fetch_assets.sh   Fetch the OpenArm 2.0 bimanual URDF + the meshes it uses into assets/robots/openarm/.
#
# Sparse-clones enactic/openarm_description at a pinned SHA (only the dirs v2.urdf references), copies the prebuilt
# default_bimanual URDF (assets/robot/openarm_v2.0/urdf/example/v2.urdf) and rewrites package:// mesh paths to
# relative ones. The ZED Mini mesh comes from the external zed_description package (not in this repo): it is replaced
# by a box of the ZED Mini's size. Output is committed (~10 MB), so this only needs re-running to change the pin.
#
#   OPENARM_SRC=/path/to/existing/clone tools/fetch_assets.sh   # use a local clone (must contain the pinned SHA)
set -euo pipefail
SHA=8e9e367e9313b7752be4308a7ebd5a528dfa7d8a
REPO=https://github.com/enactic/openarm_description.git
HERE="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$HERE/assets/robots/openarm"
DIRS=(assets/robot/openarm_v2.0/urdf/example assets/arm/openarm_v2.0/meshes assets/body/v2.0/meshes
      assets/end_effector/pinch_gripper/meshes assets/end_effector/pinch_gripper/config/struct
      assets/sensor/b0495/meshes assets/accessory/zed_mount/meshes)

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
if [ -n "${OPENARM_SRC:-}" ]; then
  git clone -q --no-checkout "$OPENARM_SRC" "$TMP/src"
else
  git clone -q --filter=blob:none --no-checkout "$REPO" "$TMP/src"
fi
git -C "$TMP/src" sparse-checkout set --no-cone "${DIRS[@]/%//}" LICENSE.txt
git -C "$TMP/src" checkout -q "$SHA"

rm -rf "$OUT/assets" "$OUT/urdf"
mkdir -p "$OUT/urdf"
cp "$TMP/src/LICENSE.txt" "$OUT/LICENSE.txt"
# copy only the mesh files the URDF references (the dirs also hold alternative collision sets)
URDF_IN="$TMP/src/assets/robot/openarm_v2.0/urdf/example/v2.urdf"
grep -o 'package://openarm_description/[^"]*' "$URDF_IN" | sed 's#package://openarm_description/##' | sort -u |
  while read -r f; do mkdir -p "$OUT/$(dirname "$f")"; cp "$TMP/src/$f" "$OUT/$f"; done
mkdir -p "$OUT/assets/end_effector/pinch_gripper/config"
cp -r "$TMP/src/assets/end_effector/pinch_gripper/config/struct" "$OUT/assets/end_effector/pinch_gripper/config/"

python3 - "$URDF_IN" "$OUT/urdf/openarm_v2.urdf" <<'EOF'
import re, sys
s = open(sys.argv[1]).read()
s = s.replace("package://openarm_description/", "../")
# ZED Mini mesh lives in the external zed_description package: use a 124.5 x 30.5 x 26.5 mm box (Stereolabs spec)
s = re.sub(r'<mesh filename="package://zed_description/meshes/zedm.stl"\s*/>', '<box size="0.0265 0.1245 0.0305"/>', s)
assert "package://" not in s, "unresolved package:// path"
open(sys.argv[2], "w").write(s)
EOF
echo "$SHA" > "$OUT/PINNED_SHA"
du -sh "$OUT"
echo "wrote $OUT/urdf/openarm_v2.urdf"
