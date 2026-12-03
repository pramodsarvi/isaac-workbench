#!/usr/bin/env bash
# Fetch the Unitree Go2 visual meshes (dae/, ~25 MB, BSD-3) into assets/robots/go2/dae/. Idempotent.
# The URDF (paths already rewritten to ../dae/) is committed; the meshes are not (repo size).
# Pinned to unitreerobotics/unitree_ros @ de7f712; every file is checked against its sha256.
#   tools/fetch_assets.sh            # fetch (skips if all checksums match)
#   tools/fetch_assets.sh --force    # re-download
set -euo pipefail
P="$(cd "$(dirname "$0")/.." && pwd)"; DST="$P/assets/robots/go2/dae"
REPO=https://github.com/unitreerobotics/unitree_ros.git
SHA=de7f712acbe0b9dde77ca4e1c35183396c2a9b82
SUMS="e52bebbb5c7ff1f6aedee620c9b5b349f6e965360ecc63a9bb743eeff2d0be64  base.dae
79c66be7ed06760bd5001c067a1fb0ac517f639d8b1a5f89be471903b3f359e1  calf_mirror.dae
29872fa1a435b92bc2b395fdfa7f0aee26101db3c494681896bd4ef24ee7883c  calf.dae
ffbd95fd641866ce9bd277aa249b92dafc9148d70131fa2c52709a35ce5b710b  foot.dae
8735e10617afe252cef0844c1d139d15bc6d4c653660d742fea9fe05c2704d8f  hip.dae
c7bae0b0565c2aa4b7cc15a538d795e9153e0f10c821cc18429e92693172bdc6  thigh_mirror.dae
a622381ae308897ff143b8bbf02f075457c342b22984205040424a5a983246fa  thigh.dae"
if command -v sha256sum >/dev/null; then SUM="sha256sum"; else SUM="shasum -a 256"; fi
check(){ (cd "$DST" 2>/dev/null && echo "$SUMS" | $SUM -c --quiet -) >/dev/null 2>&1; }
if [ "${1:-}" != --force ] && check; then echo "go2 meshes present and verified: $DST"; exit 0; fi
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
git -C "$TMP" init -q
git -C "$TMP" remote add origin "$REPO"
git -C "$TMP" sparse-checkout set robots/go2_description/dae
git -C "$TMP" fetch -q --depth 1 --filter=blob:none origin "$SHA"
git -C "$TMP" checkout -q FETCH_HEAD
mkdir -p "$DST"; cp "$TMP"/robots/go2_description/dae/*.dae "$DST"/
check || { echo "checksum mismatch in $DST" >&2; (cd "$DST" && echo "$SUMS" | $SUM -c -) >&2; exit 1; }
echo "fetched $(ls "$DST" | wc -l | tr -d ' ') meshes into $DST ($(du -sh "$DST" | cut -f1))"
