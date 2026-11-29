#!/usr/bin/env bash
# fetch_os_sources.sh -- materialise the WuBuOS source slice this repo compiles
# against (OS_ROOT), without keeping a WuBuOS checkout on the machine.
#
# The ISA driver, the gauntlet and the selfhost battery link the portable
# interpreter/JIT sources from WuBuOS (src/runtime, src/jit) and include its
# headers (egojar.h, kernel/, gui/, spells/ ...). OS_ROOT defaults to the
# vendored slice printed below; the slice is gitignored, because the canonical
# copy of this code is the WuBuOS repository -- not a duplicate inside the
# compiler.
#
#   ./scripts/fetch_os_sources.sh            # fetch into externals/wubuos/src
#   ./scripts/fetch_os_sources.sh /some/dir  # fetch elsewhere
#
# A plain WuBuOS checkout still works: make OS_ROOT=/path/to/WuBuOS/src ...
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:-$REPO_ROOT/externals/wubuos}"
REMOTE="${WUBUOS_REMOTE:-git@github.com:waefrebeorn/WuBuOS.git}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "fetching $REMOTE (shallow)"
git clone --depth 1 "$REMOTE" "$TMP/wubuos"

# .c/.h only: the .san dumps and assets in the OS tree are what make it 300 MB.
mkdir -p "$DEST/src"
( cd "$TMP/wubuos/src" && find . -type f \( -name '*.c' -o -name '*.h' \) -print0 \
    | tar --null -cf - -T - ) | ( cd "$DEST/src" && tar -xf - )

echo "vendored $(find "$DEST/src" -name '*.h' | wc -l) headers, $(find "$DEST/src/runtime" -name '*.c' | wc -l) runtime sources into $DEST/src"
echo "build with: make OS_ROOT=$DEST/src   (the default already points here)"
