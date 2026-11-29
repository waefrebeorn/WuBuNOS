#!/usr/bin/env bash
# fetch_templeos_corpus.sh -- materialise the HolyC corpus this repo parses.
#
# holyd is a HolyC compiler, so the conformance corpus is HolyC itself:
# TempleOS, public domain, 475 .HC files (kernel, compiler, window manager,
# games). C corpora (gcc-torture, c-testsuite, lacc, wcc) already live in
# test_gauntlet/depot and say nothing about HolyC syntax.
#
# Only the .HC files are checked out -- the repository also archives the ISO and
# binaries, which this gate never reads.
#
#   ./scripts/fetch_templeos_corpus.sh              # -> externals/templeos
#   ./scripts/fetch_templeos_corpus.sh /some/dir
#
# Then:  python3 tools/holyc_suite.py   (or: make holyc)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:-$REPO_ROOT/externals/templeos}"
REMOTE="${TEMPLEOS_REMOTE:-git@github.com:cia-foundation/TempleOS.git}"

if [ -d "$DEST/.git" ]; then
    echo "corpus already at $DEST"
    exit 0
fi

mkdir -p "$(dirname "$DEST")"
git clone --depth 1 --filter=blob:none --no-checkout "$REMOTE" "$DEST"
( cd "$DEST"
  git sparse-checkout init --no-cone
  git sparse-checkout set '/*.HC' '/*/*.HC' '/*/*/*.HC'
  git checkout )

echo "corpus: $(find "$DEST" -name '*.HC' | wc -l) .HC files in $DEST"
echo "run:    python3 tools/holyc_suite.py"
