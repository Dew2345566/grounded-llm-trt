#!/usr/bin/env bash
# Fetch the ROS2 documentation corpus at the exact commit behind every Phase 1 number.
#
# Why pinned: the `rolling` branch moves daily. A later clone gave 336 files / 5,950
# chunks instead of 334 / 5,893, so retrieval and Q&A numbers were not reproducible.
# This commit (2026-07-27) is the HEAD of the clone used for Phase 1.
#
# Usage:  bash scripts/fetch_corpus.sh
#         CORPUS_DIR=/some/scratch/dir bash scripts/fetch_corpus.sh   # override target
set -euo pipefail

CORPUS_SHA="46ba778bd0e731c384f972b14d80d315296c2019"
REPO_URL="https://github.com/ros2/ros2_documentation.git"
CORPUS_DIR="${CORPUS_DIR:-data/raw/ros2_docs}"
EXPECTED_RST=334

if [ ! -d "$CORPUS_DIR/.git" ]; then
    echo "[fetch_corpus] cloning $REPO_URL -> $CORPUS_DIR"
    mkdir -p "$(dirname "$CORPUS_DIR")"
    git clone "$REPO_URL" "$CORPUS_DIR"
else
    echo "[fetch_corpus] $CORPUS_DIR already exists, reusing it"
fi

echo "[fetch_corpus] checking out $CORPUS_SHA (detached)"
git -C "$CORPUS_DIR" checkout --detach "$CORPUS_SHA"

head_sha="$(git -C "$CORPUS_DIR" rev-parse HEAD)"
n_rst="$(find "$CORPUS_DIR/source" -name '*.rst' | wc -l | tr -d ' ')"

echo "[fetch_corpus] HEAD = $head_sha"
echo "[fetch_corpus] .rst files under $CORPUS_DIR/source = $n_rst (expected $EXPECTED_RST)"

status=0
if [ "$head_sha" = "$CORPUS_SHA" ]; then
    echo "[fetch_corpus] PASS: HEAD matches pinned SHA"
else
    echo "[fetch_corpus] FAIL: HEAD does not match pinned SHA"
    status=1
fi
if [ "$n_rst" -eq "$EXPECTED_RST" ]; then
    echo "[fetch_corpus] PASS: .rst count == $EXPECTED_RST"
else
    echo "[fetch_corpus] FAIL: .rst count $n_rst != $EXPECTED_RST"
    status=1
fi
exit "$status"
