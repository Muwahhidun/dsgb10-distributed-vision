#!/usr/bin/env bash
# Run in a clean assembled tree. No GPUs, weights or running services required.
set -euo pipefail
cd "${1:?Usage: bash tests/cpu.sh /path/to/assembled-tree [--full]}"
here=$(pwd)
test -f tests/native_vision_config.sh
test ! -e scripts/local.sh || { echo "Use a fresh tree without scripts/local.sh." >&2; exit 1; }
bash tests/native_vision_config.sh
cd ds41f-4xgx10-switchless
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
for test in native_rows vision_packet vision_pager vision_data; do
    "${CXX:-c++}" -std=c++20 -pthread -O2 -Iengine "engine/server/tests/${test}_test.cpp" -o "$work/$test"
    "$work/$test"
done
"${CXX:-c++}" -std=c++17 -O2 -Iengine engine/server/tests/weave_model.cpp -o "$work/weave"
"$work/weave"
python3 -B "$here/tests/sp4.py" --help >/dev/null
if [[ "${2:-}" == --full ]]; then
    python3 -B -m unittest discover -s tools/vision -p 'test_*.py'
    (cd frontend && VISION_PACKET_TEST="$work/vision_packet" cargo test --locked)
fi
