#!/usr/bin/env bash
set -euo pipefail

# Canonical EXP-0009 C3-F build script.
# Enforces -fobjc-arc for Objective-C++ Metal units (compile-time guarded by #if !__has_feature(objc_arc))
# and -fno-fast-math -ffp-contract=off for exact CPU/Metal floating-point parity.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "${ROOT_DIR}/build"

clang++ -std=c++20 -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra \
  -fobjc-arc -ObjC++ \
  -framework Metal -framework Foundation \
  "${ROOT_DIR}/src/c3f_main.mm" \
  "${ROOT_DIR}/src/c3f_metal.mm" \
  "${ROOT_DIR}/src/cpu_ref.cpp" \
  "${ROOT_DIR}/src/wp02_field.cpp" \
  "${ROOT_DIR}/tests/test_track_a.cpp" \
  "${ROOT_DIR}/tests/test_wp02.cpp" \
  -o "${ROOT_DIR}/build/c3f_sim"

echo "Built ${ROOT_DIR}/build/c3f_sim with -fobjc-arc OK"
