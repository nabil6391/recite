#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
CORE="$ROOT/core"
OUT="$ROOT/packages/recite-web/wasm"

mkdir -p "$OUT"
cd "$CORE"

# 1. Tracker host core (SIMD128)
RUSTFLAGS="-C target-feature=+simd128" \
  cargo build --release --locked --no-default-features \
  --target wasm32-unknown-unknown --target-dir target/web
cp target/web/wasm32-unknown-unknown/release/recite_core.wasm "$OUT/recite_core.wasm"

# 2. Tilawa v2 Zipformer standalone modules (SIMD128 and SIMD128 + relaxed-simd)
RUSTFLAGS="-C target-feature=+simd128" \
  cargo rustc --lib --crate-type cdylib --release --locked --no-default-features \
  --target wasm32-unknown-unknown --target-dir target/tz-simd --features module-zipformer
cp target/tz-simd/wasm32-unknown-unknown/release/recite_core.wasm "$OUT/zipformer_simd.wasm"

RUSTFLAGS="-C target-feature=+simd128,+relaxed-simd" \
  cargo rustc --lib --crate-type cdylib --release --locked --no-default-features \
  --target wasm32-unknown-unknown --target-dir target/tz-relaxed --features module-zipformer
cp target/tz-relaxed/wasm32-unknown-unknown/release/recite_core.wasm "$OUT/zipformer_relaxed.wasm"

ls -lh "$OUT"/*.wasm
