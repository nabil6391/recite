#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
CORE="$ROOT/core"
FLUTTER="$ROOT/packages/recite-flutter"

TARGET="${1:-host}"

# The apps do not ship wav2vec2 (~320 MB of weights, desktop / server use): build without recite-core's default features. Opt features
# back in with RECITE_FEATURES, for example RECITE_FEATURES=wav2vec2 (Wav2vec2Listener) or RECITE_FEATURES=gpu (the GPU encoders).
FEATURES=(--no-default-features)
if [[ -n "${RECITE_FEATURES:-}" ]]; then
  FEATURES+=(--features "$RECITE_FEATURES")
fi

case "$TARGET" in
  host)
    cargo build --manifest-path "$CORE/Cargo.toml" --release "${FEATURES[@]}"
    case "$(uname -s)" in
      Darwin)
        cp "$CORE/target/release/librecite_core.dylib" "$FLUTTER/macos/librecite_core.dylib"
        ;;
      Linux)
        cp "$CORE/target/release/librecite_core.so" "$FLUTTER/linux/librecite_core.so"
        ;;
      MINGW*|MSYS*|CYGWIN*)
        cp "$CORE/target/release/recite_core.dll" "$FLUTTER/windows/recite_core.dll"
        ;;
    esac
    ;;
  ios)
    # Build both device (arm64) and simulator (arm64) slices and package as ReciteCore.xcframework.
    cargo build --manifest-path "$CORE/Cargo.toml" --release "${FEATURES[@]}" --target aarch64-apple-ios
    cargo build --manifest-path "$CORE/Cargo.toml" --release "${FEATURES[@]}" --target aarch64-apple-ios-sim
    rm -rf "$FLUTTER/ios/ReciteCore.xcframework" "$FLUTTER/ios/librecite_core.a"
    xcodebuild -create-xcframework \
      -library "$CORE/target/aarch64-apple-ios/release/librecite_core.a" \
      -headers "$CORE/include" \
      -library "$CORE/target/aarch64-apple-ios-sim/release/librecite_core.a" \
      -headers "$CORE/include" \
      -output "$FLUTTER/ios/ReciteCore.xcframework"
    cp "$CORE/include/recite_core.h" "$FLUTTER/ios/Classes/recite_core.h"
    ;;
  ios-sim)
    cargo build --manifest-path "$CORE/Cargo.toml" --release "${FEATURES[@]}" --target aarch64-apple-ios-sim
    cp "$CORE/target/aarch64-apple-ios-sim/release/librecite_core.a" "$FLUTTER/ios/librecite_core.a"
    ;;
  android)
    # run from the crate: cargo-ndk finds its Cargo.toml there. x86_64 is for the emulator on an Intel Mac or a PC.
    # 16 KB max-page-size satisfies Google Play's Android 15+ ELF alignment requirement for arm64-v8a.
    (cd "$CORE" && RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=-Wl,-z,max-page-size=16384" cargo ndk -t arm64-v8a -t armeabi-v7a -t x86_64 -o "$FLUTTER/android/src/main/jniLibs" build --release "${FEATURES[@]}")
    ;;
  linux)
    RUST_TARGET="${RECITE_LINUX_TARGET:-x86_64-unknown-linux-gnu}"
    cargo build --manifest-path "$CORE/Cargo.toml" --release "${FEATURES[@]}" --target "$RUST_TARGET"
    cp "$CORE/target/$RUST_TARGET/release/librecite_core.so" "$FLUTTER/linux/librecite_core.so"
    ;;
  windows)
    RUST_TARGET="${RECITE_WINDOWS_TARGET:-x86_64-pc-windows-msvc}"
    cargo build --manifest-path "$CORE/Cargo.toml" --release "${FEATURES[@]}" --target "$RUST_TARGET"
    cp "$CORE/target/$RUST_TARGET/release/recite_core.dll" "$FLUTTER/windows/recite_core.dll"
    ;;
  *)
    echo "Usage: $0 [host|ios|ios-sim|android|linux|windows]" >&2
    exit 1
    ;;
esac
