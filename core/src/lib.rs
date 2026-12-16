//! recite-core: the one Rust crate of the library parts, for the web (wasm32) and the apps (native).
//!
//! - the streaming tracker core (char_dp, viterbi, tracker, host, ...) behind the C ABI of ffi.rs (the header in
//!   include/recite_core.h, the Dart plugin in native/recite_flutter) and the JSON API of web.rs (public/models/recite_core.wasm);
//! - `simd`: the one WebAssembly SIMD128 / relaxed-SIMD shim (the real intrinsics on wasm32, NEON on aarch64, SSE on x86_64 at x86-64-v3, portable lanes elsewhere);
//!   `mathf`: libm maths, the same bits on every target;
//! - `zipformer`: Tilawa's ternary Zipformer2 listener (the speech model); `fastconformer`: Naml Tajweed's S8-L10 phoneme core; both also
//!   native, through recite_zipformer_* / recite_s8_* in ffi.rs;
//! - `sgscan`: the exact semi-global scans of the full Quran (the tracker's SIMD kernels), per-instance in the core and as the static
//!   standalone module the TypeScript tracker loads;
//! - `firered`: FireRedStreamVad's fbank + DFSMN kernels (the FastConformer engines' voice-activity detector);
//! - `wav2vec2`: the Quranalign service's wav2vec2 letters model (offline 20 s blocks, int8 on zipformer's 7-bit kernels), native through
//!   recite_wav2vec2_* in ffi.rs (cargo feature `wav2vec2`, on by default; the Flutter plugin's build leaves it out).
//!
//! The web also loads standalone modules (zipformer, fastconformer, firered; wav2vec2 for Node / server use) built from this crate with one `module-*` feature each
//! (scripts/build-*.sh; Cargo.toml): the feature turns that module's `extern "C"` functions into wasm exports (no_mangle) and leaves the
//! rest of the crate out, so each .wasm has only its own exports. A normal build (the apps, the desktop dylib, recite_core.wasm) has none.

#[cfg(any(
    all(feature = "module-zipformer", feature = "module-fastconformer"),
    all(feature = "module-zipformer", feature = "module-firered"),
    all(feature = "module-fastconformer", feature = "module-firered"),
    all(feature = "module-wav2vec2", any(feature = "module-zipformer", feature = "module-fastconformer", feature = "module-firered")),
))]
compile_error!("at most one of the module-zipformer / module-fastconformer / module-firered / module-wav2vec2 features can be enabled: each builds one standalone wasm module");

/// Items of the core proper: left out of the standalone module builds.
macro_rules! core_only {
    ($($i:item)*) => {
        $(
            #[cfg(not(any(feature = "module-zipformer", feature = "module-fastconformer", feature = "module-firered", feature = "module-wav2vec2")))]
            $i
        )*
    };
}

core_only! {
    pub mod char_dp;
    pub mod corpus;
    pub mod host;
    pub mod letters;
    pub mod normalize;
    pub mod numeric;
    pub mod tracker;
    pub mod units;
    pub mod viterbi;
    #[cfg(not(feature = "lib-only"))]
    pub mod web;
    #[cfg(not(feature = "lib-only"))]
    mod ffi;
    #[cfg(not(feature = "lib-only"))]
    pub use ffi::*;
}

pub mod simd;
/// libm's maths (zipformer, and fastconformer / firered natively); wasm32 builds of the other modules use std's own calls, as before.
#[cfg(any(not(target_arch = "wasm32"), feature = "module-zipformer", feature = "module-wav2vec2"))]
#[allow(dead_code)]
pub(crate) mod mathf;

/// The full-Quran scan kernels in SIMD: wasm32 SIMD128, aarch64 NEON, x86_64 SSE at x86-64-v3 (build.rs `recite_simd`; other native
/// targets keep char_dp's scalar loops).
#[cfg(all(
    recite_simd,
    not(any(feature = "module-zipformer", feature = "module-fastconformer", feature = "module-firered", feature = "module-wav2vec2"))
))]
pub mod sgscan;

/// Tilawa's listener (native: the C API's recite_zipformer_*; wasm: the standalone module-zipformer build only).
/// Naml's core on the GPU (wgpu: Vulkan, Metal), feature `gpu`.
#[cfg(all(feature = "gpu", not(target_arch = "wasm32")))]
pub mod gpu;
/// Arm SME kernels (kernel mode 7) for the ternary cores, native aarch64.
#[cfg(target_arch = "aarch64")]
pub mod sme;
#[cfg(any(not(target_arch = "wasm32"), feature = "module-zipformer", feature = "module-wav2vec2"))]
pub mod zipformer;
/// Naml's listener (same).
#[cfg(any(not(target_arch = "wasm32"), feature = "module-fastconformer"))]
pub mod fastconformer;
/// FireRedStreamVad (same).
#[cfg(any(not(target_arch = "wasm32"), feature = "module-firered"))]
pub mod firered;
/// Offline wav2vec2 letters model on zipformer's 7-bit kernels (native: feature `wav2vec2`; wasm: `module-wav2vec2`).
#[cfg(any(all(not(target_arch = "wasm32"), feature = "wav2vec2"), feature = "module-wav2vec2"))]
pub mod wav2vec2;
