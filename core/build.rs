//! Sets two cfgs from the target (no code generated):
//! - `recite_x86simd`: x86_64 built with SSE4.1 and FMA (`-C target-cpu=x86-64-v3` or newer: Intel Haswell 2013+, AMD Zen / Excavator):
//!   src/simd.rs then maps the wasm SIMD ops to SSE (its `x86` module) instead of the portable lane-by-lane loops. FMA is required because
//!   the shim's relaxed_madd is fused (as on ARM); without it the portable version calls a software fma.
//! - `recite_simd`: the target has real SIMD lanes behind the shim (wasm32 + simd128, aarch64 NEON, or `recite_x86simd`), so the SIMD
//!   full-Quran scan (src/sgscan.rs) is built and used instead of char_dp's scalar loops.
fn main() {
    println!("cargo::rustc-check-cfg=cfg(recite_simd)");
    println!("cargo::rustc-check-cfg=cfg(recite_x86simd)");
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let feats = std::env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let has = |f: &str| feats.split(',').any(|x| x == f);
    let x86 = arch == "x86_64" && has("sse4.1") && has("fma");
    if x86 {
        println!("cargo::rustc-cfg=recite_x86simd");
    }
    if x86 || arch == "aarch64" || (arch == "wasm32" && has("simd128")) {
        println!("cargo::rustc-cfg=recite_simd");
    }
}
