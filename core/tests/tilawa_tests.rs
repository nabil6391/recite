//! The native Tilawa listener (recite_zipformer_*: native/recite-core/src/zipformer built for this CPU) against the web app's wasm module: the rows of
//! packages/recite-sdk/conformance/zipformer (scripts/make-tz-vectors.ts, kernel r8 in Node) must come out bit for bit, for every kernel, on
//! the same synthetic signal. Skipped without the model files (git LFS). One test: the core is one listener per process.
#![cfg(not(target_arch = "wasm32"))]
use recite_core::tilawa_ffi::*;
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// make-tz-vectors.ts synth(): LCG noise * 0.05 + a gated 200 Hz square wave of 0.2 (f64, rounded once to f32).
fn synth(n: usize) -> Vec<f32> {
    let mut s: u32 = 12345;
    (0..n)
        .map(|i| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = ((s >> 16) as f64 - 32768.0) / 32768.0 * 0.05;
            let sq = if (i / 4000) % 2 == 0 { if (i / 40) % 2 == 0 { 0.2 } else { -0.2 } } else { 0.0 };
            (noise + sq) as f32
        })
        .collect()
}

fn field<'a>(json: &'a str, key: &str) -> &'a str {
    let i = json.find(&format!("\"{key}\":")).unwrap() + key.len() + 3;
    let rest = json[i..].trim_start();
    let end = rest.find([',', '}', '\n']).unwrap();
    rest[..end].trim().trim_matches('"')
}

unsafe fn run(tz: *mut ReciteZipformer, audio: &[f32], chunk: usize) -> Vec<f32> {
    let k = recite_zipformer_k(tz);
    let mut out = Vec::new();
    let mut take = |n: i64| {
        assert!(n >= 0);
        if n > 0 {
            out.extend_from_slice(std::slice::from_raw_parts(recite_zipformer_rows(tz), n as usize * k));
        }
    };
    for c in audio.chunks(chunk) {
        take(recite_zipformer_push(tz, c.as_ptr(), c.len()));
    }
    take(recite_zipformer_flush(tz));
    out
}

#[cfg(target_arch = "aarch64")]
fn cpu_has(m: i32) -> bool {
    match m {
        0 => std::arch::is_aarch64_feature_detected!("dotprod"),
        6 => std::arch::is_aarch64_feature_detected!("i8mm"),
        7 => recite_core::sme::available(),
        _ => true,
    }
}
#[cfg(not(target_arch = "aarch64"))]
fn cpu_has(m: i32) -> bool {
    m != 6 && m != 7
}

#[test]
fn tilawa_listener_matches_the_wasm_module() {
    let m = root().join("public/models/tilawa");
    let v = root().join("packages/recite-sdk/conformance/zipformer");
    let lite = std::fs::read(m.join("tilawa_v2_lite_tern_tz.bin"));
    if lite.as_ref().map_or(true, |b| b.len() < 1000) {
        eprintln!("skipped: no Tilawa model files (git lfs pull)");
        return;
    }
    let index = std::fs::read_to_string(v.join("index.json")).unwrap();
    let samples: usize = field(&index, "samples").parse().unwrap();
    let chunk: usize = field(&index, "chunk").parse().unwrap();
    let pad: f32 = field(&index, "padValue").parse().unwrap();
    let audio = synth(samples);
    let cases = [("lite_ctc", "tilawa_v2_lite_tern_tz.bin", None), ("lite_i1", "tilawa_v2_lite_tern_tz.bin", Some("tilawa_v2_lite_i1_P8x2_head.bin")), ("tiny_ctc", "tilawa_v2_tiny_tern_tz.bin", None)];
    unsafe {
        for (name, weights, head) in cases {
            let w = std::fs::read(m.join(weights)).unwrap();
            let h = head.map(|f| std::fs::read(m.join(f)).unwrap());
            let want: Vec<f32> = std::fs::read(v.join(format!("{name}.f32"))).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            // -1 = this CPU's fastest; 0 r8, 6 r8mm, 4 r16, 1 i16, 2 f32 (f32 is the exact-ternary reference, not the int8 kernels' numbers)
            for mode in [-1, 0, 6, 7, 4, 1] {
                // r8 uses the 8-bit dot product (sdot on aarch64), r8mm the 8-bit matrix multiply (smmla, aarch64 only): not on a CPU without
                if mode >= 0 && !cpu_has(mode) {
                    continue;
                }
                let (hp, hl) = h.as_ref().map_or((std::ptr::null(), 0), |b| (b.as_ptr(), b.len()));
                let tz = recite_zipformer_create(w.as_ptr(), w.len(), hp, hl, mode, pad);
                assert!(!tz.is_null(), "{name}: create failed");
                if mode >= 0 {
                    assert_eq!(recite_zipformer_mode(tz), mode, "{name}: mode {mode} fell back (its known-answer check against i16 failed)");
                }
                if mode == -1 {
                    eprintln!("{name}: fastest kernel here = mode {}", recite_zipformer_mode(tz));
                }
                if mode == -1 {
                    // one listener per process
                    assert!(recite_zipformer_create(w.as_ptr(), w.len(), std::ptr::null(), 0, -1, pad).is_null());
                    let mut buf = [0i8; 256];
                    let n = recite_zipformer_last_error(buf.as_mut_ptr() as *mut _, buf.len());
                    let msg = std::str::from_utf8(std::slice::from_raw_parts(buf.as_ptr() as *const u8, n.min(255))).unwrap();
                    assert!(msg.contains("one Listener"), "{msg}");
                }
                let got = run(tz, &audio, chunk);
                assert_eq!(got.len(), want.len(), "{name} mode {mode}: rows");
                let same = got.iter().zip(&want).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
                assert_eq!(same, want.len(), "{name} mode {mode}: {same}/{} values bit-exact", want.len());
                // a reset gives the same rows again
                recite_zipformer_reset(tz);
                assert_eq!(run(tz, &audio, chunk.min(1000)).iter().map(|x| x.to_bits()).collect::<Vec<_>>(), want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "{name} mode {mode}: after reset, 1000-sample pushes");
                recite_zipformer_free(tz);
            }
        }
        // a rejected file
        let bad = [0u8; 64];
        assert!(recite_zipformer_create(bad.as_ptr(), bad.len(), std::ptr::null(), 0, -1, pad).is_null());
    }
}
