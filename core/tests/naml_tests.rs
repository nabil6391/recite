//! Native Naml (recite_fastconformer_*: native/fastconformer built for this CPU) against the web app's runner: the rows of
//! packages/recite-sdk/conformance/fastconformer (scripts/make-naml-vectors.ts, s8Window + the wasm module, kernel r8 in Node) must come out bit
//! for bit, for the P8, L8 and L10 cores and every kernel this CPU runs, on the same synthetic signal. Skipped without the model files (git
//! LFS). One test: the core is one Naml per process.
#![cfg(not(target_arch = "wasm32"))]
use recite_core::naml_ffi::*;
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// make-tz-vectors.ts synth(), as make-naml-vectors.ts.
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

unsafe fn run(n: *mut ReciteFastConformer, audio: &[f32], chunk: usize) -> Vec<f32> {
    let k = recite_fastconformer_k(n);
    let mut out = Vec::new();
    let mut take = |r: i64| {
        assert!(r >= 0);
        if r > 0 {
            out.extend_from_slice(std::slice::from_raw_parts(recite_fastconformer_rows(n), r as usize * k));
        }
    };
    for c in audio.chunks(chunk) {
        take(recite_fastconformer_push(n, c.as_ptr(), c.len()));
    }
    take(recite_fastconformer_flush(n));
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
fn naml_matches_the_web_runner() {
    let m = root().join("public/models/fastconformer");
    let v = root().join("packages/recite-sdk/conformance/fastconformer");
    let front = std::fs::read(m.join("s8l10_fe_C4R2_cpu.bin"));
    if front.as_ref().map_or(true, |b| b.len() < 1000) {
        eprintln!("skipped: no Naml model files (git lfs pull)");
        return;
    }
    let front = front.unwrap();
    let index = std::fs::read_to_string(v.join("index.json")).unwrap();
    let samples: usize = field(&index, "samples").parse().unwrap();
    let chunk: usize = field(&index, "chunk").parse().unwrap();
    let audio = synth(samples);
    unsafe {
        for (name, file, layers, head_out) in [("P8", "s8l10_P8_core_tern.bin", 8, 180), ("L8", "s8l10_L8_core_tern.bin", 8, 76), ("L10", "s8l10_L10_core_tern.bin", 10, 76)] {
            let w = std::fs::read(m.join(file)).unwrap();
            let want: Vec<u32> = std::fs::read(v.join(format!("{name}.f32"))).unwrap().chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            // fp32 front end (the web app's): every kernel bit for bit the web runner's rows. int8 front end (the native default): every
            // kernel bit for bit the i16 kernel's int8 rows (run first), and how far they are from the fp32 rows (printed).
            for int8 in [false, true] {
            recite_fastconformer_set_front_int8(int8 as i32);
            let mut want = want.clone();
            // -1 = this CPU's fastest; 0 r8, 6 r8mm (aarch64 i8mm), 4 r16, 1 i16 (f32 is the exact-ternary reference, not these numbers)
            for mode in [1, -1, 0, 6, 7, 4] {
                if mode >= 0 && !cpu_has(mode) {
                    continue;
                }
                let n = recite_fastconformer_create(w.as_ptr(), w.len(), front.as_ptr(), front.len(), layers, head_out, mode);
                assert!(!n.is_null(), "{name}: create failed");
                if mode >= 0 {
                    assert_eq!(recite_fastconformer_mode(n), mode, "{name}: mode {mode} fell back (its known-answer check against i16 failed)");
                }
                if mode == -1 {
                    eprintln!("{name}: fastest kernel here = mode {}", recite_fastconformer_mode(n));
                    // one Naml per process
                    assert!(recite_fastconformer_create(w.as_ptr(), w.len(), front.as_ptr(), front.len(), layers, head_out, -1).is_null());
                    let mut buf = [0i8; 256];
                    let len = recite_fastconformer_last_error(buf.as_mut_ptr() as *mut _, buf.len());
                    let msg = std::str::from_utf8(std::slice::from_raw_parts(buf.as_ptr() as *const u8, len.min(255))).unwrap();
                    assert!(msg.contains("one Naml"), "{msg}");
                }
                let got: Vec<u32> = run(n, &audio, chunk).iter().map(|x| x.to_bits()).collect();
                if int8 && mode == 1 {
                    let k = recite_fastconformer_k(n);
                    let (a, b): (Vec<f32>, Vec<f32>) = (got.iter().map(|x| f32::from_bits(*x)).collect(), want.iter().map(|x| f32::from_bits(*x)).collect());
                    let dmax = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                    let am = |v: &[f32]| v.chunks(k).map(|r| r.iter().enumerate().fold((0, f32::MIN), |m, (i, &x)| if x > m.1 { (i, x) } else { m }).0).collect::<Vec<_>>();
                    let (x, y) = (am(&a), am(&b));
                    let agree = x.iter().zip(&y).filter(|(p, q)| p == q).count();
                    eprintln!("{name}: int8 front end vs fp32: max |dlogp| {dmax:.3}, argmax {agree}/{} rows", x.len());
                    want = got.clone();
                }
                assert_eq!(got.len(), want.len(), "{name} mode {mode}: values");
                let same = got.iter().zip(&want).filter(|(a, b)| a == b).count();
                assert_eq!(same, want.len(), "{name} mode {mode}: {same}/{} values bit-exact", want.len());
                // a reset gives the same rows again, whatever the push size
                recite_fastconformer_reset(n);
                let again: Vec<u32> = run(n, &audio, 1000).iter().map(|x| x.to_bits()).collect();
                assert!(again == want, "{name} mode {mode}: after reset, 1000-sample pushes");
                recite_fastconformer_free(n);
            }
            }
        }
        recite_fastconformer_set_front_int8(1);
        // a rejected file
        let bad = [0u8; 64];
        assert!(recite_fastconformer_create(bad.as_ptr(), bad.len(), front.as_ptr(), front.len(), 8, 180, -1).is_null());
    }
}
