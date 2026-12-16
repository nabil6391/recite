//! The native Naml Tajweed listener (recite_fastconformer_*: native/recite-core/src/fastconformer built for this CPU) against the web app: the recorded tape of the web engine
//! (test/tapes/phoneme/s8p8-*/open-ikhlas.{json,f32}: its log-probs and greedy symbols, made on the ONNX core) on the same recording, fed in
//! the tape's chunks. The int8 kernels (r8, r16, i16) give the same bits, the exact-ternary f32 one rounding-level differences, the symbols
//! must be the web's. Skipped without the model files (git LFS). One test: the core is one listener per process.
#![cfg(not(target_arch = "wasm32"))]
use recite_core::naml_ffi::*;
use recite_core::tilawa_ffi::greedy_decode;
use recite_core::units::expand_unit;
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// 16 kHz mono PCM16 WAV -> samples in [-1, 1) (src/asr/wav.ts readWavPcm16).
fn read_wav(b: &[u8]) -> Vec<f32> {
    let mut i = 12;
    while i + 8 <= b.len() {
        let n = u32::from_le_bytes(b[i + 4..i + 8].try_into().unwrap()) as usize;
        if &b[i..i + 4] == b"data" {
            return b[i + 8..(i + 8 + n).min(b.len())].chunks_exact(2).map(|s| i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0).collect();
        }
        i += 8 + n + (n & 1);
    }
    panic!("no data chunk");
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// All rows of the recording through the C API, in `chunks` of samples (the last one's -1 = rest), then the flush.
unsafe fn run(s8: *mut ReciteFastConformer, audio: &[f32], chunks: &[i64]) -> Vec<f32> {
    let k = recite_fastconformer_k(s8);
    let mut out = Vec::new();
    let mut take = |n: i64| {
        assert!(n >= 0);
        if n > 0 {
            out.extend_from_slice(std::slice::from_raw_parts(recite_fastconformer_rows(s8), n as usize * k));
        }
    };
    let mut at = 0;
    for &c in chunks {
        let end = if c < 0 { audio.len() } else { (at + c as usize).min(audio.len()) };
        take(recite_fastconformer_push(s8, audio[at..end].as_ptr(), end - at));
        at = end;
    }
    take(recite_fastconformer_flush(s8));
    out
}

/// Edit distance between two symbol streams.
fn edits(a: &[String], b: &[String]) -> usize {
    let mut d: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut diag = d[0];
        d[0] = i;
        for j in 1..=b.len() {
            let up = d[j];
            d[j] = (diag + (a[i - 1] != b[j - 1]) as usize).min(d[j] + 1).min(d[j - 1] + 1);
            diag = up;
        }
    }
    d[b.len()]
}

fn argmax(row: &[f32]) -> usize {
    (0..row.len()).fold(0, |b, i| if row[i] > row[b] { i } else { b })
}

#[cfg(target_arch = "aarch64")]
fn cpu_has(m: i32) -> bool {
    match m {
        0 => std::arch::is_aarch64_feature_detected!("dotprod"),
        6 => std::arch::is_aarch64_feature_detected!("i8mm"),
        _ => true,
    }
}
#[cfg(not(target_arch = "aarch64"))]
fn cpu_has(m: i32) -> bool {
    m != 6
}

#[test]
fn naml_matches_the_web_engine_tape() {
    let m = root().join("public/models/fastconformer");
    let tape = root().join("test/tapes/phoneme/s8p8-s8l10_P8_core_C4R2_L70_nb8");
    let core = std::fs::read(m.join("s8l10_P8_core_tern.bin"));
    if core.as_ref().map_or(true, |b| b.len() < 1000) {
        eprintln!("skipped: no Naml Tajweed model files");
        return;
    }
    let core = core.unwrap();
    let front = std::fs::read(m.join("s8l10_fe_C4R2_cpu.bin")).unwrap();
    let units: serde_json::Value = serde_json::from_slice(&std::fs::read(m.join("s8l10_P8_units.json")).unwrap()).unwrap();
    let tokens: Vec<String> = units["units"].as_array().unwrap().iter().map(|u| expand_unit(u.as_str().unwrap())).collect();
    let blank = units["blank"].as_u64().unwrap() as usize;
    let audio = read_wav(&std::fs::read(root().join("test/recitations/open-ikhlas.wav")).unwrap());
    let tp: serde_json::Value = serde_json::from_slice(&std::fs::read(tape.join("open-ikhlas.json")).unwrap()).unwrap();
    let chunks: Vec<i64> = tp["calls"].as_array().unwrap().iter().map(|c| c[0].as_i64().unwrap()).collect();
    let want_syms: Vec<String> = tp["calls"].as_array().unwrap().iter().flat_map(|c| c[2].as_array().unwrap().iter().flat_map(|r| r["syms"].as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_string()))).collect();
    let want = f32s(&std::fs::read(tape.join("open-ikhlas.f32")).unwrap());
    let decode = |rows: &[f32]| greedy_decode(rows, 90, &tokens, blank, 0.04, &mut -1, &mut 0).0;
    unsafe {
        let mut reference: Option<Vec<u32>> = None;
        for mode in [-1, 0, 6, 4, 1, 2] {
            // r8 uses the 8-bit dot product instruction (sdot on aarch64), r8mm the i8mm one (smmla): not on a CPU without them
            if mode >= 0 && !cpu_has(mode) {
                eprintln!("mode {mode}: skipped, this CPU lacks the instruction");
                continue;
            }
            let s8 = recite_fastconformer_create(core.as_ptr(), core.len(), front.as_ptr(), front.len(), 8, 180, mode);
            assert!(!s8.is_null(), "mode {mode}: create failed");
            if mode == -1 {
                let best = recite_fastconformer_mode(s8);
                eprintln!("fastest kernel here = mode {best}");
                // one listener at a time
                assert!(recite_fastconformer_create(core.as_ptr(), core.len(), front.as_ptr(), front.len(), 8, 180, -1).is_null());
                let mut buf = [0i8; 256];
                let n = recite_core::tilawa_ffi::recite_zipformer_last_error(buf.as_mut_ptr() as *mut _, buf.len());
                let msg = std::str::from_utf8(std::slice::from_raw_parts(buf.as_ptr() as *const u8, n.min(255))).unwrap();
                assert!(msg.contains("one Naml"), "{msg}");
            }
            assert_eq!(recite_fastconformer_k(s8), 90);
            let got = run(s8, &audio, &chunks);
            // the rows of every 40 ms of the recording: ceil(samples / 1280) encoder frames, 2 rows each
            assert_eq!(got.len(), want.len(), "mode {mode}: rows");
            assert_eq!(got.len() / 90, 2 * audio.len().div_ceil(1280));
            let rows = got.len() / 90;
            let same_argmax = (0..rows).filter(|&t| argmax(&got[t * 90..(t + 1) * 90]) == argmax(&want[t * 90..(t + 1) * 90])).count();
            let max_diff = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let syms = decode(&got);
            let sym_edits = edits(&syms, &want_syms);
            eprintln!("mode {mode}: {rows} rows, argmax = tape on {same_argmax}, max |lp - tape| {max_diff:.3}, {} symbols, {sym_edits} edits from the tape's {}", syms.len(), want_syms.len());
            if mode == 2 {
                // exact-ternary fp32 activations: not the int8 kernels' numbers, the same transcription up to rounding
                assert!(same_argmax * 100 >= rows * 97, "mode 2: argmax {same_argmax}/{rows}");
            } else {
                let bits: Vec<u32> = got.iter().map(|x| x.to_bits()).collect();
                match &reference {
                    None => reference = Some(bits),
                    Some(r) => assert!(*r == bits, "mode {mode}: not bit for bit the first kernel's rows"),
                }
                // against the ONNX core's tape: the kernels' int8 activations round differently, argmax slots may flip at boundaries
                assert!(same_argmax * 100 >= rows * 97, "mode {mode}: argmax {same_argmax}/{rows}");
                assert!(max_diff < 20.0 && sym_edits * 100 <= want_syms.len() * 3, "mode {mode}: {sym_edits} symbol edits from the tape");
            }
            // a reset gives the same rows again, whatever the push sizes
            recite_fastconformer_reset(s8);
            let again = run(s8, &audio, &[1000; 800]);
            assert_eq!(again.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "mode {mode}: after reset, 1000-sample pushes");
            recite_fastconformer_free(s8);
        }
        // a rejected file
        let bad = [0u8; 64];
        assert!(recite_fastconformer_create(bad.as_ptr(), bad.len(), front.as_ptr(), front.len(), 8, 180, -1).is_null());
        assert!(recite_fastconformer_create(core.as_ptr(), core.len(), bad.as_ptr(), bad.len(), 8, 180, -1).is_null());
    }
}
