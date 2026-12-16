//! The native FireRedStreamVad (src/firered, the module behind the web's firered_vad_*.wasm) against what the web app checks its wasm
//! module with: the Python FireRedVAD package's features and frame probabilities on three clips (test/firered/fixture.json, fp16 weights;
//! test/firered/fixture_tern.json, the torch ternary model), with the web tests' tolerances (test/fireRedVad.test.ts, fireRedVadTernary.test.ts),
//! and, on a real recitation (test/recitations/*.wav), that the stream's cut into feeds does not change a bit and that the r8 and i16
//! kernels agree on where the speech is. The clips' WAVs are the web tests' decode cache (test/cache/audio/test/firered/*.wav, made by any
//! `npx vitest run`); skipped without them or the weights (public/models/fastconformer, git LFS). One test: the core is one Vad per process.
#![cfg(not(target_arch = "wasm32"))]
use recite_core::firered::native::{Kernel, Vad};
use serde_json::Value;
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

fn b64(s: &str) -> Vec<u8> {
    let v = |c: u8| match c {
        b'A'..=b'Z' => c - b'A',
        b'a'..=b'z' => c - b'a' + 26,
        b'0'..=b'9' => c - b'0' + 52,
        b'+' => 62,
        _ => 63,
    } as u32;
    let s = s.trim_end_matches('=').as_bytes();
    let mut out = Vec::new();
    for c in s.chunks(4) {
        let n = c.iter().fold(0u32, |a, &x| a << 6 | v(x)) << (6 * (4 - c.len()));
        out.extend_from_slice(&n.to_be_bytes()[1..c.len()]);
    }
    out
}

fn f32s(s: &str) -> Vec<f32> {
    b64(s).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

/// The whole of `a` through the VAD in `feed`-sample calls (as the web's 80 ms feeds): raw probabilities and features.
fn stream(vad: &mut Vad, a: &[f32], feed: usize) -> (Vec<f32>, Vec<f32>) {
    vad.reset();
    let (mut raw, mut feats) = (Vec::new(), Vec::new());
    for c in a.chunks(feed) {
        vad.process(c, 32768.0, &mut raw, Some(&mut feats));
    }
    (raw, feats)
}

/// Frames where the smoothed score (the postprocessor's 5-frame mean) crosses 0.5 upwards: where the speech starts, for comparing kernels.
fn onsets(raw: &[f32]) -> Vec<usize> {
    let sm: Vec<f32> = (0..raw.len()).map(|i| raw[i.saturating_sub(4)..=i].iter().sum::<f32>() / (i - i.saturating_sub(4) + 1) as f32).collect();
    (1..sm.len()).filter(|&i| sm[i - 1] < 0.5 && sm[i] >= 0.5).collect()
}

#[test]
fn firered_vad_matches_the_python_reference_and_streams_consistently() {
    let models = root().join("public/models/fastconformer");
    let (fp16, tern) = (std::fs::read(models.join("fireredvad_stream_fp16.bin")).unwrap_or_default(), std::fs::read(models.join("fireredvad_stream_tern.bin")).unwrap_or_default());
    if fp16.len() < 1_000_000 || tern.len() < 100_000 {
        eprintln!("skipped: no FireRed VAD weights (git LFS)");
        return;
    }
    let fx: Value = serde_json::from_slice(&std::fs::read(root().join("test/firered/fixture.json")).unwrap()).unwrap();
    let fxt: Value = serde_json::from_slice(&std::fs::read(root().join("test/firered/fixture_tern.json")).unwrap()).unwrap();
    let cache = root().join("test/cache/audio/test/firered");
    let clip_audio = |c: &Value| -> Option<Vec<f32>> {
        let wav = std::fs::read(cache.join(format!("{}.wav", c["name"].as_str().unwrap()))).ok()?;
        let a = read_wav(&wav);
        let s = (c["start_s"].as_f64().unwrap() * 16000.0).round() as usize;
        Some(a[s..s + c["samples"].as_u64().unwrap() as usize].to_vec())
    };

    // fp16 weights (FRV1): features vs kaldi_native_fbank + CMVN, probabilities vs the torch model with the same fp16 matrices / the float model
    {
        let mut vad = Vad::new(&fp16, None).expect("fp16 weights");
        for c in fx["clips"].as_array().unwrap() {
            let name = c["name"].as_str().unwrap();
            let Some(a) = clip_audio(c) else {
                eprintln!("skipped: no decoded clip {name} (run `npx vitest run` once)");
                return;
            };
            let (raw, feats) = stream(&mut vad, &a, 1280);
            assert_eq!(raw.len() as u64, c["frames"].as_u64().unwrap(), "{name} frames");
            for r in c["feat"].as_array().unwrap() {
                let (from, f) = (r["from"].as_u64().unwrap() as usize, f32s(r["data"].as_str().unwrap()));
                let d = max_diff(&feats[from * 80..from * 80 + f.len()], &f);
                assert!(d < 5e-4, "{name} features: max |d| {d}");
            }
            let d16 = max_diff(&raw, &f32s(c["raw16"].as_str().unwrap()));
            assert!(d16 < 1e-4, "{name} p vs fp16 torch: {d16}");
            let d = max_diff(&raw, &f32s(c["raw"].as_str().unwrap()));
            assert!(d < 3e-3, "{name} p vs float torch: {d}");
            eprintln!("fp16 {name}: features ok, max |dp| vs fp16 torch {d16:.2e}, vs float torch {d:.2e}");
        }
    }
    // ternary weights (FRV2), both kernels (r8 where the CPU has the 8-bit dot product): probabilities vs the torch ternary model
    let kernels: Vec<Kernel> = [Kernel::I16, Kernel::R8].into_iter().collect();
    for k in kernels {
        let vad = Vad::new(&tern, Some(k));
        let mut vad = match vad {
            Ok(v) if v.kernel() == k => v,
            _ => {
                eprintln!("skipped kernel {k:?}: not available on this CPU");
                continue;
            }
        };
        for c in fxt["clips"].as_array().unwrap() {
            let name = c["name"].as_str().unwrap();
            let base = fx["clips"].as_array().unwrap().iter().find(|b| b["name"] == c["name"]).unwrap();
            let Some(a) = clip_audio(base) else { return };
            let (raw, _) = stream(&mut vad, &a, 1280);
            assert_eq!(raw.len() as u64, c["frames"].as_u64().unwrap(), "{name} frames");
            let d = max_diff(&raw, &f32s(c["raw"].as_str().unwrap()));
            assert!(d < 3e-3, "{name} ternary {k:?} p vs torch ternary: {d}");
            eprintln!("ternary {k:?} {name}: max |dp| vs torch ternary {d:.2e}");
        }
    }

    // a real recitation (test/recitations): the cut of the stream into feeds changes no bit; the kernels find the same speech
    let wav = std::fs::read(root().join("test/recitations/basm-baqarah.wav")).unwrap();
    let a: Vec<f32> = read_wav(&wav).into_iter().take(16000 * 20).collect();
    let mut vad = Vad::new(&tern, Some(Kernel::I16)).unwrap();
    let (one, _) = stream(&mut vad, &a, a.len());
    let (many, _) = stream(&mut vad, &a, 777);
    assert_eq!(one.len(), (a.len() - 400) / 160 + 1);
    assert!(one.iter().zip(&many).all(|(x, y)| x.to_bits() == y.to_bits()), "probabilities depend on the feed sizes");
    assert!(one.iter().filter(|&&p| p > 0.5).count() > 500, "a recitation: speech frames");
    drop(vad);
    if let Ok(mut r8) = Vad::new(&tern, Some(Kernel::R8)) {
        if r8.kernel() == Kernel::R8 {
            let (r, _) = stream(&mut r8, &a, 1280);
            let d = max_diff(&r, &one);
            assert!(d < 5e-3, "r8 vs i16 probabilities: {d}");
            assert_eq!(onsets(&r), onsets(&one), "the speech starts where the other kernel puts it");
            eprintln!("recitation: r8 vs i16 max |dp| {d:.2e}, {} speech onsets", onsets(&one).len());
        }
    }
}
