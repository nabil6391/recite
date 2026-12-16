//! Feature `gpu`: Tilawa's encoder on the GPU (src/zipformer/gpu_plan.rs on src/gpu.rs PlanGpu, wgpu) against the CPU's exact-ternary fp32
//! kernel (mode 2, the same maths in another order, CPU exp / tanh), both with the fp32 front end: v2 Lite and Tiny, CTC rows and v2
//! Lite's two P8x2 heads (on stack 1's tap and on the encoder output), on the conformance signal: max |dlogp| and argmax agreement, and a
//! reset reproducing the rows. Needs a Vulkan / Metal adapter (here: Mesa's lavapipe, VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json);
//! skipped without one or without the model files. One test: the core is one Listener per process.
#![cfg(feature = "gpu")]
use recite_core::zipformer::native::{Listener, MODE_GPU};
use std::path::PathBuf;

fn synth(n: usize) -> Vec<f32> {
    let mut s: u32 = 12345;
    (0..n)
        .map(|i| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = ((s >> 16) as f64 - 32768.0) / 32768.0 * 0.05;
            let t = i as f64 / 16000.0;
            let v = if (i / 8000) % 3 == 2 { 0.0 } else { 0.3 * (2.0 * std::f64::consts::PI * (150.0 + 40.0 * (t * 0.9).sin()) * t).sin() };
            (noise + v) as f32
        })
        .collect()
}

fn run(l: &mut Listener, audio: &[f32]) -> Vec<f32> {
    let mut out = Vec::new();
    for c in audio.chunks(5120) {
        l.push(c, &mut out);
    }
    l.flush(&mut out);
    out
}

fn argmax(r: &[f32]) -> usize {
    r.iter().enumerate().fold(0, |b, (i, &v)| if v > r[b] { i } else { b })
}

#[test]
fn tilawa_gpu_matches_cpu_f32() {
    let m = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../public/models/tilawa");
    if std::fs::read(m.join("tilawa_v2_lite_tern_tz.bin")).map_or(true, |b| b.len() < 1000) {
        eprintln!("skipped: no Tilawa model files (git lfs pull)");
        return;
    }
    let audio = synth(16000 * 12);
    for (w, head) in [
        ("tilawa_v2_lite_tern_tz.bin", None),
        ("tilawa_v2_tiny_tern_tz.bin", None),
        ("tilawa_v2_lite_tern_tz.bin", Some("tilawa_v2_lite_i1_P8x2_head.bin")),
        ("tilawa_v2_lite_tern_tz.bin", Some("tilawa_v2_lite_final_P8x2_head.bin")),
    ] {
        let wb = std::fs::read(m.join(w)).unwrap();
        let hb = head.map(|h| std::fs::read(m.join(h)).unwrap());
        let (want, k) = {
            let mut l = Listener::new(&wb, hb.as_deref(), Some(2), -23.0259).unwrap();
            (run(&mut l, &audio), l.k())
        };
        let mut l = match Listener::new_gpu(&wb, hb.as_deref(), Some(2), -23.0259) {
            Ok(l) => l,
            Err(e) if e.contains("no Vulkan") => {
                eprintln!("skipped: {e}");
                return;
            }
            Err(e) => panic!("{e}"),
        };
        assert_eq!(l.mode(), MODE_GPU);
        let got = run(&mut l, &audio);
        assert_eq!(got.len(), want.len());
        let dmax = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let rows = want.len() / k;
        let same = (0..rows).filter(|&r| argmax(&got[r * k..(r + 1) * k]) == argmax(&want[r * k..(r + 1) * k])).count();
        eprintln!("{w} {head:?} on {}: max |dlogp| {dmax:.2e}, argmax {same}/{rows}", l.gpu_adapter().unwrap());
        assert!(dmax < 2e-2, "max |dlogp| {dmax}");
        assert!(same * 100 >= rows * 99, "argmax {same}/{rows}");
        l.reset();
        let again = run(&mut l, &audio);
        let dr = again.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(dr < 1e-5, "reset: {dr}");
        drop(l);
    }
}
