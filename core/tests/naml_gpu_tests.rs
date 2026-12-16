//! Feature `gpu`: Naml's core on the GPU (src/gpu.rs, wgpu) against the CPU core's exact-ternary fp32 kernel (mode 2, the same maths in
//! another summation order), both with the fp32 front end, on the conformance signal: max |dlogp| and argmax agreement, f16 off and
//! on. Needs a Vulkan / Metal adapter (in CI / here: Mesa's lavapipe, VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json);
//! skipped without one or without the model files.
#![cfg(feature = "gpu")]
use recite_core::gpu::GpuOptions;
use recite_core::fastconformer::native::{set_front_int8, Naml};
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


fn run(n: &mut Naml, audio: &[f32]) -> Vec<f32> {
    let mut out = Vec::new();
    for c in audio.chunks(5120) {
        n.push(c, &mut out);
    }
    n.flush(&mut out);
    out
}

#[test]
fn naml_gpu_matches_cpu_f32() {
    let m = root().join("public/models/fastconformer");
    let front = std::fs::read(m.join("s8l10_fe_C4R2_cpu.bin"));
    if front.as_ref().map_or(true, |b| b.len() < 1000) {
        eprintln!("skipped: no Naml model files (git lfs pull)");
        return;
    }
    let front = front.unwrap();
    let audio = synth(16000 * 6);
    set_front_int8(false);
    for (name, cpu, gpu, layers, head_out) in [("P8", "s8l10_P8_core_tern.bin", "s8l10_P8_core_gpu.bin", 8, 180), ("L10", "s8l10_L10_core_tern.bin", "s8l10_L10_core_gpu.bin", 10, 76)] {
        let want = {
            let mut n = Naml::new(&std::fs::read(m.join(cpu)).unwrap(), &front, layers, head_out, Some(2)).unwrap();
            run(&mut n, &audio)
        };
        let k = head_out / 2;
        for f16 in [false, true] {
            let g = Naml::new_gpu(&std::fs::read(m.join(gpu)).unwrap(), &front, GpuOptions { f16, subgroups: false });
            let mut n = match g {
                Ok(n) => n,
                Err(e) if e.contains("no Vulkan") => {
                    eprintln!("skipped: {e}");
                    set_front_int8(true);
                    return;
                }
                Err(e) => panic!("{name}: {e}"),
            };
            let got = run(&mut n, &audio);
            assert_eq!(got.len(), want.len(), "{name}: rows");
            let dmax = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let am = |v: &[f32]| v.chunks(k).map(|r| r.iter().enumerate().fold((0, f32::MIN), |m, (i, &x)| if x > m.1 { (i, x) } else { m }).0).collect::<Vec<_>>();
            let (a, b) = (am(&got), am(&want));
            let agree = a.iter().zip(&b).filter(|(p, q)| p == q).count();
            eprintln!("{name} on {} (f16 asked {f16}): max |dlogp| {dmax:.2e}, argmax {agree}/{} rows", n.gpu_adapter().unwrap(), a.len());
            // a reset gives the same rows (the caches on the GPU are cleared)
            n.reset();
            let again = run(&mut n, &audio);
            assert!(again.iter().zip(&got).all(|(x, y)| (x - y).abs() <= 1e-6 * (1.0 + y.abs())), "{name}: after reset");
            assert!(agree * 100 >= a.len() * 97, "{name}: argmax {agree}/{}", a.len());
            assert!(dmax < if f16 { 0.5 } else { 0.05 }, "{name}: max |dlogp| {dmax}");
        }
    }
    set_front_int8(true);
}
