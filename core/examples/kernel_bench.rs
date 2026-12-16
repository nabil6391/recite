//! On-device kernel benchmark: Naml P8 (fastconformer) and Tilawa v2 Lite / Tiny (zipformer) on every kernel this CPU runs, one thread, on 20 s of
//! a synthetic signal: ms per step (Naml: 320 ms of audio) / per window (Tilawa: 320 ms), and whether each kernel's rows equal the
//! i16 kernel's bit for bit. SME (mode 7) per layout: SME2 LUTI2 2-bit (KleidiAI's order), SME shift 2-bit, int8-unpacked (4x the weights).
//!
//!   cargo build --release --example kernel_bench --target aarch64-linux-android   (or aarch64-apple-darwin, aarch64-unknown-linux-gnu)
//!   adb push target/aarch64-linux-android/release/examples/kernel_bench /data/local/tmp/
//!   adb push public/models/fastconformer/s8l10_P8_core_tern.bin public/models/fastconformer/s8l10_fe_C4R2_cpu.bin \
//!            public/models/tilawa/tilawa_v2_lite_tern_tz.bin public/models/tilawa/tilawa_v2_tiny_tern_tz.bin /data/local/tmp/
//!   adb shell 'cd /data/local/tmp && ./kernel_bench .'
//!
//! With `--features gpu` (and s8l10_P8_core_gpu.bin in the dir): Naml P8 with its core on the GPU too (Vulkan / Metal, f16 and f32), and
//! Tilawa with its encoder on the GPU (the front end on the CPU's best kernel; the same weight files).
//!
//! Args: <dir with the four model files> [seconds of audio, default 20] [repeats, default 3: the best is printed]. Naml's front end
//! runs as the native default (int8 GEMMs; `--fp32-front` for the web's fp32).
use recite_core::fastconformer::native::{set_front_int8, Naml};
use recite_core::zipformer::native::Listener;
use std::path::Path;
use std::time::Instant;

fn synth(n: usize) -> Vec<f32> {
    // a voiced-like signal: a few harmonics with a slow pitch glide, plus noise (as the conformance generators)
    let mut s: u32 = 12345;
    (0..n)
        .map(|i| {
            let t = i as f32 / 16000.0;
            let f0 = 140.0 + 30.0 * (t * 0.7).sin();
            let mut v = 0.0;
            for h in 1..6 {
                v += (2.0 * std::f32::consts::PI * f0 * h as f32 * t).sin() / h as f32;
            }
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            0.2 * v + 0.02 * ((s >> 8) as f32 / 16777216.0 - 0.5)
        })
        .collect()
}

#[cfg(target_arch = "aarch64")]
fn kernels() -> Vec<(i32, u8, &'static str)> {
    let mut v = vec![(1, 0, "i16"), (4, 0, "r16")];
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        v.push((0, 0, "r8 sdot"));
    }
    if std::arch::is_aarch64_feature_detected!("i8mm") {
        v.push((6, 0, "r8mm smmla"));
    }
    if recite_core::sme::available() {
        if recite_core::sme::has_sme2() {
            v.push((7, 2, "sme2 luti2"));
        }
        v.push((7, 1, "sme shift"));
        v.push((7, 3, "sme int8"));
    }
    v
}
#[cfg(not(target_arch = "aarch64"))]
fn kernels() -> Vec<(i32, u8, &'static str)> {
    vec![(1, 0, "i16"), (4, 0, "r16"), (0, 0, "r8")]
}

/// 0 = the default SME layout, 1 shift (SME), 2 lut (SME2), 3 int8
fn set_layout(_l: u8) {
    #[cfg(target_arch = "aarch64")]
    {
        use recite_core::sme::{set_layout, Layout};
        set_layout(match _l {
            1 => Some(Layout::Shift),
            2 => Some(Layout::Lut),
            3 => Some(Layout::Int8),
            _ => None,
        });
    }
}

/// Best of `reps` runs: (ms per step, rows)
fn time(reps: usize, mut run: impl FnMut() -> Vec<f32>) -> (f64, Vec<f32>, usize) {
    let mut best = f64::MAX;
    let mut rows = Vec::new();
    for _ in 0..reps {
        let t = Instant::now();
        rows = run();
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
    }
    (best, rows, 0)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let fp32_front = a.iter().any(|x| x == "--fp32-front");
    let a: Vec<&String> = a.iter().filter(|x| !x.starts_with("--")).collect();
    let dir = Path::new(a.get(1).map(|s| s.as_str()).unwrap_or("."));
    let secs: f64 = a.get(2).map_or(20.0, |s| s.parse().unwrap());
    let reps: usize = a.get(3).map_or(3, |s| s.parse().unwrap());
    let audio = synth((secs * 16000.0) as usize);
    let steps = (secs / 0.32).ceil();
    #[cfg(target_arch = "aarch64")]
    if recite_core::sme::available() {
        println!("SME: yes, streaming vector {} bits", recite_core::sme::vl() * 8);
    } else {
        println!("SME: no");
    }
    set_front_int8(!fp32_front);
    let read = |f: &str| std::fs::read(dir.join(f)).unwrap_or_else(|e| panic!("{}: {e}", dir.join(f).display()));

    println!("\nNaml P8 ({} front end), {secs} s of audio, ms per 320 ms step (best of {reps}):", if fp32_front { "fp32" } else { "int8" });
    let (core, front) = (read("s8l10_P8_core_tern.bin"), read("s8l10_fe_C4R2_cpu.bin"));
    let mut reference: Option<Vec<f32>> = None;
    for (mode, layout, name) in kernels() {
        set_layout(layout);
        let mut n = Naml::new(&core, &front, 8, 180, Some(mode)).unwrap();
        // one untimed pass: the SME weights are packed on the first call
        let warm = |n: &mut Naml| {
            n.reset();
            let mut out = Vec::new();
            for c in audio.chunks(5120) {
                n.push(c, &mut out);
            }
            n.flush(&mut out);
            out
        };
        warm(&mut n);
        let (ms, rows, _) = time(reps, || warm(&mut n));
        let same = reference.get_or_insert_with(|| rows.clone()).iter().zip(&rows).all(|(x, y)| x.to_bits() == y.to_bits());
        let ran = if n.mode() == mode { "" } else { "  (FELL BACK to i16: the known-answer check failed)" };
        println!("  mode {mode} {name:<11} {:7.2} ms/step  {:6.1}x real time  rows {}{ran}", ms / steps, secs * 1e3 / ms, if same { "= i16" } else { "DIFFER" });
    }

    #[cfg(feature = "gpu")]
    if dir.join("s8l10_P8_core_gpu.bin").exists() {
        let gcore = read("s8l10_P8_core_gpu.bin");
        for f16 in [true, false] {
            match Naml::new_gpu(&gcore, &front, recite_core::gpu::GpuOptions { f16, subgroups: false }) {
                Ok(mut n) => {
                    let warm = |n: &mut Naml| {
                        n.reset();
                        let mut out = Vec::new();
                        for c in audio.chunks(5120) {
                            n.push(c, &mut out);
                        }
                        n.flush(&mut out);
                        out
                    };
                    warm(&mut n);
                    let (ms, rows, _) = time(reps, || warm(&mut n));
                    let r = reference.as_ref().unwrap();
                    let dmax = rows.iter().zip(r).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    println!("  GPU {:<14} {:7.2} ms/step  {:6.1}x real time  max |dlogp| vs i16 {dmax:.2e}  [{}]", if f16 { "(f16 asked)" } else { "(f32)" }, ms / steps, secs * 1e3 / ms, n.gpu_adapter().unwrap());
                }
                Err(e) => println!("  GPU: {e}"),
            }
        }
    }

    for (label, file) in [("Tilawa v2 Lite", "tilawa_v2_lite_tern_tz.bin"), ("Tilawa v2 Tiny", "tilawa_v2_tiny_tern_tz.bin")] {
        println!("\n{label}, {secs} s of audio, ms per 320 ms window (best of {reps}):");
        let w = read(file);
        let mut reference: Option<Vec<f32>> = None;
        for (mode, layout, name) in kernels() {
            set_layout(layout);
            let mut l = Listener::new(&w, None, Some(mode), -23.0259).unwrap();
            let warm = |l: &mut Listener| {
                l.reset();
                let mut out = Vec::new();
                for c in audio.chunks(5120) {
                    l.push(c, &mut out);
                }
                l.flush(&mut out);
                out
            };
            warm(&mut l);
            let (ms, rows, _) = time(reps, || warm(&mut l));
            let same = reference.get_or_insert_with(|| rows.clone()).iter().zip(&rows).all(|(x, y)| x.to_bits() == y.to_bits());
            let ran = if l.mode() == mode { "" } else { "  (FELL BACK to i16: the known-answer check failed)" };
            println!("  mode {mode} {name:<11} {:7.2} ms/window {:6.1}x real time  rows {}{ran}", ms / steps, secs * 1e3 / ms, if same { "= i16" } else { "DIFFER" });
        }
        #[cfg(feature = "gpu")]
        {
            set_layout(0);
            match Listener::new_gpu(&w, None, None, -23.0259) {
                Ok(mut l) => {
                    let warm = |l: &mut Listener| {
                        l.reset();
                        let mut out = Vec::new();
                        for c in audio.chunks(5120) {
                            l.push(c, &mut out);
                        }
                        l.flush(&mut out);
                        out
                    };
                    warm(&mut l);
                    let (ms, rows, _) = time(reps, || warm(&mut l));
                    let r = reference.as_ref().unwrap();
                    let dmax = rows.iter().zip(r).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    println!("  GPU encoder    {:7.2} ms/window {:6.1}x real time  max |dlogp| vs i16 {dmax:.2e}  [{}]", ms / steps, secs * 1e3 / ms, l.gpu_adapter().unwrap());
                }
                Err(e) => println!("  GPU: {e}"),
            }
        }
    }
    set_layout(0);
}
