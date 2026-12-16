//! Naml's core calls on a synthetic signal, for the Core ML export (scripts/coreml/): <core_tern.bin> <fe_cpu.bin> <layers> <head_out>
//! <out dir> [seconds]. The CPU core's exact-ternary fp32 kernel (mode 2) with the fp32 front end; writes frames.bin ([calls][6][512]
//! f32), filled.bin ([calls] u32), lp.bin ([calls][8][head_out / 2] f32).
use recite_core::fastconformer::native::{set_front_int8, Naml, TRACE, TRACE_ON};
use std::sync::atomic::Ordering;

fn synth(n: usize) -> Vec<f32> {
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

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (core, front) = (std::fs::read(&a[1]).unwrap(), std::fs::read(&a[2]).unwrap());
    let (layers, head_out): (usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap());
    let out = std::path::Path::new(&a[5]);
    let secs: f64 = a.get(6).map_or(8.0, |s| s.parse().unwrap());
    set_front_int8(false);
    let mut n = Naml::new(&core, &front, layers, head_out, Some(2)).unwrap();
    TRACE_ON.store(true, Ordering::Relaxed);
    let mut rows = Vec::new();
    for c in synth((secs * 16000.0) as usize).chunks(5120) {
        n.push(c, &mut rows);
    }
    n.flush(&mut rows);
    TRACE_ON.store(false, Ordering::Relaxed);
    let t = std::mem::take(&mut *TRACE.lock().unwrap());
    let f32s = |v: &mut Vec<u8>, x: &[f32]| v.extend(x.iter().flat_map(|f| f.to_le_bytes()));
    let (mut fr, mut fi, mut lp) = (Vec::new(), Vec::new(), Vec::new());
    for (f, filled, l) in &t {
        f32s(&mut fr, f);
        fi.extend((*filled as u32).to_le_bytes());
        f32s(&mut lp, l);
    }
    std::fs::write(out.join("frames.bin"), fr).unwrap();
    std::fs::write(out.join("filled.bin"), fi).unwrap();
    std::fs::write(out.join("lp.bin"), lp).unwrap();
    println!("calls {} classes {}", t.len(), head_out / 2);
}
