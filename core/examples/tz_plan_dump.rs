//! Dumps Tilawa's GPU plan (zipformer/gpu_plan.rs, TZG1) and a reference run, for the CoreML export (scripts/coreml/): <weights> <out dir>
//! [seconds]. Writes plan.bin (the TZG1 words), front.bin ([windows][16][d0] f32: the front end's rows, mode 2), pad.bin ([windows] u32),
//! lp.bin ([windows][8][vocab] f32: mode 2's log-probs for the same windows) over a synthetic signal.
use recite_core::zipformer::*;
use std::io::Write;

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

fn put(p: &std::path::Path, v: &[u8]) {
    std::fs::File::create(p).unwrap().write_all(v).unwrap();
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let w = std::fs::read(&a[1]).unwrap();
    let out = std::path::Path::new(&a[2]);
    let secs: f64 = a.get(3).map_or(8.0, |s| s.parse().unwrap());
    let audio = synth((secs * 16000.0) as usize);
    unsafe {
        assert_eq!(tz_init(w.as_ptr(), w.len()), 0);
        let plan = std::slice::from_raw_parts(gpu_plan::tz_gpu_plan(), gpu_plan::tz_gpu_plan_len());
        put(&out.join("plan.bin"), std::slice::from_raw_parts(plan.as_ptr() as *const u8, plan.len() * 4));
        let v = tz_vocab();
        let feed = |run: &mut dyn FnMut()| {
            tz_reset();
            for c in audio.chunks(5120) {
                std::ptr::copy_nonoverlapping(c.as_ptr(), tz_samples(c.len()), c.len());
                tz_feed(c.len());
                while tz_window() == 1 {
                    run();
                }
            }
        };
        let (mut front, mut pads, mut lp) = (Vec::<u8>::new(), Vec::<u8>::new(), Vec::<u8>::new());
        let in_len = plan[7] as usize; // [16][d0]
        feed(&mut || {
            let e = tz_front(2);
            front.extend_from_slice(std::slice::from_raw_parts(e as *const u8, in_len * 4));
            pads.extend_from_slice(&tz_gpu_pad().to_le_bytes());
        });
        feed(&mut || {
            tz_step(2);
            lp.extend_from_slice(std::slice::from_raw_parts(tz_logprobs() as *const u8, 8 * v * 4));
        });
        put(&out.join("front.bin"), &front);
        put(&out.join("pad.bin"), &pads);
        put(&out.join("lp.bin"), &lp);
        println!("windows {} vocab {v}", pads.len() / 4);
    }
}
