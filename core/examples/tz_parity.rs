//! Native parity check against the wasm module (the rows the SDK's tzSource emits): cargo run --release --example tz_parity -- <weights> <head|-> <mode|-> <pad> <audio.f32> <out.f32>
//! Feeds the audio in 2560-sample pushes, then flush, and writes every row (f32 little-endian). Used by the native port's check
//! (the native rows must equal the wasm module's, run on x86_64 and on aarch64 under qemu).
use std::fs;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let weights = fs::read(&a[1]).unwrap();
    let head = if a[2] == "-" { None } else { Some(fs::read(&a[2]).unwrap()) };
    let mode = if a[3] == "-" { None } else { Some(a[3].parse().unwrap()) };
    let pad: f32 = a[4].parse().unwrap();
    let bytes = fs::read(&a[5]).unwrap();
    let audio: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let mut l = recite_core::zipformer::native::Listener::new(&weights, head.as_deref(), mode, pad).unwrap();
    let mut rows = Vec::new();
    let t = std::time::Instant::now();
    for c in audio.chunks(2560) {
        l.push(c, &mut rows);
    }
    l.flush(&mut rows);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let out: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::write(&a[6], out).unwrap();
    eprintln!("mode {} k {} rows {} in {:.0} ms ({:.2} s audio)", l.mode(), l.k(), rows.len() / l.k(), ms, audio.len() as f64 / 16000.0);
}
