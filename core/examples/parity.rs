//! Native parity check against the wasm module (the rows the SDK's s8Window emits): parity <core> <front> <layers> <head_out> <mode|-> <audio.f32> <out.f32>
//! Feeds the audio in 2560-sample pushes, then flush, and writes every row (f32 little-endian).
use std::fs;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let core = fs::read(&a[1]).unwrap();
    let front = fs::read(&a[2]).unwrap();
    let (layers, head_out): (usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap());
    let mode = if a[5] == "-" { None } else { Some(a[5].parse().unwrap()) };
    let bytes = fs::read(&a[6]).unwrap();
    let audio: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let mut n = recite_core::fastconformer::native::Naml::new(&core, &front, layers, head_out, mode).unwrap();
    let mut rows = Vec::new();
    let t = std::time::Instant::now();
    for c in audio.chunks(2560) {
        n.push(c, &mut rows);
    }
    n.flush(&mut rows);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let out: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::write(&a[7], out).unwrap();
    let steps = n.frames() / 8;
    eprintln!("mode {} k {} rows {} in {:.0} ms ({:.2} s audio, {:.2} ms/step)", n.mode(), n.k(), rows.len() / n.k(), ms, audio.len() as f64 / 16000.0, ms / steps as f64);
}
