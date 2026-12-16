/**
 * core/models: THE model layer. The catalog (every model the use cases can take, as data), the requirement matching, the one runner
 * interface (ModelRunner) and its adapters per runtime: the S8 window on the wasm ternary core or on an injected ONNX Runtime, and
 * runFrames (the frames of a recording, collected or streamed), the S8 core on WebGPU (web only, GPU injected), and Tilawa v2's listener on its wasm core (zipformer)
 * (./tilawa/), wav2vec2 letters on its wasm int8 core (./wav2vec2/, offline 20 s blocks), the VAD (./vad/: StreamingVad, FireRed, vadSegmented) and the letter cores / Bayān on the VAD's segments (./fastconformer/). Platform-free: module / weight bytes and the ONNX Runtime are injected by the caller.
 */
export * from './types.ts';
export * from './catalog.ts';
export * from './select.ts';
export * from './modelRunner.ts';
export * from './frames.ts';
export * from './ctcRunner.ts';
export * from './s8Window.ts';
export * from './segmentText.ts';
export * from './s8WasmRunner.ts';
export * from './ternaryCore.ts';
export * from './onnx.ts';
export * from './fastConformerWebGpuCore.ts';
export * from './tilawa/zipformerCore.ts';
export * from './tilawa/tilawaRunner.ts';
export * from './tilawa/v2Tokens.ts';
export * from './vad/vad.ts';
export * from './vad/fireRedVad.ts';
export * from './vad/vadSegmented.ts';
export * from './fastconformer/fastConformerAsr.ts';
export * from './wav2vec2/wav2vec2Core.ts';
export * from './wav2vec2/wav2vec2Runner.ts';
