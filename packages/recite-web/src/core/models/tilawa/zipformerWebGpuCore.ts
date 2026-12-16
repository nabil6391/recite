/**
 * Tilawa's encoder (the Zipformer2 stacks + the CTC head) on WebGPU, no ONNX Runtime: a generic executor of the GPU plan the zipformer module
 * builds from its loaded model (native/recite-core/src/zipformer/gpu_plan.rs, tz_gpu_plan: the weights in GPU layout, the WGSL shaders and the
 * dispatch list, ~460 dispatches for v2 Lite), the same plan the native library runs through wgpu (src/gpu.rs PlanGpu: checked there against
 * the CPU's fp32 kernel, max |dlogp| ~1e-4). The front end and a head stay in the module (ZipformerCore: tz_front, tz_head); `ZipformerCore.setGpu`
 * moves the encoder here after a known-answer check against the module's fp32 kernel.
 *
 * One bind-group layout for every shader: W (weights), A (activations: word 0 the window's padding count, the input, scratch, the taps, the
 * output), Ci / Co (the encoder caches before / after the step, two copies swapped every step), the op's 16 parameters (a uniform at a
 * dynamic offset, 256 bytes per op). One command buffer and one readback (the log-probs, and a head's tap) per window.
 *
 * Web only (the catalog's 'webgpu' runtime of the Tilawa models). The GPU is injected: `create(plan, navigator.gpu)` or `fromDevice(plan, device)`.
 */
/* eslint-disable @typescript-eslint/no-explicit-any */
import type { GpuLike } from '../fastConformerWebGpuCore.ts';
import type { ZipformerEncoderGpu } from './zipformerCore.ts';

type Gpu = any;
const U = { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, STORAGE: 128 } as const;
const COMPUTE = 4, MAP_READ = 1, SLOT = 256;
const MAGIC = 0x31475a54; // 'TZG1'

interface Plan {
  shaders: string[]; ops: { sh: number; groups: number; prm: Uint32Array }[]; w: Uint32Array;
  aLen: number; cLen: number; inOff: number; inLen: number; outOff: number; outLen: number; taps: [number, number][];
}

/** tz_gpu_plan's words (gpu_plan.rs Plan::serialize). */
export function parseTzGpuPlan(words: Uint32Array): Plan {
  if (words[0] !== MAGIC) throw new Error('tz WebGPU core: not a TZG1 plan');
  const [nsh, nops, wlen, aLen, cLen, inOff, inLen, outOff, outLen, ntaps] = words.subarray(1, 11);
  let o = 11;
  const taps: [number, number][] = [];
  for (let i = 0; i < ntaps; i++, o += 2) taps.push([words[o], words[o + 1]]);
  const dec = new TextDecoder(), shaders: string[] = [];
  for (let i = 0; i < nsh; i++) {
    const n = words[o++];
    shaders.push(dec.decode(new Uint8Array(words.buffer, words.byteOffset + o * 4, n)));
    o += Math.ceil(n / 4);
  }
  const ops = [];
  for (let i = 0; i < nops; i++, o += 18) ops.push({ sh: words[o], groups: words[o + 1], prm: words.subarray(o + 2, o + 18) });
  const w = words.subarray(o, o + wlen);
  if (w.length !== wlen) throw new Error('tz WebGPU core: truncated plan');
  return { shaders, ops, w, aLen, cLen, inOff, inLen, outOff, outLen, taps };
}

export class ZipformerWebGpuCore implements ZipformerEncoderGpu {
  private dev: Gpu;
  private pipes: Gpu[] = [];
  private ops: { p: number; n: number }[] = [];
  private bgs!: Gpu[];
  private A!: Gpu;
  private C!: Gpu[];
  private staging!: Gpu;
  private par = 0;
  private lost: string | null = null;
  private readonly plan: Plan;
  private readonly padWord = new Uint32Array(1);
  /** Floats of the input (the front end's [16][d0]) and dispatches per window. */
  readonly inLen: number;
  readonly dispatches: number;

  /** `plan`: ZipformerCore.gpuPlan(); `gpu`: `navigator.gpu`. Throws when there is no WebGPU adapter / device or the plan does not validate. */
  static async create(plan: Uint32Array, gpu: GpuLike | null | undefined): Promise<ZipformerWebGpuCore> {
    if (!gpu) throw new Error('WebGPU is not available');
    const adapter = (await gpu.requestAdapter({ powerPreference: 'high-performance' })) as Gpu;
    if (!adapter) throw new Error('no WebGPU adapter');
    return ZipformerWebGpuCore.fromDevice(plan, await adapter.requestDevice());
  }

  /** On a GPUDevice of the caller's (default limits are enough). `destroy()` destroys that device. */
  static async fromDevice(plan: Uint32Array, device: unknown): Promise<ZipformerWebGpuCore> {
    const dev = device as Gpu;
    const scope = typeof dev.pushErrorScope === 'function';
    if (scope) dev.pushErrorScope('validation');
    let core: ZipformerWebGpuCore;
    try {
      core = new ZipformerWebGpuCore(dev, parseTzGpuPlan(plan));
    } catch (e) {
      if (scope) await dev.popErrorScope().catch(() => undefined);
      throw e;
    }
    if (scope) {
      const err = await dev.popErrorScope();
      if (err) throw new Error('tz WebGPU core validation: ' + err.message);
    }
    await dev.queue.onSubmittedWorkDone();
    return core;
  }

  private constructor(dev: Gpu, plan: Plan) {
    this.dev = dev;
    this.plan = plan;
    this.inLen = plan.inLen;
    this.dispatches = plan.ops.length;
    dev.lost?.then((i: { message: string }) => { this.lost = i.message || 'device lost'; });
    const buf = (bytes: number, usage: number) => dev.createBuffer({ size: Math.max(16, Math.ceil(bytes / 16) * 16), usage });
    const W = buf(plan.w.byteLength, U.STORAGE | U.COPY_DST);
    dev.queue.writeBuffer(W, 0, plan.w.buffer, plan.w.byteOffset, plan.w.byteLength);
    this.A = buf(plan.aLen * 4, U.STORAGE | U.COPY_SRC | U.COPY_DST);
    this.C = [buf(plan.cLen * 4, U.STORAGE | U.COPY_DST), buf(plan.cLen * 4, U.STORAGE | U.COPY_DST)];
    const prm = new Uint32Array(plan.ops.length * SLOT / 4);
    plan.ops.forEach((op, i) => prm.set(op.prm, i * SLOT / 4));
    const P = buf(prm.byteLength, U.UNIFORM | U.COPY_DST);
    dev.queue.writeBuffer(P, 0, prm);
    const e = (binding: number, type: string, hasDynamicOffset = false) => ({ binding, visibility: COMPUTE, buffer: { type, hasDynamicOffset } });
    const bgl = dev.createBindGroupLayout({ entries: [e(0, 'read-only-storage'), e(1, 'storage'), e(2, 'storage'), e(3, 'storage'), e(4, 'uniform', true)] });
    const layout = dev.createPipelineLayout({ bindGroupLayouts: [bgl] });
    this.pipes = plan.shaders.map((code) => dev.createComputePipeline({ layout, compute: { module: dev.createShaderModule({ code }), entryPoint: 'main' } }));
    const bg = (ci: Gpu, co: Gpu) => dev.createBindGroup({ layout: bgl, entries: [
      { binding: 0, resource: { buffer: W } }, { binding: 1, resource: { buffer: this.A } }, { binding: 2, resource: { buffer: ci } },
      { binding: 3, resource: { buffer: co } }, { binding: 4, resource: { buffer: P, offset: 0, size: 64 } }] });
    this.bgs = [bg(this.C[0], this.C[1]), bg(this.C[1], this.C[0])];
    this.ops = plan.ops.map((o) => ({ p: o.sh, n: o.groups }));
    const tapMax = Math.max(0, ...plan.taps.map((t) => t[1]));
    this.staging = dev.createBuffer({ size: (plan.outLen + tapMax) * 4, usage: U.MAP_READ | U.COPY_DST });
    this.reset();
  }

  /** Zero the caches (a new recitation). */
  reset(): void {
    if (this.lost) return;
    const enc = this.dev.createCommandEncoder();
    for (const b of this.C) enc.clearBuffer(b);
    this.dev.queue.submit([enc.finish()]);
    this.par = 0;
  }

  /** One window: `input` the front end's rows (tz_front), `pad` tz_gpu_pad(); the [8][vocab] log-probs, and tap `tap` (tz_tap index) for a head. */
  async step(input: Float32Array, pad: number, tap?: number): Promise<{ lp: Float32Array; tap?: Float32Array }> {
    if (this.lost) throw new Error('tz WebGPU core: ' + this.lost);
    const q = this.dev.queue, p = this.plan;
    this.padWord[0] = pad;
    q.writeBuffer(this.A, 0, this.padWord);
    q.writeBuffer(this.A, p.inOff * 4, input.buffer, input.byteOffset, p.inLen * 4);
    const enc = this.dev.createCommandEncoder();
    const pass = enc.beginComputePass();
    const bg = this.bgs[this.par], off = [0];
    for (let i = 0; i < this.ops.length; i++) {
      const op = this.ops[i];
      off[0] = i * SLOT;
      pass.setPipeline(this.pipes[op.p]);
      pass.setBindGroup(0, bg, off);
      pass.dispatchWorkgroups(op.n);
    }
    pass.end();
    const n = p.outLen * 4, t = tap === undefined ? null : p.taps[tap];
    enc.copyBufferToBuffer(this.A, p.outOff * 4, this.staging, 0, n);
    if (t) enc.copyBufferToBuffer(this.A, t[0] * 4, this.staging, n, t[1] * 4);
    q.submit([enc.finish()]);
    this.par ^= 1;
    const total = n + (t ? t[1] * 4 : 0);
    await this.staging.mapAsync(MAP_READ, 0, total);
    try {
      const all = new Float32Array(this.staging.getMappedRange(0, total));
      return { lp: all.slice(0, p.outLen), tap: t ? all.slice(p.outLen) : undefined };
    } finally {
      this.staging.unmap();
    }
  }

  destroy(): void { this.dev.destroy(); }
}
