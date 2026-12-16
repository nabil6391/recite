/** Doubling-capacity growable Float32Array buffer to avoid O(N^2) append/slice copies in streaming audio sources. */
export class FloatBuf {
  private buf = new Float32Array(0);
  private len = 0;
  private readonly minCap: number;

  constructor(minCap = 4096) {
    this.minCap = minCap;
  }

  get length(): number {
    return this.len;
  }

  append(samples: Float32Array): void {
    const need = this.len + samples.length;
    if (need > this.buf.length) {
      const next = new Float32Array(Math.max(this.buf.length * 2, need, this.minCap));
      next.set(this.buf.subarray(0, this.len));
      this.buf = next;
    }
    this.buf.set(samples, this.len);
    this.len = need;
  }

  subarray(start = 0, end = this.len): Float32Array {
    return this.buf.subarray(start, end);
  }

  dropFront(count: number): void {
    if (count <= 0) return;
    if (count >= this.len) {
      this.len = 0;
      return;
    }
    this.buf.copyWithin(0, count, this.len);
    this.len -= count;
  }

  clear(): void {
    this.buf = new Float32Array(0);
    this.len = 0;
  }
}
