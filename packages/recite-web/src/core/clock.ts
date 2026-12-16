/**
 * A millisecond clock for the profiling counters only (TajweedStream.ms, the host's decodeMs): never read by tracking or the analysis,
 * so ports may return 0 (or their platform's monotonic clock). performance.now() where the runtime has it (browsers, Node 16+).
 */
export function nowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : 0;
}
