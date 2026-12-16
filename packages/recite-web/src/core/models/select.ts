/** Which catalog models satisfy a use case's Requirement (generic matching on outputs; knows no use case). */
import { MODELS } from './catalog.ts';
import type { ModelSpec, Need, Requirement, Runtime, RuntimeFiles } from './types.ts';

function meets(m: ModelSpec, n: Need): boolean {
  const fu = m.outputs.frames?.units;
  if (n.frames && !(fu && n.frames.scripts.includes(fu.script) && (n.frames.forms ?? ['runs']).includes(fu.form ?? 'runs'))) return false;
  if (n.tokens && !(m.outputs.tokens && (!n.tokens.scripts || n.tokens.scripts.includes(m.outputs.tokens.script)))) return false;
  if (n.vad && !m.outputs.vad) return false;
  return !!(n.frames || n.tokens || n.vad);
}

/** Does the model satisfy the requirement (any of its needs)? */
export function satisfies(m: ModelSpec, req: Requirement): boolean {
  return req.anyOf.some((n) => meets(m, n));
}

/** The catalog entries that satisfy the requirement, in catalog order. */
export function modelsFor(req: Requirement, catalog: readonly ModelSpec[] = MODELS): ModelSpec[] {
  return catalog.filter((m) => satisfies(m, req));
}

/** A catalog entry by id (undefined if none). */
export function modelById(id: string, catalog: readonly ModelSpec[] = MODELS): ModelSpec | undefined {
  return catalog.find((m) => m.id === id);
}

/** A model's files for one runtime (undefined if it has none). */
export function runtimeFiles(m: ModelSpec, runtime: Runtime): RuntimeFiles | undefined {
  return m.runtimes.find((r) => r.runtime === runtime);
}
