/**
 * The text of a VAD-segmented runner's batches (TokenBatch.seg: the letter engines, Bayān) as segment transcripts, the way speech_quran_poc's
 * NemoAsrProcessor reports them: a segment's tokens grow with its batches (or are replaced: seg.replace, Bayān's re-decodes); when it
 * closes (seg.final) its final text is reported if it differs from the last partial; after the call, the open segment's text is reported
 * as a partial when it changed. Text = the tokens joined, '▁' -> ' ', whitespace runs collapsed, trimmed.
 * FastConformerAsr's FcUpdate (../fastconformer/fastConformerAsr.ts) and the letter tracker (../../tracker/letters.ts) read it.
 */
import type { TokenBatch } from './modelRunner.ts';

export interface SegmentTranscript {
  text: string;
  /** The segment (0, 1, ... since reset). */
  segment: number;
  final: boolean;
  /** Finals: the decode's confidence when the model gives one (else 0), and the segment's audio seconds. */
  conf?: number;
  sec?: number;
}

/** Greedy CTC text of pieces: '▁' -> ' ', whitespace runs collapsed. */
export const pieceText = (t: string): string => t.replaceAll('▁', ' ').replace(/\s+/g, ' ');

export class SegmentText {
  /** The open segment's tokens and id, the last partial reported. */
  private syms: string[] = [];
  private open = -1;
  private lastPartial = '';

  reset(): void {
    this.syms = [];
    this.open = -1;
    this.lastPartial = '';
  }

  /** One decode / finish call's batches: the finals of the segments it closed, then the open segment's partial if its text changed. */
  take(batches: readonly TokenBatch[]): SegmentTranscript[] {
    const out: SegmentTranscript[] = [];
    for (const b of batches) {
      if (!b.seg) continue;
      // a new segment (after the old one's close; a replayed tape may skip a close that reported nothing)
      if (b.seg.id !== this.open) { this.syms = []; this.lastPartial = ''; }
      if (b.seg.replace) this.syms = [...b.syms];
      else for (const s of b.syms) this.syms.push(s);
      this.open = b.seg.id;
      if (!b.seg.final) continue;
      const text = pieceText(this.syms.join('')).trim();
      if (text && text !== this.lastPartial) out.push({ text, segment: b.seg.id, final: true, conf: b.seg.conf ?? 0, sec: b.seg.sec });
      this.syms = [];
      this.open = -1;
      this.lastPartial = '';
    }
    const text = pieceText(this.syms.join('')).trim();
    if (text && text !== this.lastPartial) {
      this.lastPartial = text;
      out.push({ text, segment: this.open, final: false });
    }
    return out;
  }
}
