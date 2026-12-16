/** What the tracker needs from a model (core/models): any greedy tokens (with the corpus they are spelled in); the Viterbi follower also needs phoneme frames. */
import type { Requirement } from '../core/models/types.ts';

export const TRACKER_NEEDS: Requirement = { anyOf: [{ tokens: {} }] };
/**
 * follower 'viterbi': the tokens and the frames in one script, the follower's lexicon: the S8 corpus's phoneme units (UnitLexicon), or the
 * letter head's letters (`space: 'letters'`, LetterLexicon). Not Tilawa (its frames are one character per unit, form 'chars', which the
 * unit lexicon does not spell), not Bayān (no frames).
 */
export const TRACKER_VITERBI_NEEDS: Requirement = { anyOf: [
  { tokens: { scripts: ['quran-phonetic'] }, frames: { scripts: ['quran-phonetic'] } },
  { tokens: { scripts: ['letters'] }, frames: { scripts: ['letters'] } },
] };
