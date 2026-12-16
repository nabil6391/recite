#ifndef RECITE_CORE_H
#define RECITE_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Errors and panics.
 * - Native builds (iOS / Android / desktop, panic = unwind): every function catches Rust panics; a panic never unwinds into the
 *   caller. A panic inside a call on a stateful handle (ReciteHost, ReciteTracker, ReciteFollower) POISONS the handle: its state
 *   may be half-updated, so every later call on it returns the error value below (only *_free still works; free it and create a
 *   new one).
 * - wasm32 builds: panics cannot unwind (the target aborts); a panic traps the module, and no error value is returned.
 * Error values: NULL for constructors; RECITE_ERR (-1) for int32_t status results (RECITE_OK = 0); RECITE_STATE_ERROR for uint8_t
 * state results; ReciteTrackerUpdate.error = 1; 0 / -1 / empty structs for getters.
 */
#define RECITE_OK 0
#define RECITE_ERR (-1)
#define RECITE_STATE_ERROR 255

/* Tracker states (uint8_t): 0 = tracking, 1 = searching. */

typedef struct ReciteCorpus ReciteCorpus;
typedef struct ReciteLexicon ReciteLexicon;
typedef struct ReciteFollower ReciteFollower;
typedef struct ReciteTracker ReciteTracker;
typedef struct ReciteHost ReciteHost;

typedef struct {
  int32_t surah;
  int32_t ayah;
  int32_t word;
  int32_t count;
  double frac;
} RecitePortableWord;

/*
 * Host configuration (space / follower + tracker tuning). Start from recite_host_config_default(), which
 * fills the defaults (CHARDP_CONFIG, VITERBI_DEFAULTS, DEFAULT_WINDOW); every field is used as given (0
 * included). recite_host_new_with_config returns NULL for an invalid value (space not 0/1, a negative count,
 * a non-UTF-8 viterbi_sep), for viterbi without units, and for letters + viterbi when the units have
 * no word marker.
 */
typedef struct {
  uint8_t space;               /* 0 = phonemes, 1 = letters */
  uint8_t viterbi;             /* 1 = the Viterbi follower on top of charDp (needs units) */
  uint8_t search_enabled;      /* 1 = true, 0 = false */
  int32_t chardp_window;       /* TS chardpWindow (60) */
  int32_t misses_to_widen;     /* CHARDP_CONFIG.missesToWiden (3) */
  int32_t misses_to_search;    /* CHARDP_CONFIG.missesToSearch (6) */
  int32_t viterbi_back_hold;   /* VITERBI_DEFAULTS.backHold (20) */
  int32_t viterbi_window;      /* VITERBI_DEFAULTS.window (40) */
  /* CHARDP_CONFIG (the rest) */
  int32_t ahead_words;
  int32_t back_words;
  int32_t spill_words;
  double accept_score;
  double search_score;
  double clear_margin;
  double strong_score;
  double entry_page_score;
  double min_words;
  double short_words;
  double search_words;
  int32_t large_jump_words;
  int32_t confirmations;
  int32_t back_penalty;
  double forward_slack_words;
  int32_t forward_penalty;
  double ayah_start_words;
  double ayah_start_score;
  double recheck_words;
  int32_t recheck_misses;
  uint8_t ayah_start_eager;
  uint8_t ayah_start_tentative;
  int32_t common_openings;
  int32_t common_words;
  double eager_words;
  double eager_min_words;
  double eager_score;
  double eager_margin;
  /* VITERBI_DEFAULTS (the rest) */
  int32_t viterbi_back_words;
  double viterbi_skip;
  double viterbi_jump;
  double viterbi_garb;
  double viterbi_garb_enter;
  /* Letters + Viterbi: the word marker unit (TS ViterbiOpts.sep); NULL = "\xE2\x96\x81" (U+2581). */
  const char* viterbi_sep;
} ReciteHostConfig;

typedef struct {
  RecitePortableWord cursor;
  RecitePortableWord candidate;      /* TS candidate.at: the word the eager ayah-start match reached */
  RecitePortableWord candidate_from; /* TS candidate.from: that ayah's first word */
  int32_t cursor_word;
  uint8_t has_cursor;
  uint8_t has_candidate;
  uint8_t state;      /* 0 = tracking, 1 = searching, RECITE_STATE_ERROR on error */
  uint8_t located;
  uint8_t pending;    /* letters: more tracker inputs of this feed are waiting: call recite_host_resume */
  uint8_t has_needle; /* letters: the needle the cursor came from is available (recite_host_last_text, which = 1) */
  uint8_t error;      /* 1 = rejected or failed (null / poisoned handle, wrong profile, panic) */
  int32_t found;      /* while finding the place: how many places in the Quran fit what was heard ("N found"); 0 = locked */
} ReciteTrackerUpdate;

typedef struct {
  int32_t word;
  int32_t frame;
  double margin;
  uint8_t has_word;
} ReciteViterbiStep;

/* Memory (primarily for WASM / FFI callers) */
uint8_t* recite_alloc(size_t bytes);
void recite_dealloc(uint8_t* ptr, size_t bytes);

/* Corpus */
ReciteCorpus* recite_corpus_from_json(const uint8_t* json_utf8, size_t len);
void recite_corpus_free(ReciteCorpus* corpus);
int32_t recite_corpus_word_count(const ReciteCorpus* corpus);
uint8_t recite_corpus_has_ayah(const ReciteCorpus* corpus, int32_t surah, int32_t ayah);
int32_t recite_corpus_word_index(const ReciteCorpus* corpus, int32_t surah, int32_t ayah, int32_t word);
int32_t recite_corpus_ayah_first_word(const ReciteCorpus* corpus, int32_t surah, int32_t ayah);
int32_t recite_corpus_ayah_word_count(const ReciteCorpus* corpus, int32_t surah, int32_t ayah);
int32_t recite_corpus_word_at(const ReciteCorpus* corpus, int32_t char_offset);
RecitePortableWord recite_corpus_portable_word(const ReciteCorpus* corpus, int32_t word_index);
int32_t recite_corpus_word_of(const ReciteCorpus* corpus, RecitePortableWord at);

/* Lexicon */
ReciteLexicon* recite_lexicon_new(const ReciteCorpus* corpus, const char* const* units, size_t unit_count);
void recite_lexicon_free(ReciteLexicon* lexicon);

/* Numeric / CTC */
int32_t recite_row_argmax(const float* row, size_t len);
float recite_row_max(const float* row, size_t len);
size_t recite_greedy_ids(
    const float* rows,
    size_t n_rows,
    size_t n_cols,
    int32_t blank,
    int32_t* prev_io,
    int32_t* out_ids,
    size_t out_cap);

/* Viterbi follower */
ReciteFollower* recite_follower_new(
    const ReciteCorpus* corpus,
    const ReciteLexicon* lexicon,
    int32_t blank);
void recite_follower_free(ReciteFollower* follower);
int32_t recite_follower_reset(ReciteFollower* follower);
uint8_t recite_follower_active(const ReciteFollower* follower);
int32_t recite_follower_word(const ReciteFollower* follower);
uint8_t recite_follower_build(
    ReciteFollower* follower,
    int32_t anchor,
    int32_t page_first,
    int32_t page_end);
ReciteViterbiStep recite_follower_step(
    ReciteFollower* follower,
    const float* row,
    size_t v_vocab,
    int32_t page_first,
    int32_t page_end);

/* Streaming Tracker (phoneme profile: CharDp + optional Viterbi) */
ReciteTracker* recite_tracker_new(
    const ReciteCorpus* corpus,
    const char* const* viterbi_units,
    size_t unit_count,
    int32_t blank);
void recite_tracker_free(ReciteTracker* tracker);
/* TS setHint(surah, ayah, last, around, anchor): last / around ayahs <= 0 = none; anchor NULL = none (letters only). */
uint8_t recite_tracker_set_hint(
    ReciteTracker* tracker,
    int32_t surah,
    int32_t ayah,
    int32_t last_surah,
    int32_t last_ayah,
    int32_t around0_surah,
    int32_t around0_ayah,
    int32_t around1_surah,
    int32_t around1_ayah,
    const RecitePortableWord* anchor);
int32_t recite_tracker_reset(ReciteTracker* tracker, uint8_t global);
ReciteTrackerUpdate recite_tracker_track(ReciteTracker* tracker, RecitePortableWord at);
ReciteTrackerUpdate recite_tracker_consume_batch(
    ReciteTracker* tracker,
    const char* const* syms,
    const double* at,
    size_t n_syms,
    const float* lp,
    size_t t_frames,
    size_t k_vocab);

/*
 * Unified ReciteHost (Streaming Tracker).
 * Thread safety: ReciteCorpus is immutable and thread-safe; ReciteHost, ReciteTracker, and
 * ReciteFollower are single-threaded stateful handles requiring external synchronization.
 */
ReciteHost* recite_host_new(
    const ReciteCorpus* corpus,
    const char* const* units,
    size_t unit_count,
    int32_t blank,
    uint8_t viterbi);
ReciteHostConfig recite_host_config_default(void);
ReciteHost* recite_host_new_with_config(
    const ReciteCorpus* corpus,
    const char* const* units,
    size_t unit_count,
    int32_t blank,
    ReciteHostConfig cfg);
void recite_host_free(ReciteHost* host);
/*
 * TS setPage(first, last, around, anchor): the page on screen. last / around ayahs <= 0 = none (without last nothing changes).
 * Phonemes: the anchor moves to the page top only when it is off the page. Letters: the anchor goes to *anchor (the cursor carried
 * onto the page), else (NULL) the page's top, every time. Returns the tracker's state.
 */
uint8_t recite_host_set_page(
    ReciteHost* host,
    int32_t surah,
    int32_t ayah,
    int32_t last_surah,
    int32_t last_ayah,
    int32_t around0_surah,
    int32_t around0_ayah,
    int32_t around1_surah,
    int32_t around1_ayah,
    const RecitePortableWord* anchor);
uint8_t recite_host_reset(ReciteHost* host, uint8_t global);
int32_t recite_host_search(ReciteHost* host, uint8_t global);
ReciteTrackerUpdate recite_host_track(ReciteHost* host, RecitePortableWord at);
/* Following an imam in prayer (the Prayer view: Al-Fatiha every rak'ah, the surah resumed after it): on != 0 / off. */
int32_t recite_host_set_prayer(ReciteHost* host, uint8_t on);
/* Phonemes: one decoder batch. A letter host: rejected (error = 1). */
ReciteTrackerUpdate recite_host_feed(
    ReciteHost* host,
    const char* const* syms,
    const double* at,
    size_t n_syms,
    const float* lp,
    size_t t_frames,
    size_t k_vocab,
    uint8_t is_finish);
/* Letters: a VAD boundary (call before the feed whose batch it belongs to). A phoneme host ignores it. */
int32_t recite_host_vad_event(ReciteHost* host, uint8_t is_on, double at_sec);
/*
 * Letters: one feed, the open segment's transcript (text NULL = no new transcript) and the batch's frames (lp NULL = none; the
 * Viterbi follower reads them). When the update says pending, call recite_host_resume (after any setPage) until
 * it does not. A phoneme host: rejected (error = 1).
 */
ReciteTrackerUpdate recite_host_feed_letter_segment(
    ReciteHost* host,
    const char* text,
    size_t segment,
    const float* lp,
    size_t t_frames,
    size_t k_vocab,
    uint8_t is_finish);
/* TS resume: letters, the rest of the last feed's tracker inputs. */
ReciteTrackerUpdate recite_host_resume(ReciteHost* host);
/* The last call's texts: which 0 = transcript, 1 = needle. Copies up to cap - 1 bytes and a NUL; returns the full length. */
size_t recite_host_last_text(const ReciteHost* host, int32_t which, char* buf, size_t cap);

/* Tilawa listener (native only): our ternary Tilawa v2 Lite / Tiny + its front end on the device's SIMD (NEON on aarch64), the same rows
 * as the web app's wasm module. One listener at a time per process. mode: -1 = fastest for this CPU, else 0 r8, 6 r8mm, 4 r16, 1 i16, 2 f32. */
typedef struct ReciteZipformer ReciteZipformer;
ReciteZipformer* recite_zipformer_create(const uint8_t* weights, size_t weights_len, const uint8_t* head, size_t head_len, int32_t mode, float pad_value);
/* Builds with cargo feature `gpu` only (wgpu: Vulkan / Metal): the encoder on the GPU, the front end (front_mode as mode) and a head on the
 * CPU; same files. recite_zipformer_mode = 10; rows within ~1e-4 of the CPU fp32 kernel. Null on error (recite_zipformer_last_error). */
ReciteZipformer* recite_zipformer_create_gpu(const uint8_t* weights, size_t weights_len, const uint8_t* head, size_t head_len, int32_t front_mode, float pad_value);
size_t recite_zipformer_last_error(char* buf, size_t cap);
void recite_zipformer_free(ReciteZipformer* tz);
void recite_zipformer_reset(ReciteZipformer* tz);
size_t recite_zipformer_k(const ReciteZipformer* tz);
int32_t recite_zipformer_mode(const ReciteZipformer* tz);
int64_t recite_zipformer_frames(const ReciteZipformer* tz);
int64_t recite_zipformer_push(ReciteZipformer* tz, const float* samples, size_t n);
int64_t recite_zipformer_flush(ReciteZipformer* tz);
const float* recite_zipformer_rows(const ReciteZipformer* tz);
/* The listener's whole step (native only). recite_zipformer_set_decoder: what each row class decodes to (syms[i] for class i, "" for the blank),
 * the blank class and the seconds per row (0.04 for v2); once after create, 1 when set. recite_zipformer_feed: recite_zipformer_push, greedy-decode the
 * rows and feed the phoneme host in one call; returns what recite_host_feed returns (read findings / marks from the host as after that).
 * with_lp != 0 also hands the rows to the host (the P8x2 heads' frames; 0 for Tilawa v2's char frames). finish != 0: after the samples,
 * flush the listener and finish the recitation. The mic level (0..1, smoothed) and "can't hear you" (near zero for 3 s of audio) are
 * measured on the samples fed. */
int32_t recite_zipformer_set_decoder(ReciteZipformer* tz, const char* const* syms, size_t n, int32_t blank, double frame_sec);
ReciteTrackerUpdate recite_zipformer_feed(ReciteZipformer* tz, ReciteHost* host, const float* samples, size_t n, uint8_t with_lp, uint8_t finish);
float recite_zipformer_input_level(const ReciteZipformer* tz);
int32_t recite_zipformer_input_silent(const ReciteZipformer* tz);

/* Naml (native only; the web's default engine): our ternary S8-L10 cores (P8 phonemes: layers 8, head_out 180, 90 classes per row; L8 / L10
 * letters: layers 8 / 10, head_out 76, 38 classes) + the front end on the device's SIMD (NEON on aarch64: i8mm smmla or dotprod sdot where
 * the CPU has it), the same rows as the web app's wasm module (bit for bit with recite_fastconformer_set_front_int8(0); 8 rows of 40 ms per 320 ms step). Same handle type and calls
 * as the Tilawa listener's (recite_zipformer_*; recite_fastconformer_last_error is recite_zipformer_last_error). One Naml at a time per process.
 * recite_fastconformer_create: core = s8l10_{P8,L8,L10}_core_tern.bin, front = s8l10_fe_C4R2_cpu.bin (compact or not; copied); mode: -1 = the
 * fastest kernel for this CPU (checked against i16 once), else 0 r8, 6 r8mm (aarch64 i8mm), 4 r16, 1 i16, 2 f32 (all the same rows).
 * recite_fastconformer_set_front_int8: for listeners created afterwards, 1 (default) = the front end's three GEMMs in int8 (faster; the rows are
 * then no longer the web app's bit for bit, frames ~5e-2 apart), 0 = fp32 as the web app. Process-wide; mode 2 keeps fp32.
 * recite_fastconformer_set_decoder: syms[i] = the units file's unit i expanded, blank 88, frame_sec 0.04; class 89 (P8's pad class) is skipped.
 * recite_fastconformer_feed: push + greedy CTC + phoneme host feed in one call (a P8 core with a phoneme host; a letter host is rejected); with_lp = 1
 * passes the log-probs to the Viterbi follower; finish = 1 flushes and finishes the recitation. */
typedef struct ReciteZipformer ReciteFastConformer;
ReciteFastConformer* recite_fastconformer_create(const uint8_t* core, size_t core_len, const uint8_t* front, size_t front_len, size_t layers, size_t head_out, int32_t mode);
void recite_fastconformer_set_front_int8(int32_t on);
/* Builds with cargo feature `gpu` only (wgpu: Vulkan / Metal): Naml's core on the GPU, front end on the CPU; gpu_core =
 * s8l10_{P8,L8,L10}_core_gpu.bin; f16 = 1 caches activations in f16 where supported. recite_fastconformer_mode = 10; rows within ~1e-3 of the
 * CPU fp32 kernel. Null on error (recite_fastconformer_last_error). */
ReciteFastConformer* recite_fastconformer_create_gpu(const uint8_t* gpu_core, size_t gpu_core_len, const uint8_t* front, size_t front_len, int32_t f16);
size_t recite_fastconformer_last_error(char* buf, size_t cap);
void recite_fastconformer_free(ReciteFastConformer* naml);
void recite_fastconformer_reset(ReciteFastConformer* naml);
size_t recite_fastconformer_k(const ReciteFastConformer* naml);
int32_t recite_fastconformer_mode(const ReciteFastConformer* naml);
int64_t recite_fastconformer_frames(const ReciteFastConformer* naml);
int64_t recite_fastconformer_push(ReciteFastConformer* naml, const float* samples, size_t n);
int64_t recite_fastconformer_flush(ReciteFastConformer* naml);
const float* recite_fastconformer_rows(const ReciteFastConformer* naml);
int32_t recite_fastconformer_set_decoder(ReciteFastConformer* naml, const char* const* syms, size_t n, int32_t blank, double frame_sec);
ReciteTrackerUpdate recite_fastconformer_feed(ReciteFastConformer* naml, ReciteHost* host, const float* samples, size_t n, uint8_t with_lp, uint8_t finish);
float recite_fastconformer_input_level(const ReciteFastConformer* naml);
int32_t recite_fastconformer_input_silent(const ReciteFastConformer* naml);

/* wav2vec2 (native only; cargo feature `wav2vec2`, on by default; the Flutter plugin's build leaves it out, so these symbols are then
 * absent from the library): the Quranalign service's letters model (scripts/export-wav2vec2.py: wav2vec2_q8.bin, ~320 MB int8) on our int8
 * kernels with worker threads; production's blocking: 20 s blocks (push returns rows only when a block completes), the tail at flush
 * (zero-padded to 1 s). Rows: log-probs [n][39] (letters; '|' = 0, blank 38), 20 ms each. Same handle type and calls as recite_zipformer_*
 * (recite_wav2vec2_last_error is recite_zipformer_last_error); no host feed (letters). Any number of listeners per process.
 * recite_wav2vec2_create: mode -1 = the fastest int8 kernel (checked against i16), else 0 r8, 6 r8mm, 4 r16, 1 i16, 2 f32 (an f32 file);
 * threads 0 = min(cores, 4). Null on error. */
typedef struct ReciteZipformer ReciteWav2vec2;
ReciteWav2vec2* recite_wav2vec2_create(const uint8_t* weights, size_t weights_len, int32_t mode, size_t threads);
/* As create, with the output head by name: "letters" (null), or "bpe" / "fplus" / "qps" when the file carries them; k = that head's classes. */
ReciteWav2vec2* recite_wav2vec2_create_head(const uint8_t* weights, size_t weights_len, int32_t mode, size_t threads, const char* head);
size_t recite_wav2vec2_last_error(char* buf, size_t cap);
void recite_wav2vec2_free(ReciteWav2vec2* w);
void recite_wav2vec2_reset(ReciteWav2vec2* w);
size_t recite_wav2vec2_k(const ReciteWav2vec2* w);
int32_t recite_wav2vec2_mode(const ReciteWav2vec2* w);
int64_t recite_wav2vec2_frames(const ReciteWav2vec2* w);
int64_t recite_wav2vec2_push(ReciteWav2vec2* w, const float* samples, size_t n);
int64_t recite_wav2vec2_flush(ReciteWav2vec2* w);
const float* recite_wav2vec2_rows(const ReciteWav2vec2* w);

#ifdef __cplusplus
}
#endif

#endif /* RECITE_CORE_H */
