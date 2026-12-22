#import "ReciteFlutterPlugin.h"
#include "recite_core.h"

__attribute__((visibility("default"))) __attribute__((used))
const void* const kReciteCoreKeep[] = {
  (const void*)recite_alloc,
  (const void*)recite_dealloc,
  (const void*)recite_corpus_from_json,
  (const void*)recite_corpus_free,
  (const void*)recite_corpus_word_count,
  (const void*)recite_corpus_has_ayah,
  (const void*)recite_corpus_word_index,
  (const void*)recite_corpus_ayah_first_word,
  (const void*)recite_corpus_ayah_word_count,
  (const void*)recite_corpus_portable_word,
  (const void*)recite_corpus_word_of,
  (const void*)recite_lexicon_new,
  (const void*)recite_lexicon_free,
  (const void*)recite_row_argmax,
  (const void*)recite_row_max,
  (const void*)recite_greedy_ids,
  (const void*)recite_follower_new,
  (const void*)recite_follower_free,
  (const void*)recite_follower_reset,
  (const void*)recite_follower_active,
  (const void*)recite_follower_word,
  (const void*)recite_follower_build,
  (const void*)recite_follower_step,
  (const void*)recite_tracker_new,
  (const void*)recite_tracker_free,
  (const void*)recite_tracker_set_hint,
  (const void*)recite_tracker_reset,
  (const void*)recite_tracker_track,
  (const void*)recite_tracker_consume_batch,
  (const void*)recite_host_new,
  (const void*)recite_host_config_default,
  (const void*)recite_host_new_with_config,
  (const void*)recite_host_free,
  (const void*)recite_host_set_page,
  (const void*)recite_host_reset,
  (const void*)recite_host_search,
  (const void*)recite_host_track,
  (const void*)recite_host_set_prayer,
  (const void*)recite_host_feed,
  (const void*)recite_host_vad_event,
  (const void*)recite_host_feed_letter_segment,
  (const void*)recite_host_resume,
  (const void*)recite_host_last_text,
  (const void*)recite_zipformer_create,
  (const void*)recite_zipformer_free,
  (const void*)recite_zipformer_mode,
  (const void*)recite_zipformer_k,
  (const void*)recite_zipformer_frames,
  (const void*)recite_zipformer_reset,
  (const void*)recite_zipformer_push,
  (const void*)recite_zipformer_flush,
  (const void*)recite_zipformer_rows,
  (const void*)recite_zipformer_set_decoder,
  (const void*)recite_zipformer_feed,
  (const void*)recite_zipformer_input_level,
  (const void*)recite_zipformer_input_silent,
  (const void*)recite_zipformer_last_error,
  (const void*)recite_fastconformer_create,
  (const void*)recite_fastconformer_free,
  (const void*)recite_fastconformer_mode,
  (const void*)recite_fastconformer_k,
  (const void*)recite_fastconformer_frames,
  (const void*)recite_fastconformer_reset,
  (const void*)recite_fastconformer_push,
  (const void*)recite_fastconformer_flush,
  (const void*)recite_fastconformer_rows,
  (const void*)recite_fastconformer_set_decoder,
  (const void*)recite_fastconformer_feed,
  (const void*)recite_fastconformer_input_level,
  (const void*)recite_fastconformer_input_silent,
  (const void*)recite_fastconformer_set_front_int8,
  (const void*)recite_fastconformer_last_error,
};

__attribute__((visibility("default"))) __attribute__((used))
const void* recite_flutter_symbols(void) {
  return (const void*)kReciteCoreKeep;
}

static volatile const void* gReciteCoreKeepSink = NULL;

@implementation ReciteFlutterPlugin
+ (void)registerWithRegistrar:(NSObject<FlutterPluginRegistrar>*)registrar {
  gReciteCoreKeepSink = recite_flutter_symbols();
}
@end
