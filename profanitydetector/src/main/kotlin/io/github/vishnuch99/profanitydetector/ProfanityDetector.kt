package io.github.vishnuch99.profanitydetector

import android.content.Context

/**
 * On-device profanity/toxicity detection for Android — no TensorFlow Lite,
 * no ONNX, no native runtime. A small hashed char-n-gram linear model is
 * bundled as a resource and scored with plain Kotlin arithmetic, backed by
 * a curated hard-override wordlist for severe slurs the model alone can't
 * be trusted to catch reliably (see [CuratedWordlist]).
 *
 * Create once (loading the bundled model is the only real cost) and reuse
 * the instance:
 * ```
 * val detector = ProfanityDetector.create(context)
 * val result = detector.isProfane("some text", context = listOf("earlier message"))
 * // result.isFlagged: Boolean, result.confidence: Float in 0f..1f
 * ```
 *
 * Scoring is sub-millisecond, so this is a plain synchronous call — wrap it
 * in `withContext(Dispatchers.Default)` yourself if you'd rather not run it
 * on the calling thread.
 */
class ProfanityDetector private constructor(
    private val scorer: HashedNGramScorer,
    private val curatedWordlist: CuratedWordlist,
) {
    /**
     * @param text the string to check.
     * @param context optional earlier messages providing conversational
     *   context; each contributes to the score at reduced weight relative
     *   to [text].
     */
    fun isProfane(text: String, context: List<String> = emptyList()): ModerationResult {
        val confidence = scorer.score(text, context)
        val overridden = curatedWordlist.matches(text) || context.any { curatedWordlist.matches(it) }
        return if (overridden) {
            ModerationResult(isFlagged = true, confidence = maxOf(confidence, ALWAYS_FLAG_CONFIDENCE))
        } else {
            ModerationResult(isFlagged = confidence >= FLAG_THRESHOLD, confidence = confidence)
        }
    }

    companion object {
        private const val FLAG_THRESHOLD = 0.5f
        private const val ALWAYS_FLAG_CONFIDENCE = 0.99f

        /**
         * @param additionalFlaggedWords extra words to treat the same as the
         *   bundled curated list (e.g. app-specific slurs/transliterations)
         *   — merged in, not a replacement for the bundled list.
         */
        fun create(context: Context, additionalFlaggedWords: Set<String> = emptySet()): ProfanityDetector {
            val model = ModelAsset.loadFromRawResource(context)
            val wordlist = CuratedWordlist.loadFromRawResource(context, additionalFlaggedWords)
            return ProfanityDetector(HashedNGramScorer(model.weights, model.intercept), wordlist)
        }
    }
}
