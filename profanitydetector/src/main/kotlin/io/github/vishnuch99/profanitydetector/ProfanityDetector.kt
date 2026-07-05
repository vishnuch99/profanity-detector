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
     * The full set of always-flagged words currently in effect — the
     * bundled curated list plus whatever was passed as
     * [Companion.create]'s `additionalFlaggedWords`, after normalization.
     * Inspect this instead of hardcoding assumptions about what's already
     * covered before adding your own words.
     */
    val flaggedWords: Set<String> get() = curatedWordlist.words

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
         * @param additionalFlaggedWords extra words to always-flag alongside
         *   the bundled curated list (e.g. app-specific slurs or
         *   transliterations the bundled list doesn't cover) — merged in,
         *   not a replacement for it. Check [ProfanityDetector.flaggedWords]
         *   on the returned instance, or `always_flag_words.txt` in the
         *   repo, to see what's already bundled before adding your own —
         *   ordinary profanity ("fuck", "shit", "bitch", ...) is deliberately
         *   left to the trained model rather than hardcoded here.
         */
        fun create(context: Context, additionalFlaggedWords: Set<String> = emptySet()): ProfanityDetector {
            val model = ModelAsset.loadFromRawResource(context)
            val wordlist = CuratedWordlist.loadFromRawResource(context, additionalFlaggedWords)
            return ProfanityDetector(HashedNGramScorer(model.weights, model.intercept), wordlist)
        }
    }
}
