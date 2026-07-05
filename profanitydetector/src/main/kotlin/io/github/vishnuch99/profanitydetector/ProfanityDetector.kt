package io.github.vishnuch99.profanitydetector

import android.content.Context

/**
 * On-device profanity/toxicity detection for Android — no TensorFlow Lite,
 * no ONNX, no native runtime. A small hashed char-n-gram linear model is
 * bundled as a resource and scored with plain Kotlin arithmetic.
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
) {
    /**
     * @param text the string to check.
     * @param context optional earlier messages providing conversational
     *   context; each contributes to the score at reduced weight relative
     *   to [text].
     */
    fun isProfane(text: String, context: List<String> = emptyList()): ModerationResult {
        val confidence = scorer.score(text, context)
        return ModerationResult(isFlagged = confidence >= FLAG_THRESHOLD, confidence = confidence)
    }

    companion object {
        private const val FLAG_THRESHOLD = 0.5f

        fun create(context: Context): ProfanityDetector {
            val model = ModelAsset.loadFromRawResource(context)
            return ProfanityDetector(HashedNGramScorer(model.weights, model.intercept))
        }
    }
}
