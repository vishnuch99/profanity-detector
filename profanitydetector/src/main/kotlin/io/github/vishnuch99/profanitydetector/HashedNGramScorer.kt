package io.github.vishnuch99.profanitydetector

import kotlin.math.exp

/**
 * Char 3-5-gram hashing + linear scoring. Mirrors `training/hashing.py`
 * (`char_ngrams`, `fnv1a_32`, `hash_bucket`, `score`) exactly, so that the
 * weights trained in Python produce the same confidence here. `GoldenFileTest`
 * checks this parity against `training/generate_golden_tests.py`'s output.
 *
 * @param weights one float weight per hash bucket, size == [ModelAsset.nFeatures].
 * @param intercept the model's bias term.
 * @param contextWeight how much each `context` string's logit counts relative
 *   to the target text's (combined additively in log-odds space, then a
 *   single sigmoid is applied at the end).
 */
internal class HashedNGramScorer(
    private val weights: FloatArray,
    private val intercept: Float,
    private val contextWeight: Float = 0.3f,
) {
    private val nFeatures = weights.size

    fun score(text: String, context: List<String>): Float {
        var z = logitForText(text)
        for (c in context) {
            z += contextWeight * logitForText(c)
        }
        return sigmoid(z)
    }

    private fun logitForText(text: String): Float {
        var z = intercept
        for ((bucket, count) in bucketCounts(text)) {
            z += weights[bucket] * count
        }
        return z
    }

    private fun bucketCounts(text: String): Map<Int, Int> {
        val counts = HashMap<Int, Int>()
        for (ngram in charNgrams(TextNormalizer.normalize(text))) {
            val bucket = hashBucket(ngram)
            counts[bucket] = (counts[bucket] ?: 0) + 1
        }
        return counts
    }

    private fun hashBucket(ngram: String): Int =
        (fnv1a32(ngram) % nFeatures.toUInt()).toInt()

    private fun sigmoid(z: Float): Float =
        (1.0 / (1.0 + exp(-z.toDouble()))).toFloat()

    companion object {
        private const val NGRAM_MIN = 3
        private const val NGRAM_MAX = 5
        private const val FNV_OFFSET_BASIS: UInt = 0x811C9DC5u
        private const val FNV_PRIME: UInt = 0x01000193u

        /** char_wb-style: each whitespace token padded with one boundary
         * space per side, then every substring of length 3..5 within it.
         *
         * Windows over Unicode code points (via `codePoints()`), not raw
         * `Char`s/UTF-16 units — see the class-level note on why that
         * matters for text containing emoji or other astral characters. */
        internal fun charNgrams(text: String): List<String> {
            val ngrams = mutableListOf<String>()
            for (token in tokenize(text)) {
                val codePoints = " $token ".codePoints().toArray()
                val length = codePoints.size
                for (n in NGRAM_MIN..NGRAM_MAX) {
                    if (length < n) continue
                    for (i in 0..(length - n)) {
                        ngrams.add(String(codePoints, i, n))
                    }
                }
            }
            return ngrams
        }

        // Plain \s (ASCII whitespace), not (?U)\s (Unicode-aware): Android's
        // ICU-backed java.util.regex rejects the (?U) inline flag at
        // runtime (it only works on desktop JVM), which is exactly why this
        // shipped past the JVM unit tests and only crashed on-device.
        internal fun tokenize(text: String): List<String> =
            text.trim().split(Regex("\\s+")).filter { it.isNotEmpty() }

        internal fun fnv1a32(s: String): UInt {
            var h = FNV_OFFSET_BASIS
            for (b in s.toByteArray(Charsets.UTF_8)) {
                h = h xor (b.toInt() and 0xFF).toUInt()
                h *= FNV_PRIME
            }
            return h
        }
    }
}
