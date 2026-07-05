package io.github.vishnuch99.profanitydetector

import org.json.JSONArray
import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.File

/**
 * Cross-checks the from-scratch Kotlin port against
 * `training/generate_golden_tests.py`'s Python-computed scores for the same
 * inputs (including the curated-wordlist hard override). This is the safety
 * net against the two independent implementations of the
 * normalize/hash/score/override pipeline silently drifting apart.
 */
class GoldenFileTest {

    private val scorer: HashedNGramScorer by lazy {
        val model = File("src/main/res/raw/profanity_weights.bin").inputStream().use { input ->
            ModelAsset.parse(input)
        }
        HashedNGramScorer(model.weights, model.intercept)
    }

    private val curatedWordlist: CuratedWordlist by lazy {
        val words = File("src/main/res/raw/always_flag_words.txt").bufferedReader().use { reader ->
            CuratedWordlist.parse(reader)
        }
        CuratedWordlist(words)
    }

    @Test
    fun `kotlin scores match python reference scores`() {
        val json = JSONArray(
            javaClass.classLoader!!.getResourceAsStream("golden_tests.json")!!
                .bufferedReader()
                .readText()
        )

        for (i in 0 until json.length()) {
            val case = json.getJSONObject(i)
            val text = case.getString("text")
            val contextArray = case.getJSONArray("context")
            val context = (0 until contextArray.length()).map { contextArray.getString(it) }
            val expectedConfidence = case.getDouble("expectedConfidence").toFloat()
            val expectedFlagged = case.getBoolean("expectedFlagged")

            val modelConfidence = scorer.score(text, context)
            val overridden = curatedWordlist.matches(text) || context.any { curatedWordlist.matches(it) }
            val confidence = if (overridden) maxOf(modelConfidence, 0.99f) else modelConfidence
            val flagged = if (overridden) true else confidence >= 0.5f

            assertEquals("confidence mismatch for '$text' ctx=$context", expectedConfidence, confidence, 0.01f)
            assertEquals("flagged mismatch for '$text' ctx=$context", expectedFlagged, flagged)
        }
    }
}
