package io.github.vishnuch99.profanitydetector

import android.content.Context
import java.io.BufferedReader

/**
 * Hard-override safety net alongside the trained model: severe,
 * unambiguous slurs that must always be flagged regardless of what the
 * (retrainable, hash-collision-sensitive) linear model says. See
 * `training/always_flag_words.txt` for the full rationale — in short,
 * platforms already filter this category of term before their data is ever
 * scraped into public moderation datasets, so it is systematically
 * under-represented in training data and the model alone can't be trusted
 * to catch it reliably.
 *
 * Matching is whole-token only (after the same [TextNormalizer] pipeline
 * used everywhere else), never a raw substring search — that would flag
 * innocuous words that happen to contain a flagged word as a substring
 * (the "Scunthorpe problem").
 */
internal class CuratedWordlist(words: Set<String>) {

    /** Normalized, deduplicated view of the active list (bundled + any
     * app-supplied additions) — exposed so consumers can inspect exactly
     * what's being checked instead of relying on a comment that could drift
     * out of sync with `always_flag_words.txt`. */
    val words: Set<String> = words.mapTo(HashSet()) { TextNormalizer.normalize(it) }

    fun matches(text: String): Boolean =
        HashedNGramScorer.tokenize(TextNormalizer.normalize(text)).any { it in words }

    companion object {
        fun loadFromRawResource(context: Context, additionalWords: Set<String>): CuratedWordlist {
            val bundled = context.resources.openRawResource(R.raw.always_flag_words).bufferedReader().use { reader ->
                parse(reader)
            }
            return CuratedWordlist(bundled + additionalWords)
        }

        internal fun parse(reader: BufferedReader): Set<String> =
            reader.lineSequence()
                .map { it.substringBefore('#').trim() }
                .filter { it.isNotEmpty() }
                .toSet()
    }
}
