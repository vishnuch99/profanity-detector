package io.github.vishnuch99.profanitydetector

import java.text.Normalizer

/**
 * Mirrors `training/hashing.py::normalize()` exactly — lowercase, fold
 * accents away, collapse elongated character runs, undo common leetspeak
 * substitutions. Any change here must be mirrored there; `GoldenFileTest`
 * exists specifically to catch drift between the two.
 *
 * Everything here operates on Unicode code points, not Kotlin/Java `Char`s.
 * Kotlin strings are UTF-16, so characters outside the Basic Multilingual
 * Plane (most emoji, some CJK) are surrogate *pairs* — two `Char`s for one
 * logical character. Python 3 strings iterate per code point. Iterating by
 * `Char` here would silently see two "characters" where Python sees one,
 * throwing off repeat-collapsing and n-gram boundaries for any text
 * containing emoji.
 */
internal object TextNormalizer {

    private val LEETSPEAK_MAP = mapOf(
        '0'.code to 'o'.code,
        '1'.code to 'i'.code,
        '3'.code to 'e'.code,
        '4'.code to 'a'.code,
        '5'.code to 's'.code,
        '7'.code to 't'.code,
        '@'.code to 'a'.code,
        '$'.code to 's'.code,
    )

    fun normalize(text: String): String {
        val lowered = text.lowercase()
        val accentsFolded = stripDiacritics(lowered)
        val deLeeted = accentsFolded.codePoints().map { cp -> LEETSPEAK_MAP[cp] ?: cp }.toArray()
        return collapseRepeats(deLeeted)
    }

    /** NFKD-decompose then drop combining marks: "café" -> "cafe". */
    private fun stripDiacritics(text: String): String {
        val decomposed = Normalizer.normalize(text, Normalizer.Form.NFKD)
        val out = StringBuilder(decomposed.length)
        var i = 0
        while (i < decomposed.length) {
            val cp = decomposed.codePointAt(i)
            if (Character.getType(cp) != Character.NON_SPACING_MARK.toInt()) {
                out.appendCodePoint(cp)
            }
            i += Character.charCount(cp)
        }
        return out.toString()
    }

    /**
     * "shiiiit"/"shiit" -> "shit", "soooo" -> "so": collapse any run of the
     * same code point down to 1. Deliberately aggressive (1, not e.g. 2) so
     * every elongated spelling of a word collapses to the same normalized
     * form as the base word — see `hashing.py::_collapse_repeats` for why
     * this costs nothing on legitimate double letters like "ass".
     */
    private fun collapseRepeats(codePoints: IntArray): String {
        val out = StringBuilder(codePoints.size)
        var prevCp = -1
        for (cp in codePoints) {
            if (cp != prevCp) {
                out.appendCodePoint(cp)
            }
            prevCp = cp
        }
        return out.toString()
    }
}
