package io.github.vishnuch99.profanitydetector

/**
 * Result of a [ProfanityDetector.isProfane] check.
 *
 * @property isFlagged whether [confidence] crosses the flagging threshold (0.5).
 * @property confidence model confidence that the text is profane/toxic, in `0f..1f`.
 */
data class ModerationResult(
    val isFlagged: Boolean,
    val confidence: Float,
)
