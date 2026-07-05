package io.github.vishnuch99.nsfwdetector

/**
 * Softmax scores over the model's five classes (each in 0f..1f, summing to ~1) plus the blocking
 * decision computed against the [NsfwThresholds] the detector was created with.
 */
data class NsfwResult(
    val drawings: Float,
    val hentai: Float,
    val neutral: Float,
    val porn: Float,
    val sexy: Float,
    val isFlagged: Boolean,
)

/**
 * Blocking thresholds. Defaults follow community consensus for the GantMan/NSFWJS model
 * (explicit classes around 0.7). [sexy] (swimwear/lingerie) is only blocked when near-certain,
 * since ordinary photos routinely score moderately on it — lower it for stricter filtering.
 */
data class NsfwThresholds(
    val explicit: Float = 0.7f,
    val combinedExplicit: Float = 0.8f,
    val sexy: Float = 0.95f,
)
