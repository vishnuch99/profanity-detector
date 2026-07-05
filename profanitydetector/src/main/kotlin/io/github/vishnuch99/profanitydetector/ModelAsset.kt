package io.github.vishnuch99.profanitydetector

import android.content.Context
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Parses `res/raw/profanity_weights.bin`. See `training/MODEL_FORMAT.md` for
 * the exact byte layout this must stay in sync with.
 */
internal class ModelAsset private constructor(
    val weights: FloatArray,
    val intercept: Float,
) {
    companion object {
        private val MAGIC = byteArrayOf('P'.code.toByte(), 'D'.code.toByte(), 'W'.code.toByte(), '1'.code.toByte())
        private const val SUPPORTED_VERSION = 1
        private const val QUANTIZATION_FLOAT32 = 0

        fun loadFromRawResource(context: Context): ModelAsset {
            context.resources.openRawResource(R.raw.profanity_weights).use { input ->
                return parse(input)
            }
        }

        internal fun parse(input: InputStream): ModelAsset {
            val buffer = ByteBuffer.wrap(input.readBytes()).order(ByteOrder.LITTLE_ENDIAN)

            val magic = ByteArray(4)
            buffer.get(magic)
            require(magic.contentEquals(MAGIC)) { "Not a ProfanityDetector model file (bad magic bytes)" }

            val version = buffer.int
            require(version == SUPPORTED_VERSION) { "Unsupported model file version $version" }

            val nFeatures = buffer.int
            val quantization = buffer.int
            require(quantization == QUANTIZATION_FLOAT32) { "Unsupported quantization mode $quantization" }

            val weights = FloatArray(nFeatures)
            buffer.asFloatBuffer().get(weights, 0, nFeatures)
            buffer.position(buffer.position() + nFeatures * Float.SIZE_BYTES)

            val intercept = buffer.float
            return ModelAsset(weights, intercept)
        }
    }
}
