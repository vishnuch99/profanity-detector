package io.github.vishnuch99.nsfwdetector

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Handler
import android.os.Looper
import android.util.Log
import com.google.android.gms.tflite.java.TfLite
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import org.tensorflow.lite.InterpreterApi

/**
 * Headless on-device NSFW image classification for Android.
 *
 * Model: [GantMan/nsfw_model](https://github.com/GantMan/nsfw_model) MobileNetV2 1.4 @ 224 px
 * (MIT licensed) — the model behind NSFWJS — with dynamic-range int8 weight quantization
 * (4.7 MB bundled asset). Inference runs on the TensorFlow Lite runtime delivered by Google
 * Play services, so this library ships no ML native code and stays 16 KB page-size compliant.
 *
 * Create once and reuse the instance (the interpreter is cached after the first call):
 * ```
 * val detector = NsfwDetector.create(context)
 * detector.classify(imageUri) { result ->
 *     when {
 *         result == null -> { /* classifier unavailable — decide fail-open vs fail-closed */ }
 *         result.isFlagged -> { /* block the image */ }
 *         else -> { /* proceed */ }
 *     }
 * }
 * ```
 *
 * Classification is asynchronous (Play services initialisation plus ~100 ms of inference on a
 * background thread); the callback is always invoked on the main thread. A null result means
 * classification was not possible (no Play services, undecodable image, inference error) — the
 * error is logged, and whether to allow or reject the image is deliberately left to the caller.
 * Requires Google Play services on the device.
 */
class NsfwDetector private constructor(
    private val appContext: Context,
    private val thresholds: NsfwThresholds,
) {

    /** Classifies the image behind [uri] (anything the ContentResolver can open). */
    fun classify(uri: Uri, callback: (NsfwResult?) -> Unit) {
        classifyInternal(callback) {
            decodeBitmap(uri)?.let { runInference(it) }
        }
    }

    /** Classifies an already-decoded [bitmap]. */
    fun classify(bitmap: Bitmap, callback: (NsfwResult?) -> Unit) {
        classifyInternal(callback) {
            runInference(bitmap)
        }
    }

    private fun classifyInternal(callback: (NsfwResult?) -> Unit, work: () -> NsfwResult?) {
        TfLite.initialize(appContext)
            .addOnSuccessListener {
                executor.execute {
                    val result = try {
                        work()
                    } catch (e: Exception) {
                        Log.e(TAG, "NSFW classification failed", e)
                        null
                    }
                    mainHandler.post { callback(result) }
                }
            }
            .addOnFailureListener { e ->
                Log.e(TAG, "TFLite-in-Play-services initialization failed", e)
                mainHandler.post { callback(null) }
            }
    }

    private fun runInference(bitmap: Bitmap): NsfwResult {
        val instance = interpreter ?: InterpreterApi.create(
            loadModel(),
            InterpreterApi.Options()
                .setRuntime(InterpreterApi.Options.TfLiteRuntime.FROM_SYSTEM_ONLY),
        ).also { interpreter = it }

        val output = Array(1) { FloatArray(5) }
        instance.run(toInputBuffer(bitmap), output)

        // Class order matches the model's class_labels.txt (alphabetical).
        val scores = output[0]
        return NsfwResult(
            drawings = scores[0],
            hentai = scores[1],
            neutral = scores[2],
            porn = scores[3],
            sexy = scores[4],
            isFlagged = scores[3] >= thresholds.explicit ||
                scores[1] >= thresholds.explicit ||
                scores[3] + scores[1] >= thresholds.combinedExplicit ||
                scores[4] >= thresholds.sexy,
        )
    }

    private fun loadModel(): ByteBuffer {
        val bytes = appContext.assets.open(MODEL_ASSET).use { it.readBytes() }
        return ByteBuffer.allocateDirect(bytes.size)
            .order(ByteOrder.nativeOrder())
            .apply {
                put(bytes)
                rewind()
            }
    }

    private fun decodeBitmap(uri: Uri): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        val boundsStream = appContext.contentResolver.openInputStream(uri) ?: return null
        boundsStream.use { BitmapFactory.decodeStream(it, null, bounds) }
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) return null

        var sampleSize = 1
        while (bounds.outWidth / (sampleSize * 2) >= INPUT_SIZE &&
            bounds.outHeight / (sampleSize * 2) >= INPUT_SIZE
        ) {
            sampleSize *= 2
        }

        val options = BitmapFactory.Options().apply { inSampleSize = sampleSize }
        return appContext.contentResolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, options)
        }
    }

    private fun toInputBuffer(bitmap: Bitmap): ByteBuffer {
        val scaled = Bitmap.createScaledBitmap(bitmap, INPUT_SIZE, INPUT_SIZE, true)
        val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
        scaled.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)

        val buffer = ByteBuffer.allocateDirect(INPUT_SIZE * INPUT_SIZE * 3 * 4)
            .order(ByteOrder.nativeOrder())
        for (pixel in pixels) {
            buffer.putFloat(((pixel shr 16) and 0xFF) / 255f)
            buffer.putFloat(((pixel shr 8) and 0xFF) / 255f)
            buffer.putFloat((pixel and 0xFF) / 255f)
        }
        buffer.rewind()
        return buffer
    }

    private val executor = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())

    @Volatile
    private var interpreter: InterpreterApi? = null

    companion object {
        private const val TAG = "NsfwDetector"
        private const val MODEL_ASSET = "nsfw_mobilenet_v2_140_224_quant.tflite"
        private const val INPUT_SIZE = 224

        fun create(context: Context, thresholds: NsfwThresholds = NsfwThresholds()): NsfwDetector =
            NsfwDetector(context.applicationContext, thresholds)
    }
}
