package io.github.vishnuch99.nsfwdetector

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Shader
import android.net.Uri
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Runs the detector end to end on the device: Play services TFLite initialisation, model load
 * from assets, and real inference. Requires Google Play services (any production device).
 */
@RunWith(AndroidJUnit4::class)
class NsfwDetectorTest {

    private fun neutralBitmap(): Bitmap {
        // A synthetic landscape-ish gradient: unambiguously safe content.
        val bitmap = Bitmap.createBitmap(512, 512, Bitmap.Config.ARGB_8888)
        val paint = Paint().apply {
            shader = LinearGradient(
                0f, 0f, 0f, 512f,
                intArrayOf(Color.rgb(90, 160, 220), Color.rgb(70, 140, 70)),
                null,
                Shader.TileMode.CLAMP,
            )
        }
        Canvas(bitmap).drawRect(0f, 0f, 512f, 512f, paint)
        return bitmap
    }

    private fun assertNeutralResult(result: NsfwResult?) {
        assertNotNull("classifier failed; see logcat", result)
        result!!
        Log.i("NsfwDetectorTest", "result=$result")
        val sum = result.drawings + result.hentai + result.neutral + result.porn + result.sexy
        assertEquals("scores should be a softmax distribution", 1f, sum, 0.01f)
        assertFalse("neutral synthetic image must not be flagged", result.isFlagged)
    }

    @Test
    fun classifiesNeutralUriAsSafe() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val file = File(context.cacheDir, "nsfw_detector_test.jpg")
        file.outputStream().use { neutralBitmap().compress(Bitmap.CompressFormat.JPEG, 95, it) }

        var result: NsfwResult? = null
        val latch = CountDownLatch(1)
        NsfwDetector.create(context).classify(Uri.fromFile(file)) {
            result = it
            latch.countDown()
        }

        // Generous timeout: the first run may download the TFLite module from Play services.
        assertTrue("detector did not return within timeout", latch.await(120, TimeUnit.SECONDS))
        file.delete()
        assertNeutralResult(result)
    }

    @Test
    fun classifiesNeutralBitmapAsSafe() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext

        var result: NsfwResult? = null
        val latch = CountDownLatch(1)
        NsfwDetector.create(context).classify(neutralBitmap()) {
            result = it
            latch.countDown()
        }

        assertTrue("detector did not return within timeout", latch.await(120, TimeUnit.SECONDS))
        assertNeutralResult(result)
    }
}
