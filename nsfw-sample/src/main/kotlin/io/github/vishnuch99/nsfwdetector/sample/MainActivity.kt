package io.github.vishnuch99.nsfwdetector.sample

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import io.github.vishnuch99.nsfwdetector.NsfwDetector
import io.github.vishnuch99.nsfwdetector.NsfwResult

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme {
                Surface(modifier = Modifier.fillMaxSize()) {
                    NsfwCheckScreen()
                }
            }
        }
    }
}

@Composable
private fun NsfwCheckScreen() {
    val context = LocalContext.current
    val detector = remember { NsfwDetector.create(context) }

    var picked by remember { mutableStateOf(false) }
    var preview by remember { mutableStateOf<Bitmap?>(null) }
    var result by remember { mutableStateOf<NsfwResult?>(null) }
    var classifying by remember { mutableStateOf(false) }

    val pickImage = rememberLauncherForActivityResult(
        ActivityResultContracts.PickVisualMedia(),
    ) { uri ->
        if (uri != null) {
            picked = true
            preview = decodePreview(context, uri)
            result = null
            classifying = true
            detector.classify(uri) {
                result = it
                classifying = false
            }
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(24.dp),
        verticalArrangement = Arrangement.spacedBy(16.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Text("NsfwDetector", style = MaterialTheme.typography.headlineMedium)

        Button(onClick = {
            pickImage.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
        }) {
            Text("Pick an image")
        }

        preview?.let {
            Image(
                bitmap = it.asImageBitmap(),
                contentDescription = "Selected image",
                modifier = Modifier
                    .fillMaxWidth()
                    .height(280.dp),
                contentScale = ContentScale.Fit,
            )
        }

        when {
            classifying -> Text("Classifying…")
            result != null -> {
                val (label, confidence) = result!!.topClass()
                Text(
                    "Classification: $label" + if (result!!.isFlagged) " (flagged)" else " (safe)",
                    style = MaterialTheme.typography.titleMedium,
                )
                Text(
                    "Confidence: ${"%.1f".format(confidence * 100)}%",
                    style = MaterialTheme.typography.titleMedium,
                )
            }
            picked -> Text("Classifier unavailable (is Google Play services present?)")
        }
    }
}

private fun NsfwResult.topClass(): Pair<String, Float> = listOf(
    "Drawing" to drawings,
    "Hentai" to hentai,
    "Neutral" to neutral,
    "Porn" to porn,
    "Sexy" to sexy,
).maxBy { it.second }

/** Downsampled decode for on-screen preview only; classification decodes independently. */
private fun decodePreview(context: Context, uri: Uri): Bitmap? = try {
    val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    context.contentResolver.openInputStream(uri).use {
        BitmapFactory.decodeStream(it, null, bounds)
    }

    var sampleSize = 1
    while (bounds.outWidth / (sampleSize * 2) >= 1080) {
        sampleSize *= 2
    }
    val options = BitmapFactory.Options().apply { inSampleSize = sampleSize }
    context.contentResolver.openInputStream(uri).use {
        BitmapFactory.decodeStream(it, null, options)
    }
} catch (e: Exception) {
    Log.e("NsfwDetectorSample", "preview decode failed for $uri", e)
    null
}
