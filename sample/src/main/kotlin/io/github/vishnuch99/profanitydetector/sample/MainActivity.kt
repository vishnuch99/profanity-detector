package io.github.vishnuch99.profanitydetector.sample

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import io.github.vishnuch99.profanitydetector.ModerationResult
import io.github.vishnuch99.profanitydetector.ProfanityDetector

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme {
                Surface(modifier = Modifier.fillMaxSize()) {
                    ProfanityCheckScreen()
                }
            }
        }
    }
}

@Composable
private fun ProfanityCheckScreen() {
    val context = LocalContext.current
    val detector = remember { ProfanityDetector.create(context) }

    var text by remember { mutableStateOf("") }
    var contextText by remember { mutableStateOf("") }
    var result by remember { mutableStateOf<ModerationResult?>(null) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        OutlinedTextField(
            value = text,
            onValueChange = { text = it },
            label = { Text("Text") },
            modifier = Modifier.fillMaxWidth(),
        )

        OutlinedTextField(
            value = contextText,
            onValueChange = { contextText = it },
            label = { Text("Context (one message per line, optional)") },
            modifier = Modifier.fillMaxWidth(),
            minLines = 3,
        )

        Button(
            onClick = {
                val contextLines = contextText.lines().filter { it.isNotBlank() }
                result = detector.isProfane(text, contextLines)
            },
            modifier = Modifier.fillMaxWidth(),
        ) {
            Text("Check")
        }

        result?.let { r ->
            Text(if (r.isFlagged) "🚩 Flagged" else "✅ Clean")
            Text("Confidence: ${"%.1f".format(r.confidence * 100)}%")
        }
    }
}
