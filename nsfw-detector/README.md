# nsfw-detector

Headless on-device NSFW image classification for Android. No UI, no cloud
API, no bundled ML native code — a 4.7 MB quantized MobileNetV2 model run on
the TensorFlow Lite runtime that Google Play services already provides on
the device.

```kotlin
val detector = NsfwDetector.create(context)

detector.classify(imageUri) { result ->        // or classify(bitmap) { ... }
    when {
        result == null -> { /* classifier unavailable — decide fail-open vs fail-closed */ }
        result.isFlagged -> { /* block the image */ }
        else -> { /* proceed */ }
    }
}
```

The callback is always invoked on the main thread. `NsfwResult` carries the
model's five softmax scores (`drawings`, `hentai`, `neutral`, `porn`,
`sexy`) plus `isFlagged`, computed against the thresholds the detector was
created with:

```kotlin
// Defaults: porn/hentai >= 0.7, porn + hentai >= 0.8, sexy >= 0.95.
// "sexy" (swimwear/lingerie) only flags when near-certain — lower it for
// stricter filtering.
NsfwDetector.create(context, NsfwThresholds(explicit = 0.6f, sexy = 0.8f))
```

## Model

[GantMan/nsfw_model](https://github.com/GantMan/nsfw_model) MobileNetV2 1.4
@ 224 px (MIT licensed) — the model behind [NSFWJS](https://nsfwjs.com/) —
with dynamic-range int8 weight quantization (17 MB → 4.7 MB). The quantized
weights agree with the float model on blocking decisions across a synthetic
validation battery, and nsfwjs.com serves the quantized variant as its own
production default. Default thresholds follow community consensus for this
model (~0.7 on the explicit classes).

## Runtime

Inference runs on the TFLite runtime delivered by **Google Play services**
(`play-services-tflite-java`): this library ships no `libtensorflowlite*.so`
of its own, so it adds no 16 KB page-size alignment surface to your app and
the runtime is kept up to date by Google. The trade-off: **a device without
Google Play services cannot classify** — the callback receives `null` and
your app chooses whether to fail open or closed.

A classification takes ~100 ms on a mid-range device after the first call
(the first call additionally pays one-time Play services initialisation).

## Size

~4.7 MB added to the consuming app (the model asset). The Play services
client stub is ~100 KB.
