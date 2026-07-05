// Kotlin compilation comes from AGP 9's built-in Kotlin support; applying the standalone
// org.jetbrains.kotlin.android plugin (catalog version 2.1.20) conflicts with it
// ("extension 'kotlin' already registered"), so it is deliberately not applied here.
plugins {
    alias(libs.plugins.android.library)
}

android {
    namespace = "io.github.vishnuch99.nsfwdetector"
    compileSdk = 36

    defaultConfig {
        // Lower than the rest of the repo on purpose: play-services-tflite supports API 21+,
        // and consumers with minSdk 23 (e.g. Bookmark) must be able to depend on this module.
        minSdk = 23
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

dependencies {
    // TFLite runtime delivered by Google Play services: this library bundles no ML native
    // code of its own, which keeps consumers 16 KB page-size compliant. Version literals are
    // used instead of the catalog so this module adds nothing to the repo-level setup.
    api("com.google.android.gms:play-services-tflite-java:16.5.0")

    androidTestImplementation("androidx.test.ext:junit:1.2.1")
    androidTestImplementation("androidx.test:runner:1.6.2")
}
