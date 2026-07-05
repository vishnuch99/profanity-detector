// Like :nsfw-detector, this module relies on AGP 9's built-in Kotlin instead of the standalone
// kotlin-android/kotlin-compose plugins (the catalog's Kotlin 2.1.20 conflicts with AGP 9.2's
// registered 'kotlin' extension).
plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.compose)
}

android {
    namespace = "io.github.vishnuch99.nsfwdetector.sample"
    compileSdk = 36

    defaultConfig {
        applicationId = "io.github.vishnuch99.nsfwdetector.sample"
        minSdk = 24
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
    }

    buildFeatures {
        compose = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

dependencies {
    implementation(project(":nsfw-detector"))

    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.activity.compose)
    implementation(platform(libs.compose.bom))
    implementation(libs.compose.ui)
    implementation(libs.compose.material3)
    implementation(libs.compose.ui.tooling.preview)
    debugImplementation(libs.compose.ui.tooling)
}
