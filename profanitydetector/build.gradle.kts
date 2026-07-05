plugins {
    alias(libs.plugins.android.library)
}

android {
    namespace = "io.github.vishnuch99.profanitydetector"
    compileSdk = 36

    defaultConfig {
        minSdk = 24
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    testOptions {
        unitTests {
            isIncludeAndroidResources = true
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
    }
}

dependencies {
    testImplementation(libs.junit)
    // Real org.json (not the Android SDK's throw-on-use stub) for the JVM
    // unit tests only — never ships in the published AAR.
    testImplementation("org.json:json:20240303")
}
