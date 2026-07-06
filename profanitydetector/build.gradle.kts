plugins {
    alias(libs.plugins.android.library)
    id("maven-publish")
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

    // Registers the "release" software component that the publishing block
    // below needs — AGP doesn't expose one for library modules by default.
    publishing {
        singleVariant("release")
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

// groupId/artifactId here are also what a future Maven Central publish would
// use; JitPack overrides them at build time regardless (com.github.<user>.<repo>
// as group, this module's name as artifact — see docs.jitpack.io/building
// under "Multi-module projects"), so this config serves both targets.
publishing {
    publications {
        register<MavenPublication>("release") {
            groupId = "io.github.vishnuch99"
            artifactId = "profanitydetector"
            version = "0.1.0"

            afterEvaluate {
                from(components["release"])
            }
        }
    }
}
