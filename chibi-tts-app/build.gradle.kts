plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.serialization)
}

android {
    namespace = "com.wearai.localtts.chibi"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.wearai.localtts.chibi"
        minSdk = 31
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"
    }

    signingConfigs {
        getByName("debug") {
            val sharedDebugKeystore = rootProject.file("server-app/debug.keystore")
            if (sharedDebugKeystore.exists()) {
                storeFile = sharedDebugKeystore
                storePassword = "android"
                keyAlias = "androiddebugkey"
                keyPassword = "android"
            }
        }
    }

    sourceSets {
        getByName("main") {
            // Copy ONLY chibi-tts + chibi-yomi Wasm/JS assets (~400 KB compressed), excluding 3.8 MB Mecari
            assets.srcDirs(layout.buildDirectory.dir("generated/chibi-minimal-assets"))
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
    }

    testOptions {
        unitTests.isReturnDefaultValues = true
    }
}

dependencies {
    implementation(libs.kotlinx.coroutines.core)
    implementation(libs.kotlinx.coroutines.android)
    implementation(libs.kotlinx.serialization.json)
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.javascriptengine)

    testImplementation(libs.junit)
    testImplementation(libs.kotlinx.coroutines.test)
}

val syncChibiMinimalAssets by tasks.registering(Sync::class) {
    from(rootProject.file("server-app/src/main/assets/chibi")) {
        include(
            "chibi_bridge.js",
            "frontend.js",
            "chibi_tts.js",
            "chibi_tts_relaxed.wasm",
            "chibi_tts_simd.wasm",
            "chibi_yomi.js",
            "chibi_yomi_relaxed.wasm",
            "chibi_yomi_simd.wasm",
            "layer1.js",
            "mecari_wasm_wrapper.js",
            "mecari_wasm_wrapper.wasm",
            "LICENSE_CHIBI_RUNTIME",
            "LICENSE_MECARI",
        )
    }
    into(layout.buildDirectory.dir("generated/chibi-minimal-assets/chibi"))
}

tasks.named("preBuild") {
    dependsOn(syncChibiMinimalAssets)
}
