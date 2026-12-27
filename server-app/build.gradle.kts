import java.util.Properties

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.serialization)
    alias(libs.plugins.kotlin.compose)
}

val localSdkDir: String? = rootProject.file("local.properties").takeIf { it.isFile }?.let { propsFile ->
    Properties().apply { propsFile.inputStream().use(::load) }.getProperty("sdk.dir")
} ?: System.getenv("ANDROID_HOME") ?: System.getenv("ANDROID_SDK_ROOT")

val mnnStaged = file("src/main/jniLibs/arm64-v8a/libMNN.so").isFile &&
    file("src/main/jniLibs/arm64-v8a/libllm.so").isFile &&
    file("src/main/cpp/third_party/mnn/include/llm/llm.hpp").isFile
val phononStaged = file("src/main/jniLibs/arm64-v8a/libptts_ffi.so").isFile &&
    file("third_party/phonon/include/ptts.h").isFile
val irodoriCpuStaged = file("third_party/irodori-cpu/android-arm64/lib/arm64-v8a/libirodori.a").isFile &&
    file("third_party/irodori-cpu/src/synthesizer.h").isFile
val neuTtsStaged = file("src/main/jniLibs/arm64-v8a/libneutts.so").isFile &&
    file("third_party/neutts-stage/include/neutts.h").isFile
val llamaCppStaged = file("src/main/jniLibs/arm64-v8a/libllama.so").isFile &&
    file("src/main/jniLibs/arm64-v8a/libmtmd.so").isFile &&
    file("src/main/jniLibs/arm64-v8a/libggml.so").isFile &&
    file("src/main/jniLibs/arm64-v8a/libggml-base.so").isFile &&
    file("third_party/llamacpp-stage/include/mtmd-helper.h").isFile
val pokkaStaged = file("src/main/jniLibs/arm64-v8a/libpokka_ffi.so").isFile &&
    file("third_party/pokka-stage/include/pokka_ffi.h").isFile

val enableMnn = (findProperty("localTtsEnableMnn")?.toString()?.toBoolean() ?: mnnStaged)
val enablePhonon = (findProperty("localTtsEnablePhonon")?.toString()?.toBoolean() ?: phononStaged)
val enableIrodoriCpu = (findProperty("localTtsEnableIrodoriCpu")?.toString()?.toBoolean() ?: irodoriCpuStaged)
val enableNeuTts = (findProperty("localTtsEnableNeuTts")?.toString()?.toBoolean() ?: neuTtsStaged)
val enableLlamaCpp = (findProperty("localTtsEnableLlamaCpp")?.toString()?.toBoolean() ?: llamaCppStaged)
val enablePokka = (findProperty("localTtsEnablePokka")?.toString()?.toBoolean() ?: pokkaStaged)
val ndkDirPresent = System.getenv("ANDROID_NDK_HOME")?.let { file(it).exists() } == true ||
    file("${localSdkDir ?: "/opt/android-sdk"}/ndk").let { it.exists() && (it.listFiles()?.isNotEmpty() == true) }
val enableNativeBuild = (findProperty("localTtsEnableNative")?.toString()?.toBoolean() ?: (ndkDirPresent || enablePhonon || enableMnn || enableIrodoriCpu || enableNeuTts || enableLlamaCpp || enablePokka))

android {
    namespace = "com.wearai.localtts.server"
    compileSdk = 35
    if (enableNativeBuild) {
        ndkVersion = "27.2.12479018"
    }

    defaultConfig {
        applicationId = "com.wearai.localtts.server"
        minSdk = 31
        targetSdk = 35
        versionCode = findProperty("localTtsVersionCode")?.toString()?.toIntOrNull() ?: 1
        versionName = findProperty("localTtsVersionName")?.toString() ?: "0.1.0"

        ndk {
            abiFilters += "arm64-v8a"
        }

        if (enableNativeBuild) {
            externalNativeBuild {
                cmake {
                    cppFlags += listOf("-std=c++17", "-O3", "-fexceptions")
                    arguments += listOf(
                        "-DANDROID_STL=c++_shared",
                        "-DLOCAL_TTS_ENABLE_MNN=${if (enableMnn) "ON" else "OFF"}",
                        "-DLOCAL_TTS_ENABLE_PHONON=${if (enablePhonon) "ON" else "OFF"}",
                        "-DLOCAL_TTS_ENABLE_IRODORI_CPU=${if (enableIrodoriCpu) "ON" else "OFF"}",
                        "-DLOCAL_TTS_ENABLE_NEUTTS=${if (enableNeuTts) "ON" else "OFF"}",
                        "-DLOCAL_TTS_ENABLE_LLAMACPP=${if (enableLlamaCpp) "ON" else "OFF"}",
                        "-DLOCAL_TTS_ENABLE_POKKA=${if (enablePokka) "ON" else "OFF"}",
                    )
                }
            }
        }
    }

    signingConfigs {
        getByName("debug") {
            val sharedDebugKeystore = file("debug.keystore")
            if (sharedDebugKeystore.exists()) {
                storeFile = sharedDebugKeystore
                storePassword = "android"
                keyAlias = "androiddebugkey"
                keyPassword = "android"
            }
        }
    }

    if (enableNativeBuild) {
        externalNativeBuild {
            cmake {
                path = file("src/main/cpp/CMakeLists.txt")
            }
        }
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    packaging {
        jniLibs {
            // Prevents UnsatisfiedLinkError with native MNN / OpenCL libraries on Android
            useLegacyPackaging = true
        }
        resources {
            excludes += setOf(
                "META-INF/INDEX.LIST",
                "META-INF/io.netty.versions.properties",
                "META-INF/DEPENDENCIES",
            )
        }
    }

    testOptions {
        unitTests.isReturnDefaultValues = true
    }
}

dependencies {
    implementation(project(":protocol"))
    implementation(project(":client-sdk"))

    implementation(libs.kotlinx.coroutines.core)
    implementation(libs.kotlinx.coroutines.android)
    implementation(libs.kotlinx.serialization.json)
    implementation(libs.okhttp)
    implementation(libs.onnxruntime.android.qnn)
    implementation(libs.mlkit.language.id)

    implementation(libs.ktor.server.core)
    implementation(libs.ktor.server.cio)
    implementation(libs.ktor.server.websockets)
    implementation(libs.ktor.server.content.negotiation)
    implementation(libs.ktor.serialization.kotlinx.json)

    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    implementation(libs.androidx.lifecycle.runtime.compose)
    implementation(libs.androidx.javascriptengine)

    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.ui.graphics)
    implementation(libs.androidx.compose.ui.tooling.preview)
    implementation(libs.androidx.compose.material3)

    testImplementation(libs.junit)
    testImplementation(libs.kotlinx.coroutines.test)
    testImplementation(libs.okhttp)
}
