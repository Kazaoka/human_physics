plugins {
    id("com.android.application")
}

android {
    namespace = "com.humanphysics.demo"
    compileSdk = 36
    ndkVersion = "28.2.13676358"

    defaultConfig {
        applicationId = "com.humanphysics.demo"
        minSdk = 29
        targetSdk = 36
        versionCode = 1
        versionName = "0.1.0"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }

        externalNativeBuild {
            cmake {
                cppFlags += listOf("-std=c++20", "-Wall", "-Wextra", "-Wno-unused-parameter")
                arguments += listOf(
                    "-DANDROID_STL=c++_static",
                    "-DANDROID_TOOLCHAIN=clang"
                )
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            isShrinkResources = false
            externalNativeBuild {
                cmake {
                    cppFlags += listOf("-O3", "-flto", "-DNDEBUG")
                    cFlags += listOf("-O3", "-flto", "-DNDEBUG")
                    arguments += listOf(
                        "-DCMAKE_BUILD_TYPE=Release",
                        "-DCMAKE_SHARED_LINKER_FLAGS=-flto -Wl,--gc-sections -Wl,-s"
                    )
                }
            }
        }
        debug {
            isDebuggable = true
            isJniDebuggable = true
        }
    }

    externalNativeBuild {
        cmake {
            path = file("../native/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    // Zero Java/Kotlin source sets
    sourceSets {
        getByName("main") {
            java.setSrcDirs(emptyList<String>())
            assets.srcDirs("src/main/assets")
        }
    }

    packaging {
        jniLibs {
            useLegacyPackaging = false
        }
    }
}
