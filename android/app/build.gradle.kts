plugins {
    id("com.android.application")
}

android {
    namespace = "io.github.multiprecision.improvedsph"
    compileSdk = 37
    ndkVersion = "30.0.16248370"

    defaultConfig {
        applicationId = "io.github.multiprecision.improvedsph"
        // Android 10: Vulkan 1.1 is mandatory on 64-bit devices from here on.
        minSdk = 29
        targetSdk = 37
        versionCode = 1
        versionName = "1.0.0"

        ndk {
            abiFilters += listOf("arm64-v8a", "x86_64")
        }
        externalNativeBuild {
            cmake {
                arguments += listOf("-DANDROID_STL=c++_static")
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("../../CMakeLists.txt")
            // SDK Manager package "CMake 4.1.2" (it includes Ninja). Without it the AGP
            // default (3.22.1) is required, which is older than this project's 3.25.
            version = "4.1.2"
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            // Signed with the debug key so a release build can be installed for
            // profiling; use a real signing config for distribution.
            signingConfig = signingConfigs.getByName("debug")
        }
    }
}
