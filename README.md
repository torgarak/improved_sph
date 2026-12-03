# Improved SPH: 3D fluid simulation in Vulkan and OpenGL

A 3D Smoothed Particle Hydrodynamics fluid simulation on the GPU, with Vulkan
1.1 and OpenGL 4.3 backends selectable at runtime. It merges and extends the
undergraduate thesis projects
[sph_vulkan](https://github.com/multiprecision/sph_vulkan) and
[sph_opengl](https://github.com/multiprecision/sph_opengl)
([thesis](https://github.com/multiprecision/undergraduate_thesis)).

What changed compared with the thesis implementations:

* **3D** with an orbit camera (rotate, pan and zoom around the container).
* **One code base, two APIs.** The same GLSL source becomes SPIR-V for Vulkan
  and is compiled at runtime for OpenGL 4.3 / OpenGL ES 3.1.
* **O(N) uniform-grid neighbour search** (GPU counting sort + prefix sum)
  instead of the O(N^2) all-pairs loop: 26-87x faster at 9k-38k particles, and
  half a million particles at ~9 ms per step on a GeForce MX450.
* **Correctness fixes** in shaders and synchronisation (out-of-bounds
  invocations, missing memory barriers, NaN on coincident particles, corner
  escapes). See [docs/shader_assessment.md](docs/shader_assessment.md).
* **Built-in validation** against a CPU brute-force reference, a benchmark mode
  and PNG screenshots.
* **Android-ready layout.** Shaders stay inside the GLES 3.1 subset and the
  platform layer is separate from the renderer.

## Building (Windows)

Requirements: Visual Studio 2026 (Desktop development with C++, which includes
CMake and Ninja) and the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) (for
`glslc`). GLFW 3.5.1 and GLM 1.0.3 are downloaded by CMake on the first
configure.

From a *Developer PowerShell for VS*:

```powershell
cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release
```

```powershell
cmake --build build/release
```

```powershell
.\build\release\bin\improved_sph.exe
```

Or open the folder in Visual Studio (CMake project) and run `improved_sph`.
Without the Vulkan SDK the build continues with only the OpenGL backend.
Options: `-DSPH_ENABLE_VULKAN=OFF`, `-DSPH_ENABLE_OPENGL=OFF`.

## Usage

```
improved_sph [--api vulkan|opengl] [--scene 1|2|3] [--particles N]
             [--search grid|brute] [--substeps N] [--viscosity ALPHA]
             [--gpu N] [--size WxH] [--no-vsync] [--debug]
             [--validate [STEPS]] [--samples N] [--benchmark FRAMES] [--screenshot FILE]
```

Vulkan is the default and falls back to OpenGL if unavailable (unless `--api`
is given). Scenes: 1 = drop cube (thesis test case 1), 2 = dam break (thesis
test case 2, default), 3 = double dam break.

| Input | Action |
|-------|--------|
| Left drag, arrows, WASD | orbit |
| Right / middle drag | pan |
| Wheel, Q / E, + / - | zoom |
| C | reset camera |
| Space / . | pause / single step |
| R, 1 2 3, Tab | reset / choose scene |
| G | toggle uniform grid / brute force (live comparison) |
| [ ] | halve / double steps per frame |
| F12 or P | save `screenshot_N.png` |
| Esc | quit |

The title bar shows FPS, GPU time per simulation step (timestamp queries) and
simulated time.

### Testing

```powershell
.\improved_sph.exe --api vulkan --validate 1000 --particles 30000
```

```powershell
.\improved_sph.exe --api opengl --validate 1000 --particles 30000
```

Each run checks the GPU sort, the cell table and the densities against a CPU
brute-force reference, and returns exit code 0 on success. Add `--debug` to
enable the Vulkan validation layer or GL debug output.

## Project layout

```
shaders/            GLSL shared by all backends (no #version line)
  common.glsl         sim_params block, particle layout, cell helpers
  neighbor_search.glsl  grid / brute-force neighbour iteration macros
  count, scan_blocks, scan_add, scatter, density, force_integrate .comp
  particle.vert/.frag   instanced sphere impostors
  box.vert/.frag        container wireframe
cmake/embed_file.cmake  embeds GLSL text and SPIR-V into the executable
src/core/           simulation setup, camera, validation, PNG writer (API independent)
src/platform/       platform_window / input_listener abstraction + GLFW implementation
src/render/         graphics_backend interface, binding points, shader library
  gl/                 OpenGL 4.3 / GLES 3.1 backend
  vk/                 Vulkan 1.1 backend
src/app/            command line, main loop, input mapping
docs/               shader assessment and design notes
```

## Code style

C++ and GLSL follow `.clang-format` (LLVM based, 4 spaces, 100 columns,
Stroustrup braces) and `.clang-tidy` (bugprone, cert, cppcoreguidelines, misc,
modernize, performance, portability, readability). Names are `lower_case`
everywhere, types included (std style); only template parameters and concepts
are `CamelCase`, macros are `UPPER_CASE`, and private/protected members end in
`_`. The project currently has no clang-tidy findings; the few deliberate
exceptions (C/driver APIs that require a cast or a fixed name/signature) carry a
`NOLINT` with the reason.

Both tools ship with Visual Studio (`VC\Tools\Llvm\x64\bin`). From a
*Developer PowerShell for VS*, after configuring (which writes
`build/release/compile_commands.json`):

```powershell
Get-ChildItem src -Recurse -Include *.cpp,*.hpp | ForEach-Object { clang-format -i --style=file $_.FullName }
```

```powershell
Get-ChildItem shaders -File | ForEach-Object { clang-format -i --style=file --assume-filename=shader.cpp $_.FullName }
```

```powershell
Get-ChildItem src -Recurse -Include *.cpp | ForEach-Object { clang-tidy -p build/release --quiet $_.FullName }
```

Third-party code (GLM, GLFW, gl3w, the Vulkan headers) is included as `SYSTEM`,
so clang-tidy only reports on this project's sources.

## Android

The same code runs on Android 10+ (API 29) devices with Vulkan 1.1 or OpenGL ES
3.1, as a `NativeActivity` with no Java code. The project is in `android/`; it
builds the top-level `CMakeLists.txt` for `arm64-v8a` (phones) and `x86_64`
(emulator). Shaders are compiled with the NDK's own `glslc`, so the Vulkan SDK is
not needed.

### Building for Android

Requirements: Android Studio (or the command-line tools) with these SDK Manager
packages: SDK platform 37, NDK 30.0.16248370 and CMake 4.1.2 (it includes Ninja;
the version is pinned in `android/app/build.gradle.kts`). Open `android/` in
Android Studio and run, or from PowerShell with `JAVA_HOME` set to a JDK 17+:

```powershell
$env:JAVA_HOME = 'C:\Program Files\Android\Android Studio\jbr'
```

```powershell
cd android; .\gradlew.bat installDebug
```

To run clang-tidy on the Android-only code, use the compile database that Gradle
writes to `android/app/.cxx/Debug/<hash>/arm64-v8a/`. Pass the NDK clang's
resource directory, or the NDK's libc++ headers will not parse:
`--extra-arg=-resource-dir=<ndk>/toolchains/llvm/prebuilt/windows-x86_64/lib/clang/21`.

### Running on Android

| Touch | Action |
|-------|--------|
| One-finger drag | orbit |
| Two-finger drag / pinch | pan / zoom |
| Double tap | reset camera |
| Two-finger tap | pause / resume |
| Three-finger tap | next scene |
| Four-finger tap | toggle uniform grid / brute force |

A hardware keyboard (or the emulator's) uses the desktop keys. Rotating the
device keeps the simulation running. Leaving the app keeps the particle state,
and it resumes where it stopped.

The default is 30,000 particles. Command-line options go in the `args` intent
extra, and the output (including the FPS / GPU-time line every 5 s) is in logcat
under the tag `improved_sph`:

```powershell
adb shell am start -S -n io.github.multiprecision.improvedsph/android.app.NativeActivity --es args "'--api opengl --particles 60000'"
```

```powershell
adb shell am start -S -n io.github.multiprecision.improvedsph/android.app.NativeActivity --es args "'--validate 300'"
```

```powershell
adb logcat -s improved_sph
```

Screenshots (`P`) are saved to `/sdcard/Android/data/io.github.multiprecision.improvedsph/files/`.

Measured on a Galaxy A55 (Exynos 1480, Xclipse 530, Android 17) with
`--benchmark 600`, 4 steps per frame, uniform grid:

| Particles | Vulkan | OpenGL ES (ANGLE) |
|-----------|--------|-------------------|
| 29,233 | 1.99 ms/step, 105 FPS | 2.12 ms/step, 98 FPS |
| 58,812 | 4.58 ms/step, 49 FPS | 4.69 ms/step, 48 FPS |

`--validate 300` passes on both APIs there. The maximum relative density error
against the CPU reference is 3.7e-7 on Vulkan and 4.8e-7 on OpenGL ES.

### Implementation notes

* `src/platform/android/`: `android_window` (EGL ES 3.1 context or
  `VK_KHR_android_surface`), `touch_gestures` (platform-independent gesture
  recognizer), `android_main.cpp` (lifecycle, input, logcat, intent arguments).
* The app creates the graphics surface when the activity's window appears.
  When the window goes away, it reads the particles back and destroys the
  surface.
* Vulkan uses *pre-rotation*. The swapchain keeps the display's native orientation
  (`preTransform = currentTransform`) and the projection rotates the scene, so
  the compositor needs no extra rotation pass. `VK_SUBOPTIMAL_KHR` does not
  trigger a swapchain rebuild; size and transform changes are checked every
  frame instead.
* Every shader compiles as GLSL ES 3.10, uses at most 4 SSBOs and 128-invocation
  work groups, and rendering reads particles as vertex attributes (GLES may
  expose 0 vertex shader storage blocks). The GL backend uses only the API common
  to GL 4.3 and GLES 3.1.

## License

MIT License. See [license.txt](license.txt).
