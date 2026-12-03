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

## Porting to Android

The parts that run on Android are already in place:

* every shader compiles as GLSL ES 3.10 (`#version 310 es`, checked with
  glslangValidator), uses at most 4 SSBOs and 128-invocation work groups, and
  rendering reads particles as vertex attributes (GLES may expose 0 vertex
  shader storage blocks);
* the GL backend uses only API common to GL 4.3 and GLES 3.1 and switches to
  `<GLES3/gl31.h>` under `__ANDROID__`;
* the Vulkan backend uses one universal queue, Vulkan 1.1, and picks a
  supported composite alpha and transform;
* shaders are embedded in the binary, so no asset loading is needed;
* `CMakeLists.txt` skips GLFW and links `GLESv3` / `EGL` when `ANDROID` is set.

Still to do: an Android `platform_window` implementation (`ANativeWindow`, EGL context or
`VK_KHR_android_surface`), a GameActivity/NativeActivity entry point and Gradle
project, touch mapping (drag rotates, two-finger drag pans, pinch zooms, all
through the existing `input_listener`), and handling the swapchain pre-rotation.

## License

MIT License. See [license.txt](license.txt).
