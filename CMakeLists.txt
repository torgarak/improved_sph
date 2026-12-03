cmake_minimum_required(VERSION 3.25)

project(improved_sph VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set_property(GLOBAL PROPERTY USE_FOLDERS ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON) # for clang-tidy and IDEs

option(SPH_ENABLE_OPENGL "Build the OpenGL 4.3 / OpenGL ES 3.1 backend" ON)
option(SPH_ENABLE_VULKAN "Build the Vulkan 1.1 backend (needs the Vulkan SDK for glslc)" ON)

include(FetchContent)

# ---------------------------------------------------------------------------
# Third-party libraries
# ---------------------------------------------------------------------------
find_package(glm CONFIG QUIET)
if(NOT TARGET glm::glm)
    set(GLM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(GLM_BUILD_LIBRARY OFF CACHE BOOL "" FORCE)
    set(GLM_BUILD_INSTALL OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(glm
        GIT_REPOSITORY https://github.com/g-truc/glm.git
        GIT_TAG 1.0.3
        GIT_SHALLOW TRUE
        SYSTEM)
    FetchContent_MakeAvailable(glm)
endif()

if(NOT ANDROID)
    find_package(glfw3 3.4 CONFIG QUIET)
    if(NOT TARGET glfw)
        set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
        set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(glfw
            GIT_REPOSITORY https://github.com/glfw/glfw.git
            GIT_TAG 3.5.1
            GIT_SHALLOW TRUE
            SYSTEM)
        FetchContent_MakeAvailable(glfw)
    endif()
endif()

if(SPH_ENABLE_VULKAN)
    if(ANDROID)
        # libvulkan and its headers are part of the NDK, and so is glslc (shader-tools).
        file(GLOB SPH_NDK_SHADER_TOOLS LIST_DIRECTORIES true "${ANDROID_NDK}/shader-tools/*")
        find_program(SPH_GLSLC glslc
            HINTS ${SPH_NDK_SHADER_TOOLS} ENV VULKAN_SDK
            PATH_SUFFIXES bin Bin
            NO_CMAKE_FIND_ROOT_PATH)
        if(NOT SPH_GLSLC)
            message(WARNING "glslc not found in the NDK: building without the Vulkan backend")
            set(SPH_ENABLE_VULKAN OFF)
        endif()
    else()
        find_package(Vulkan COMPONENTS glslc)
        if(NOT Vulkan_FOUND OR NOT Vulkan_GLSLC_EXECUTABLE)
            message(WARNING "Vulkan SDK (with glslc) not found: building without the Vulkan backend")
            set(SPH_ENABLE_VULKAN OFF)
        else()
            set(SPH_GLSLC ${Vulkan_GLSLC_EXECUTABLE})
        endif()
    endif()
endif()

if(NOT SPH_ENABLE_OPENGL AND NOT SPH_ENABLE_VULKAN)
    message(FATAL_ERROR "At least one graphics backend must be enabled")
endif()

# ---------------------------------------------------------------------------
# Shaders
#
# Every shader is written once in the common subset of GLSL 4.50 (Vulkan),
# GLSL 4.30 core (desktop OpenGL) and GLSL ES 3.10 (Android). The sources carry
# no #version line; it is supplied per target:
#   * Vulkan : glslc -std=450core --target-env=vulkan1.1 -DVULKAN -> SPIR-V
#   * OpenGL : the GLSL text (with #include resolved) is embedded and compiled
#              by the driver at runtime with a "#version 430 core" or
#              "#version 310 es" preamble.
# Both forms are embedded into the executable, so no shader files need to be
# shipped next to it (or packed as Android assets).
# ---------------------------------------------------------------------------
set(SPH_SHADER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/shaders)
set(SPH_GENERATED_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
set(SPH_EMBED_SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_file.cmake)
set(SPH_SHADER_INCLUDES ${SPH_SHADER_DIR}/common.glsl ${SPH_SHADER_DIR}/neighbor_search.glsl)

# name;file;extra glslc defines (comma separated, may be empty)
set(SPH_SHADERS
    "count|count.comp|"
    "scan_blocks|scan_blocks.comp|"
    "scan_add|scan_add.comp|"
    "scatter|scatter.comp|"
    "scatter_brute|scatter.comp|BRUTE_FORCE"
    "density|density.comp|"
    "density_brute|density.comp|BRUTE_FORCE"
    "force_integrate|force_integrate.comp|"
    "force_integrate_brute|force_integrate.comp|BRUTE_FORCE"
    "particle_vert|particle.vert|"
    "particle_frag|particle.frag|"
    "box_vert|box.vert|"
    "box_frag|box.frag|")

set(SPH_EMBEDDED_HEADERS)
set(SPH_GLSL_EMBEDDED_FILES)
foreach(entry IN LISTS SPH_SHADERS)
    string(REPLACE "|" ";" parts "${entry}")
    list(GET parts 0 name)
    list(GET parts 1 file)
    list(LENGTH parts parts_len)
    set(defines "")
    if(parts_len GREATER 2)
        list(GET parts 2 defines)
    endif()

    # GLSL text for the OpenGL backend: one per source file (the variants are
    # produced at runtime by injecting #defines).
    string(REPLACE "." "_" glsl_symbol "${file}")
    if(NOT glsl_symbol IN_LIST SPH_GLSL_EMBEDDED_FILES)
        list(APPEND SPH_GLSL_EMBEDDED_FILES ${glsl_symbol})
        set(out ${SPH_GENERATED_DIR}/glsl_${glsl_symbol}.h)
        add_custom_command(
            OUTPUT ${out}
            COMMAND ${CMAKE_COMMAND} -DINPUT=${SPH_SHADER_DIR}/${file} -DOUTPUT=${out}
                    -DSYMBOL=sph_glsl_${glsl_symbol} -DTEXT=ON -DINCLUDE_DIR=${SPH_SHADER_DIR}
                    -P ${SPH_EMBED_SCRIPT}
            DEPENDS ${SPH_SHADER_DIR}/${file} ${SPH_SHADER_INCLUDES} ${SPH_EMBED_SCRIPT}
            COMMENT "Embedding GLSL ${file}"
            VERBATIM)
        list(APPEND SPH_EMBEDDED_HEADERS ${out})
    endif()

    if(SPH_ENABLE_VULKAN)
        set(define_args)  # glslang predefines VULKAN when targeting Vulkan
        if(defines)
            string(REPLACE "," ";" define_list "${defines}")
            foreach(d IN LISTS define_list)
                list(APPEND define_args -D${d}=1)
            endforeach()
        endif()
        get_filename_component(ext "${file}" EXT)
        string(SUBSTRING "${ext}" 1 -1 stage)
        set(spv ${SPH_GENERATED_DIR}/spv/${name}.spv)
        set(out ${SPH_GENERATED_DIR}/spv_${name}.h)
        add_custom_command(
            OUTPUT ${out}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${SPH_GENERATED_DIR}/spv
            COMMAND ${SPH_GLSLC} -fshader-stage=${stage} -std=450core
                    --target-env=vulkan1.1 -O ${define_args}
                    -I ${SPH_SHADER_DIR} -o ${spv} ${SPH_SHADER_DIR}/${file}
            COMMAND ${CMAKE_COMMAND} -DINPUT=${spv} -DOUTPUT=${out} -DSYMBOL=sph_spv_${name}
                    -DTEXT=OFF -P ${SPH_EMBED_SCRIPT}
            DEPENDS ${SPH_SHADER_DIR}/${file} ${SPH_SHADER_INCLUDES} ${SPH_EMBED_SCRIPT}
            COMMENT "Compiling ${file} -> ${name}.spv"
            VERBATIM)
        list(APPEND SPH_EMBEDDED_HEADERS ${out})
    endif()
endforeach()

add_custom_target(sph_shaders DEPENDS ${SPH_EMBEDDED_HEADERS}
    SOURCES ${SPH_SHADER_INCLUDES}
            ${SPH_SHADER_DIR}/count.comp ${SPH_SHADER_DIR}/scan_blocks.comp
            ${SPH_SHADER_DIR}/scan_add.comp ${SPH_SHADER_DIR}/scatter.comp
            ${SPH_SHADER_DIR}/density.comp ${SPH_SHADER_DIR}/force_integrate.comp
            ${SPH_SHADER_DIR}/particle.vert ${SPH_SHADER_DIR}/particle.frag
            ${SPH_SHADER_DIR}/box.vert ${SPH_SHADER_DIR}/box.frag)

# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------
set(SPH_SOURCES
    src/app/application.cpp
    src/app/application.hpp
    src/app/options.cpp
    src/app/options.hpp
    src/core/camera.cpp
    src/core/camera.hpp
    src/core/image.cpp
    src/core/image.hpp
    src/core/simulation.cpp
    src/core/simulation.hpp
    src/core/validation.cpp
    src/core/validation.hpp
    src/platform/window.hpp
    src/render/backend.cpp
    src/render/backend.hpp
    src/render/shader_library.cpp
    src/render/shader_library.hpp)

if(ANDROID)
    list(APPEND SPH_SOURCES
        src/platform/android/android_main.cpp
        src/platform/android/android_window.cpp
        src/platform/android/android_window.hpp
        src/platform/android/touch_gestures.cpp
        src/platform/android/touch_gestures.hpp)
else()
    list(APPEND SPH_SOURCES
        src/main.cpp
        src/platform/glfw_window.cpp
        src/platform/glfw_window.hpp)
endif()
if(SPH_ENABLE_OPENGL)
    list(APPEND SPH_SOURCES src/render/gl/gl_backend.cpp src/render/gl/gl_backend.hpp)
    if(NOT ANDROID)
        list(APPEND SPH_SOURCES third_party/gl3w/src/gl3w.c)
    endif()
endif()
if(SPH_ENABLE_VULKAN)
    list(APPEND SPH_SOURCES src/render/vk/vk_backend.cpp src/render/vk/vk_backend.hpp)
endif()

if(ANDROID)
    # Loaded by android.app.NativeActivity (android/app/src/main/AndroidManifest.xml).
    add_library(native_app_glue STATIC
        ${ANDROID_NDK}/sources/android/native_app_glue/android_native_app_glue.c)
    target_include_directories(native_app_glue SYSTEM PUBLIC
        ${ANDROID_NDK}/sources/android/native_app_glue)
    target_link_libraries(native_app_glue PUBLIC android log)
    add_library(improved_sph SHARED ${SPH_SOURCES})
    target_link_libraries(improved_sph PRIVATE native_app_glue)
    # The glue defines the activity's entry point; keep it although nothing references it.
    target_link_options(improved_sph PRIVATE "-uANativeActivity_onCreate")
else()
    add_executable(improved_sph ${SPH_SOURCES})
endif()
add_dependencies(improved_sph sph_shaders)
target_include_directories(improved_sph PRIVATE src ${SPH_GENERATED_DIR})
target_link_libraries(improved_sph PRIVATE glm::glm)
target_compile_definitions(improved_sph PRIVATE
    GLM_FORCE_RADIANS
    GLM_FORCE_XYZW_ONLY # plain struct members instead of unions (cppcoreguidelines-pro-type-union-access)
    GLM_ENABLE_EXPERIMENTAL
    $<$<BOOL:${SPH_ENABLE_OPENGL}>:SPH_HAS_OPENGL=1>
    $<$<BOOL:${SPH_ENABLE_VULKAN}>:SPH_HAS_VULKAN=1>)

if(NOT ANDROID)
    target_link_libraries(improved_sph PRIVATE glfw)
endif()
if(SPH_ENABLE_OPENGL)
    if(ANDROID)
        target_link_libraries(improved_sph PRIVATE GLESv3 EGL)
    else()
        target_include_directories(improved_sph SYSTEM PRIVATE third_party/gl3w/include)
        find_package(OpenGL REQUIRED)
        target_link_libraries(improved_sph PRIVATE OpenGL::GL ${CMAKE_DL_LIBS})
    endif()
endif()
if(SPH_ENABLE_VULKAN)
    if(ANDROID)
        target_link_libraries(improved_sph PRIVATE vulkan)
        target_compile_definitions(improved_sph PRIVATE VK_USE_PLATFORM_ANDROID_KHR)
    else()
        target_link_libraries(improved_sph PRIVATE Vulkan::Vulkan)
    endif()
endif()

if(MSVC)
    # Warnings for our C++ only; the generated gl3w loader is C.
    target_compile_options(improved_sph PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4 /permissive-> /utf-8 /MP)
    target_compile_definitions(improved_sph PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
    set_property(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY VS_STARTUP_PROJECT improved_sph)
else()
    target_compile_options(improved_sph PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)
endif()

set_target_properties(improved_sph PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    VS_DEBUGGER_WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
