// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#include "platform/android/android_window.hpp"

#include "platform/android/touch_gestures.hpp"
#include "platform/window.hpp"

#include <EGL/egl.h>
#include <EGL/eglplatform.h>
#include <android/log.h>
#include <android/native_window.h>
#include <array>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef SPH_HAS_VULKAN
#include <bit>
#include <vulkan/vulkan_core.h>
// VK_KHR_android_surface; needs vulkan_core.h above, so it is a separate block.
#include <vulkan/vulkan_android.h>
#endif

namespace sph {

namespace {

constexpr const char* k_log_tag = "improved_sph";
constexpr std::chrono::seconds k_title_log_interval{5};

constexpr EGLint k_color_bits = 8;
constexpr EGLint k_depth_bits = 24;
constexpr EGLint k_fallback_depth_bits = 16;
constexpr EGLint k_es_major = 3;
constexpr EGLint k_es_minor = 1;

EGLConfig choose_config(EGLDisplay display)
{
    for (const EGLint depth : {k_depth_bits, k_fallback_depth_bits}) {
        const std::array<EGLint, 15> attributes = {EGL_RENDERABLE_TYPE,
                                                   EGL_OPENGL_ES3_BIT,
                                                   EGL_SURFACE_TYPE,
                                                   EGL_WINDOW_BIT,
                                                   EGL_RED_SIZE,
                                                   k_color_bits,
                                                   EGL_GREEN_SIZE,
                                                   k_color_bits,
                                                   EGL_BLUE_SIZE,
                                                   k_color_bits,
                                                   EGL_ALPHA_SIZE,
                                                   0,
                                                   EGL_DEPTH_SIZE,
                                                   depth,
                                                   EGL_NONE};
        EGLConfig config = nullptr;
        EGLint count = 0;
        if (eglChooseConfig(display, attributes.data(), &config, 1, &count) == EGL_TRUE &&
            count > 0) {
            return config;
        }
    }
    throw std::runtime_error("no EGL config for OpenGL ES 3 with a depth buffer");
}

} // namespace

android_window::android_window(graphics_api api, ANativeWindow* window, touch_gestures& gestures)
    : api_(api), window_(window), gestures_(gestures)
{
    if (window_ == nullptr) {
        throw std::runtime_error("the activity has no window");
    }
    if (api_ == graphics_api::opengl) {
        create_egl_context();
    }
}

android_window::~android_window()
{
    destroy_egl_context();
}

void android_window::create_egl_context()
{
    display_ = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if (display_ == EGL_NO_DISPLAY || eglInitialize(display_, nullptr, nullptr) != EGL_TRUE) {
        throw std::runtime_error("eglInitialize failed");
    }
    try {
        const auto& config = choose_config(display_);
        const std::array<EGLint, 5> context_attributes = {
            EGL_CONTEXT_MAJOR_VERSION, k_es_major, EGL_CONTEXT_MINOR_VERSION, k_es_minor, EGL_NONE};
        context_ = eglCreateContext(display_, config, EGL_NO_CONTEXT, context_attributes.data());
        if (context_ == EGL_NO_CONTEXT) {
            throw std::runtime_error("OpenGL ES 3.1 is not supported");
        }
        surface_ = eglCreateWindowSurface(display_, config, window_, nullptr);
        if (surface_ == EGL_NO_SURFACE) {
            throw std::runtime_error("eglCreateWindowSurface failed");
        }
        if (eglMakeCurrent(display_, surface_, surface_, context_) != EGL_TRUE) {
            throw std::runtime_error("eglMakeCurrent failed");
        }
    }
    catch (...) {
        destroy_egl_context();
        throw;
    }
}

void android_window::destroy_egl_context()
{
    if (display_ == EGL_NO_DISPLAY) {
        return;
    }
    eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    if (context_ != EGL_NO_CONTEXT) {
        eglDestroyContext(display_, context_);
        context_ = EGL_NO_CONTEXT;
    }
    if (surface_ != EGL_NO_SURFACE) {
        eglDestroySurface(display_, surface_);
        surface_ = EGL_NO_SURFACE;
    }
    eglTerminate(display_);
    display_ = EGL_NO_DISPLAY;
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): platform_window signature
void android_window::framebuffer_size(int& width, int& height) const
{
    width = ANativeWindow_getWidth(window_);
    height = ANativeWindow_getHeight(window_);
}

void android_window::set_title(const std::string& title)
{
    const auto now = std::chrono::steady_clock::now();
    if (now - last_title_log_ >= k_title_log_interval) {
        last_title_log_ = now;
        __android_log_write(ANDROID_LOG_INFO, k_log_tag, title.c_str());
    }
}

void android_window::set_input_listener(input_listener* listener)
{
    gestures_.set_listener(listener);
}

void android_window::swap_buffers()
{
    if (surface_ != EGL_NO_SURFACE) {
        eglSwapBuffers(display_, surface_);
    }
}

void android_window::set_swap_interval(int interval)
{
    if (display_ != EGL_NO_DISPLAY) {
        eglSwapInterval(display_, interval);
    }
}

std::vector<const char*> android_window::vulkan_instance_extensions() const
{
#ifdef SPH_HAS_VULKAN
    return {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_ANDROID_SURFACE_EXTENSION_NAME};
#else
    return {};
#endif
}

uint64_t android_window::create_vulkan_surface(void* vk_instance) const
{
#ifdef SPH_HAS_VULKAN
    const VkAndroidSurfaceCreateInfoKHR create_info{
        .sType = VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR,
        .pNext = nullptr,
        .flags = 0,
        .window = window_};
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    if (vkCreateAndroidSurfaceKHR(
            static_cast<VkInstance>(vk_instance), &create_info, nullptr, &surface) != VK_SUCCESS) {
        return 0;
    }
    return std::bit_cast<uint64_t>(surface);
#else
    static_cast<void>(vk_instance);
    return 0;
#endif
}

} // namespace sph
