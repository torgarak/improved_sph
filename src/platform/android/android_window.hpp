// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#ifndef SPH_PLATFORM_ANDROID_ANDROID_WINDOW_HPP
#define SPH_PLATFORM_ANDROID_ANDROID_WINDOW_HPP

#include "platform/android/touch_gestures.hpp"
#include "platform/window.hpp"

#include <EGL/egl.h>
#include <android/native_window.h>
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace sph {

// An ANativeWindow with an OpenGL ES 3.1 context (EGL) or prepared for a Vulkan
// surface. The window belongs to the activity; this object only borrows it and
// must be destroyed before the activity's APP_CMD_TERM_WINDOW returns.
// Events are pumped by the entry point (android_main.cpp), not by poll_events().
class android_window final : public platform_window {
public:
    android_window(graphics_api api, ANativeWindow* window, touch_gestures& gestures);
    ~android_window() override;
    android_window(const android_window&) = delete;
    android_window& operator=(const android_window&) = delete;
    android_window(android_window&&) = delete;
    android_window& operator=(android_window&&) = delete;

    [[nodiscard]] graphics_api api() const override { return api_; }
    void framebuffer_size(int& width, int& height) const override;
    // There is no title bar: the text goes to logcat every few seconds.
    void set_title(const std::string& title) override;
    [[nodiscard]] bool should_close() const override { return false; }
    void poll_events() override {}
    void wait_events() override {}
    void set_input_listener(input_listener* listener) override;

    void swap_buffers() override;
    void set_swap_interval(int interval) override;

    [[nodiscard]] std::vector<const char*> vulkan_instance_extensions() const override;
    uint64_t create_vulkan_surface(void* vk_instance) const override;

private:
    void create_egl_context();
    void destroy_egl_context();

    graphics_api api_;
    ANativeWindow* window_;
    touch_gestures& gestures_;
    EGLDisplay display_ = EGL_NO_DISPLAY;
    EGLSurface surface_ = EGL_NO_SURFACE;
    EGLContext context_ = EGL_NO_CONTEXT;
    std::chrono::steady_clock::time_point last_title_log_;
};

} // namespace sph

#endif // SPH_PLATFORM_ANDROID_ANDROID_WINDOW_HPP
