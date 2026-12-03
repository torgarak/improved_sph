// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#include "platform/glfw_window.hpp"

#include "platform/window.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef SPH_HAS_VULKAN
#include <vulkan/vulkan_core.h>
#define GLFW_INCLUDE_VULKAN
#else
#define GLFW_INCLUDE_NONE
#endif
#include <GLFW/glfw3.h>

namespace sph {

const char* to_string(graphics_api api)
{
    return api == graphics_api::vulkan ? "Vulkan" : "OpenGL";
}

namespace {

constexpr int k_gl_major_version = 4;
constexpr int k_gl_minor_version = 3;
constexpr int k_depth_bits = 24;
// Each wheel notch zooms by this factor.
constexpr double k_scroll_zoom_base = 0.9;

// Windows sharing the GLFW library; it is initialised by the first and
// terminated by the last.
int& glfw_user_count()
{
    static int count = 0;
    return count;
}

void glfw_error_callback(int code, const char* description)
{
    std::cerr << "[GLFW] error " << code << ": " << description << '\n';
}

} // namespace

glfw_window::glfw_window(graphics_api api, int width, int height, bool visible) : api_(api)
{
    if (glfw_user_count()++ == 0) {
        glfwSetErrorCallback(glfw_error_callback);
        if (glfwInit() == 0) {
            --glfw_user_count();
            throw std::runtime_error("GLFW initialisation failed");
        }
    }

    glfwDefaultWindowHints();
    glfwWindowHint(GLFW_VISIBLE, visible ? GLFW_TRUE : GLFW_FALSE);
    if (api == graphics_api::vulkan) {
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    }
    else {
        glfwWindowHint(GLFW_CLIENT_API, GLFW_OPENGL_API);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, k_gl_major_version);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, k_gl_minor_version);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
        glfwWindowHint(GLFW_DEPTH_BITS, k_depth_bits);
#ifndef NDEBUG
        glfwWindowHint(GLFW_OPENGL_DEBUG_CONTEXT, GLFW_TRUE);
#endif
    }

    window_ = glfwCreateWindow(width, height, "Improved SPH", nullptr, nullptr);
    if (window_ == nullptr) {
        if (--glfw_user_count() == 0) {
            glfwTerminate();
        }
        throw std::runtime_error(api == graphics_api::vulkan
                                     ? "window creation failed"
                                     : "window creation failed (OpenGL 4.3 core required)");
    }
    if (api == graphics_api::opengl) {
        glfwMakeContextCurrent(window_);
    }

    glfwSetWindowUserPointer(window_, this);
    glfwSetKeyCallback(window_, key_callback);
    glfwSetMouseButtonCallback(window_, mouse_button_callback);
    glfwSetCursorPosCallback(window_, cursor_position_callback);
    glfwSetScrollCallback(window_, scroll_callback);
}

glfw_window::~glfw_window()
{
    if (window_ != nullptr) {
        glfwDestroyWindow(window_);
    }
    if (--glfw_user_count() == 0) {
        glfwTerminate();
    }
}

void glfw_window::framebuffer_size(int& width, int& height) const
{
    glfwGetFramebufferSize(window_, &width, &height);
}

void glfw_window::set_title(const std::string& title)
{
    glfwSetWindowTitle(window_, title.c_str());
}

bool glfw_window::should_close() const
{
    return glfwWindowShouldClose(window_) != 0;
}

void glfw_window::poll_events()
{
    glfwPollEvents();
}

void glfw_window::wait_events()
{
    glfwWaitEvents();
}

void glfw_window::swap_buffers()
{
    glfwSwapBuffers(window_);
}

void glfw_window::set_swap_interval(int interval)
{
    glfwSwapInterval(interval);
}

std::vector<const char*> glfw_window::vulkan_instance_extensions() const
{
    uint32_t count = 0;
    const char** names = glfwGetRequiredInstanceExtensions(&count);
    if (names == nullptr) {
        throw std::runtime_error("GLFW: Vulkan is not supported on this system");
    }
    const std::span<const char*> extensions(names, count);
    return {extensions.begin(), extensions.end()};
}

uint64_t glfw_window::create_vulkan_surface([[maybe_unused]] void* vk_instance) const
{
#ifdef SPH_HAS_VULKAN
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    if (glfwCreateWindowSurface(static_cast<VkInstance>(vk_instance), window_, nullptr, &surface) !=
        VK_SUCCESS) {
        return 0;
    }
    return std::bit_cast<uint64_t>(surface);
#else
    return 0;
#endif
}

void glfw_window::key_callback(
    GLFWwindow* window, int key, int /*scancode*/, int action, int /*mods*/)
{
    auto* self = static_cast<glfw_window*>(glfwGetWindowUserPointer(window));
    if ((self->listener_ == nullptr) || action == GLFW_RELEASE) {
        return;
    }
    const bool repeat = action == GLFW_REPEAT;
    auto emit = [&](input_action a) { self->listener_->on_action(a); };
    switch (key) {
        // continuous (auto-repeat allowed)
        case GLFW_KEY_LEFT:
        case GLFW_KEY_A:
            emit(input_action::rotate_left);
            return;
        case GLFW_KEY_RIGHT:
        case GLFW_KEY_D:
            emit(input_action::rotate_right);
            return;
        case GLFW_KEY_UP:
        case GLFW_KEY_W:
            emit(input_action::rotate_up);
            return;
        case GLFW_KEY_DOWN:
        case GLFW_KEY_S:
            emit(input_action::rotate_down);
            return;
        case GLFW_KEY_EQUAL:
        case GLFW_KEY_KP_ADD:
        case GLFW_KEY_E:
            emit(input_action::zoom_in);
            return;
        case GLFW_KEY_MINUS:
        case GLFW_KEY_KP_SUBTRACT:
        case GLFW_KEY_Q:
            emit(input_action::zoom_out);
            return;
        case GLFW_KEY_PERIOD:
            emit(input_action::single_step);
            return;
        default:
            break;
    }
    if (repeat) {
        return;
    }
    switch (key) {
        case GLFW_KEY_ESCAPE:
            emit(input_action::quit);
            break;
        case GLFW_KEY_SPACE:
            emit(input_action::toggle_pause);
            break;
        case GLFW_KEY_R:
            emit(input_action::reset_scene);
            break;
        case GLFW_KEY_TAB:
            emit(input_action::next_scene);
            break;
        case GLFW_KEY_1:
            emit(input_action::scene_1);
            break;
        case GLFW_KEY_2:
            emit(input_action::scene_2);
            break;
        case GLFW_KEY_3:
            emit(input_action::scene_3);
            break;
        case GLFW_KEY_G:
            emit(input_action::toggle_neighbor_search);
            break;
        case GLFW_KEY_RIGHT_BRACKET:
            emit(input_action::more_substeps);
            break;
        case GLFW_KEY_LEFT_BRACKET:
            emit(input_action::fewer_substeps);
            break;
        case GLFW_KEY_C:
            emit(input_action::reset_camera);
            break;
        case GLFW_KEY_F12:
        case GLFW_KEY_P:
            emit(input_action::screenshot);
            break;
        default:
            break;
    }
}

void glfw_window::mouse_button_callback(GLFWwindow* window, int button, int action, int /*mods*/)
{
    auto* self = static_cast<glfw_window*>(glfwGetWindowUserPointer(window));
    if (action == GLFW_PRESS && self->drag_button_ < 0) {
        self->drag_button_ = button;
        glfwGetCursorPos(window, &self->last_x_, &self->last_y_);
    }
    else if (action == GLFW_RELEASE && button == self->drag_button_) {
        self->drag_button_ = -1;
    }
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): signature fixed by GLFW
void glfw_window::cursor_position_callback(GLFWwindow* window, double x, double y)
{
    auto* self = static_cast<glfw_window*>(glfwGetWindowUserPointer(window));
    if (self->drag_button_ < 0 || (self->listener_ == nullptr)) {
        return;
    }
    const auto dx = static_cast<float>(x - self->last_x_);
    const auto dy = static_cast<float>(y - self->last_y_);
    self->last_x_ = x;
    self->last_y_ = y;
    if (self->drag_button_ == GLFW_MOUSE_BUTTON_LEFT) {
        self->listener_->on_rotate_drag({dx, dy});
    }
    else {
        self->listener_->on_pan_drag({dx, dy});
    }
}

void glfw_window::scroll_callback(GLFWwindow* window, double /*dx*/, double dy)
{
    auto* self = static_cast<glfw_window*>(glfwGetWindowUserPointer(window));
    if (self->listener_ != nullptr) {
        self->listener_->on_zoom(static_cast<float>(std::pow(k_scroll_zoom_base, dy)));
    }
}

} // namespace sph
