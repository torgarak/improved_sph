// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#ifndef SPH_PLATFORM_GLFW_WINDOW_HPP
#define SPH_PLATFORM_GLFW_WINDOW_HPP

#include "platform/window.hpp"

struct GLFWwindow;

namespace sph {

class glfw_window final : public platform_window {
public:
    // Creates a window with an OpenGL 4.3 core context or with no client API (Vulkan).
    glfw_window(graphics_api api, int width, int height, bool visible = true);
    ~glfw_window() override;
    glfw_window(const glfw_window&) = delete;
    glfw_window& operator=(const glfw_window&) = delete;
    glfw_window(glfw_window&&) = delete;
    glfw_window& operator=(glfw_window&&) = delete;

    [[nodiscard]] graphics_api api() const override { return api_; }
    void framebuffer_size(int& width, int& height) const override;
    void set_title(const std::string& title) override;
    [[nodiscard]] bool should_close() const override;
    void poll_events() override;
    void wait_events() override;
    void set_input_listener(input_listener* listener) override { listener_ = listener; }

    void swap_buffers() override;
    void set_swap_interval(int interval) override;

    [[nodiscard]] std::vector<const char*> vulkan_instance_extensions() const override;
    uint64_t create_vulkan_surface(void* vk_instance) const override;

private:
    static void key_callback(GLFWwindow* window, int key, int scancode, int action, int mods);
    static void mouse_button_callback(GLFWwindow* window, int button, int action, int mods);
    static void cursor_position_callback(GLFWwindow* window, double x, double y);
    static void scroll_callback(GLFWwindow* window, double dx, double dy);

    graphics_api api_;
    GLFWwindow* window_ = nullptr;
    input_listener* listener_ = nullptr;
    int drag_button_ = -1;
    double last_x_ = 0.0;
    double last_y_ = 0.0;
};

} // namespace sph

#endif // SPH_PLATFORM_GLFW_WINDOW_HPP
