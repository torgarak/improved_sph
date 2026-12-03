// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#ifndef SPH_PLATFORM_WINDOW_HPP
#define SPH_PLATFORM_WINDOW_HPP

#include <cstdint>
#include <glm/ext/vector_float2.hpp>
#include <string>
#include <vector>

namespace sph {

enum class graphics_api : std::uint8_t {
    vulkan,
    opengl,
};

[[nodiscard]] constexpr const char* to_string(graphics_api api)
{
#ifdef __ANDROID__
    return api == graphics_api::vulkan ? "Vulkan" : "OpenGL ES";
#else
    return api == graphics_api::vulkan ? "Vulkan" : "OpenGL";
#endif
}

// Platform-neutral input, already translated into camera / app intents. The GLFW
// window maps mouse and keyboard to these; an Android front end would map touch
// gestures (drag = rotate, two-finger drag = pan, pinch = zoom) and on-screen buttons.
enum class input_action : std::uint8_t {
    quit,
    toggle_pause,
    single_step,
    reset_scene,
    next_scene,
    scene_1,
    scene_2,
    scene_3,
    toggle_neighbor_search,
    more_substeps,
    fewer_substeps,
    reset_camera,
    rotate_left,
    rotate_right,
    rotate_up,
    rotate_down,
    zoom_in,
    zoom_out,
    screenshot,
};

class input_listener {
public:
    virtual ~input_listener() = default;
    virtual void on_action(input_action action) = 0;
    // Pixel deltas of a rotate drag.
    virtual void on_rotate_drag(glm::vec2 delta_pixels) = 0;
    // Pixel deltas of a pan drag.
    virtual void on_pan_drag(glm::vec2 delta_pixels) = 0;
    // factor < 1 zooms in.
    virtual void on_zoom(float factor) = 0;
};

// What the graphics backends need from the platform. Vulkan handles are passed
// as opaque integers/pointers so this header does not depend on any graphics API.
class platform_window {
public:
    virtual ~platform_window() = default;

    [[nodiscard]] virtual graphics_api api() const = 0;
    virtual void framebuffer_size(int& width, int& height) const = 0;
    virtual void set_title(const std::string& title) = 0;
    [[nodiscard]] virtual bool should_close() const = 0;
    virtual void poll_events() = 0;
    // Blocks until an event arrives (used while minimised).
    virtual void wait_events() = 0;
    virtual void set_input_listener(input_listener* listener) = 0;

    // OpenGL / OpenGL ES
    virtual void swap_buffers() {}
    virtual void set_swap_interval(int /*interval*/) {}

    // Vulkan
    [[nodiscard]] virtual std::vector<const char*> vulkan_instance_extensions() const { return {}; }
    // Returns a VkSurfaceKHR for the given VkInstance, or 0 on failure.
    virtual uint64_t create_vulkan_surface(void* /*vk_instance*/) const { return 0; }
};

} // namespace sph

#endif // SPH_PLATFORM_WINDOW_HPP
