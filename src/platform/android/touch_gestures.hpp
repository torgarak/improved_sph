// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#ifndef SPH_PLATFORM_ANDROID_TOUCH_GESTURES_HPP
#define SPH_PLATFORM_ANDROID_TOUCH_GESTURES_HPP

#include "platform/window.hpp"

#include <cstddef>
#include <cstdint>
#include <glm/ext/vector_float2.hpp>
#include <span>
#include <vector>

namespace sph {

struct touch_point {
    int32_t id = 0;
    glm::vec2 position{0.0F}; // pixels
};

// Turns touch pointers into the input_listener intents the desktop gets from
// the mouse and keyboard:
//   one-finger drag  orbit             double tap        reset camera
//   two-finger drag  pan               two-finger tap    pause / resume
//   pinch            zoom              three-finger tap  next scene
//                                      four-finger tap   grid / brute-force search
// Platform independent: the Android entry point feeds it from AInputEvent.
class touch_gestures {
public:
    // Movement below `tap_slop_pixels` still counts as a tap.
    explicit touch_gestures(float tap_slop_pixels) : tap_slop_(tap_slop_pixels) {}

    void set_listener(input_listener* listener) { listener_ = listener; }

    // A pointer went down or up. `pointers` are the ones still on the screen.
    void on_pointers_changed(std::span<const touch_point> pointers, double time_seconds);
    void on_move(std::span<const touch_point> pointers);
    void on_cancel();

private:
    [[nodiscard]] bool same_pointers(std::span<const touch_point> pointers) const;
    void finish_gesture(double time_seconds);

    input_listener* listener_ = nullptr;
    float tap_slop_;
    std::vector<touch_point> previous_;

    bool active_ = false;
    double start_time_ = 0.0;
    std::size_t max_pointers_ = 0;
    float travel_ = 0.0F; // accumulated movement of the gesture, pixels
    double last_tap_time_ = -1.0;
};

} // namespace sph

#endif // SPH_PLATFORM_ANDROID_TOUCH_GESTURES_HPP
