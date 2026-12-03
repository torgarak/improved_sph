// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#include "platform/android/touch_gestures.hpp"

#include "platform/window.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <glm/ext/vector_float2.hpp>
#include <glm/geometric.hpp>
#include <iterator>
#include <span>

namespace sph {

namespace {

constexpr double k_max_tap_seconds = 0.3;
constexpr double k_double_tap_seconds = 0.35;
constexpr std::size_t k_pause_fingers = 2;
constexpr std::size_t k_scene_fingers = 3;
constexpr std::size_t k_search_fingers = 4;

} // namespace

bool touch_gestures::same_pointers(std::span<const touch_point> pointers) const
{
    return std::ranges::equal(pointers, previous_, [](const touch_point& a, const touch_point& b) {
        return a.id == b.id;
    });
}

void touch_gestures::on_pointers_changed(std::span<const touch_point> pointers, double time_seconds)
{
    if (!active_ && !pointers.empty()) {
        active_ = true;
        start_time_ = time_seconds;
        max_pointers_ = 0;
        travel_ = 0.0F;
    }
    max_pointers_ = std::max(max_pointers_, pointers.size());
    // Deltas restart from here, so adding or lifting a finger does not jump the camera.
    previous_.assign(pointers.begin(), pointers.end());
    if (pointers.empty() && active_) {
        active_ = false;
        finish_gesture(time_seconds);
    }
}

void touch_gestures::on_move(std::span<const touch_point> pointers)
{
    if (!same_pointers(pointers) || pointers.empty()) {
        previous_.assign(pointers.begin(), pointers.end());
        return;
    }
    if (pointers.size() == 1) {
        const glm::vec2 delta = pointers.front().position - previous_.front().position;
        travel_ += glm::length(delta);
        if (listener_ != nullptr && travel_ > tap_slop_) {
            listener_->on_rotate_drag(delta);
        }
    }
    else {
        // The first two fingers drive pan (centroid) and zoom (distance).
        const glm::vec2 a = pointers.front().position;
        const glm::vec2 b = std::next(pointers.begin())->position;
        const glm::vec2 previous_a = previous_.at(0).position;
        const glm::vec2 previous_b = previous_.at(1).position;
        const glm::vec2 delta = 0.5F * ((a + b) - (previous_a + previous_b));
        const float distance = glm::distance(a, b);
        const float previous_distance = glm::distance(previous_a, previous_b);
        travel_ += glm::length(delta) + std::abs(distance - previous_distance);
        if (listener_ != nullptr && travel_ > tap_slop_) {
            listener_->on_pan_drag(delta);
            if (distance > 0.0F && previous_distance > 0.0F) {
                listener_->on_zoom(previous_distance / distance);
            }
        }
    }
    previous_.assign(pointers.begin(), pointers.end());
}

void touch_gestures::on_cancel()
{
    active_ = false;
    previous_.clear();
    last_tap_time_ = -1.0;
}

void touch_gestures::finish_gesture(double time_seconds)
{
    const bool tap = time_seconds - start_time_ <= k_max_tap_seconds && travel_ <= tap_slop_;
    if (!tap || listener_ == nullptr) {
        last_tap_time_ = -1.0;
        return;
    }
    switch (max_pointers_) {
        case 1:
            if (last_tap_time_ >= 0.0 && time_seconds - last_tap_time_ <= k_double_tap_seconds) {
                listener_->on_action(input_action::reset_camera);
                last_tap_time_ = -1.0;
            }
            else {
                last_tap_time_ = time_seconds;
            }
            return;
        case k_pause_fingers:
            listener_->on_action(input_action::toggle_pause);
            break;
        case k_scene_fingers:
            listener_->on_action(input_action::next_scene);
            break;
        case k_search_fingers:
            listener_->on_action(input_action::toggle_neighbor_search);
            break;
        default:
            break;
    }
    last_tap_time_ = -1.0;
}

} // namespace sph
