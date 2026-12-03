// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#include "core/camera.hpp"

#include <algorithm>
#include <cmath>
#include <glm/ext/matrix_float4x4.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <glm/ext/vector_float3.hpp>
#include <glm/geometric.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/trigonometric.hpp>

namespace sph {

namespace {

constexpr float k_max_pitch = glm::radians(89.0F);
// Initial three-quarter view.
constexpr float k_initial_yaw = glm::radians(-35.0F);
constexpr float k_initial_pitch = glm::radians(25.0F);
// Distance so the box's bounding sphere fills the view with this margin.
constexpr float k_frame_margin = 1.15F;
constexpr float k_min_distance_per_radius = 0.02F;
constexpr float k_max_distance_per_radius = 20.0F;
constexpr glm::vec3 k_world_up{0.0F, 1.0F, 0.0F};

} // namespace

void orbit_camera::frame_box(const glm::vec3& box_size, float aspect)
{
    target_ = box_size / 2.0F;
    yaw_ = k_initial_yaw;
    pitch_ = k_initial_pitch;
    const float radius = glm::length(box_size) / 2.0F;
    // Portrait viewports (phones) are limited by the horizontal field of view.
    const float half_fov_y = fov_y_ / 2.0F;
    const float half_fov = std::min(half_fov_y, std::atan(aspect * std::tan(half_fov_y)));
    distance_ = k_frame_margin * radius / std::sin(half_fov);
    min_distance_ = k_min_distance_per_radius * radius;
    max_distance_ = k_max_distance_per_radius * radius;
}

void orbit_camera::orbit(float yaw_radians)
{
    yaw_ = std::remainder(yaw_ + yaw_radians, glm::two_pi<float>());
}

void orbit_camera::tilt(float pitch_radians)
{
    pitch_ = std::clamp(pitch_ + pitch_radians, -k_max_pitch, k_max_pitch);
}

void orbit_camera::zoom(float factor)
{
    distance_ = std::clamp(distance_ * factor, min_distance_, max_distance_);
}

void orbit_camera::pan(float dx, float dy)
{
    const glm::vec3 forward = glm::normalize(target_ - eye());
    const glm::vec3 right = glm::normalize(glm::cross(forward, k_world_up));
    const glm::vec3 up = glm::cross(right, forward);
    const float view_height = 2.0F * distance_ * std::tan(fov_y_ / 2.0F);
    target_ += (right * dx + up * dy) * view_height;
}

glm::vec3 orbit_camera::eye() const
{
    const glm::vec3 offset(
        std::cos(pitch_) * std::sin(yaw_), std::sin(pitch_), std::cos(pitch_) * std::cos(yaw_));
    return target_ + distance_ * offset;
}

glm::mat4 orbit_camera::view() const
{
    return glm::lookAtRH(eye(), target_, k_world_up);
}

} // namespace sph
