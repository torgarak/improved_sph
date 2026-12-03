// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#ifndef SPH_CORE_CAMERA_HPP
#define SPH_CORE_CAMERA_HPP

#include <glm/glm.hpp>

namespace sph {

// Orbit camera around a target point. Platform-neutral: the desktop maps mouse
// drag / wheel to it, a touch front end would map one-finger drag / pinch.
class orbit_camera {
public:
    // Look at the centre of an axis-aligned box from a three-quarter view, far
    // enough away that it fits a viewport of the given width / height.
    void frame_box(const glm::vec3& box_size, float aspect);

    // Rotate around the vertical axis through the target.
    void orbit(float yaw_radians);
    // Rotate up or down (clamped short of the poles).
    void tilt(float pitch_radians);
    // factor < 1 zooms in, > 1 zooms out
    void zoom(float factor);
    // Pan by a fraction of the view height (dx to the right, dy up).
    void pan(float dx, float dy);

    [[nodiscard]] glm::mat4 view() const;
    [[nodiscard]] glm::vec3 eye() const;

    [[nodiscard]] float fov_y() const { return fov_y_; }
    [[nodiscard]] float near_plane() const { return near_per_distance * distance_; }
    [[nodiscard]] float far_plane() const
    {
        return (far_per_distance * distance_) + far_plane_margin;
    }

private:
    static constexpr float near_per_distance = 0.01F;
    static constexpr float far_per_distance = 100.0F;
    static constexpr float far_plane_margin = 10.0F;
    static constexpr float default_distance = 3.0F;
    static constexpr float default_fov_degrees = 45.0F;

    glm::vec3 target_{0.0F};
    float yaw_ = 0.0F;
    float pitch_ = 0.0F;
    float distance_ = default_distance;
    float min_distance_ = 0.0F;
    float max_distance_ = default_distance;
    float fov_y_ = glm::radians(default_fov_degrees);
};

} // namespace sph

#endif // SPH_CORE_CAMERA_HPP
