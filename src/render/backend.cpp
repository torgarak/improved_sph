// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#include "render/backend.hpp"

#include "platform/window.hpp"

#include <glm/ext/matrix_clip_space.hpp>
#include <glm/ext/matrix_float4x4.hpp>
#include <glm/ext/matrix_transform.hpp>
#include <glm/ext/vector_float3.hpp>
#include <glm/ext/vector_int2.hpp>
#include <glm/gtc/constants.hpp>
#include <memory>

#ifdef SPH_HAS_OPENGL
#include "render/gl/gl_backend.hpp"
#endif
#ifdef SPH_HAS_VULKAN
#include "render/vk/vk_backend.hpp"
#endif

#include <stdexcept>

namespace sph {

std::unique_ptr<graphics_backend> create_backend(platform_window& window,
                                                 const backend_options& options)
{
    switch (window.api()) {
        case graphics_api::vulkan:
#ifdef SPH_HAS_VULKAN
            return std::make_unique<vulkan_backend>(window, options);
#else
            throw std::runtime_error("this build has no Vulkan backend");
#endif
        case graphics_api::opengl:
#ifdef SPH_HAS_OPENGL
            return std::make_unique<gl_backend>(window, options);
#else
            throw std::runtime_error("this build has no OpenGL backend");
#endif
    }
    throw std::runtime_error("unknown graphics API");
}

glm::mat4 projection_matrix(graphics_api api, float fov_y, float aspect, float z_near, float z_far)
{
    if (api == graphics_api::vulkan) {
        // Vulkan clip space y points down.
        const glm::mat4 flip_y = glm::scale(glm::mat4(1.0F), glm::vec3(1.0F, -1.0F, 1.0F));
        return flip_y * glm::perspectiveRH_ZO(fov_y, aspect, z_near, z_far);
    }
    return glm::perspectiveRH_NO(fov_y, aspect, z_near, z_far);
}

frame_params_gpu make_frame_params(graphics_api api,
                                   const frame_input& input,
                                   const glm::vec3& box_size,
                                   glm::ivec2 viewport,
                                   int quarter_turns)
{
    const float aspect =
        viewport.y > 0 ? static_cast<float>(viewport.x) / static_cast<float>(viewport.y) : 1.0F;
    frame_params_gpu params{};
    params.view = input.view;
    params.projection = projection_matrix(api, input.fov_y, aspect, input.z_near, input.z_far);
    if (quarter_turns != 0) {
        // Clockwise on screen: Vulkan clip space has y pointing down.
        const float angle = glm::half_pi<float>() * static_cast<float>(quarter_turns);
        params.projection =
            glm::rotate(glm::mat4(1.0F), angle, glm::vec3(0.0F, 0.0F, 1.0F)) * params.projection;
    }
    params.box_size = glm::vec4(box_size, 0.0F);
    params.style = glm::vec4(input.sphere_radius, input.color_speed_scale, 0.0F, 0.0F);
    return params;
}

} // namespace sph
