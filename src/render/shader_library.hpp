// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#ifndef SPH_RENDER_SHADER_LIBRARY_HPP
#define SPH_RENDER_SHADER_LIBRARY_HPP

#include <cstdint>
#include <span>
#include <string_view>

namespace sph {

enum class shader_id : std::uint8_t {
    count,
    scan_blocks,
    scan_add,
    scatter,
    density,
    force_integrate,
    particle_vert,
    particle_frag,
    box_vert,
    box_frag,
};

// GLSL source with #include resolved and without a #version line; the OpenGL
// backend prepends "#version 430 core" or "#version 310 es" plus #defines.
[[nodiscard]] std::string_view glsl_source(shader_id id);

// Shaders that read neighbours have a BRUTE_FORCE variant.
[[nodiscard]] bool has_brute_force_variant(shader_id id);

#ifdef SPH_HAS_VULKAN
// Precompiled SPIR-V words (Vulkan 1.1 target environment).
[[nodiscard]] std::span<const std::uint32_t> spirv_code(shader_id id, bool brute_force);
#endif

} // namespace sph

#endif // SPH_RENDER_SHADER_LIBRARY_HPP
