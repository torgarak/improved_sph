// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#ifndef SPH_APP_OPTIONS_HPP
#define SPH_APP_OPTIONS_HPP

#include "core/simulation.hpp"
#include "core/validation.hpp"
#include "platform/window.hpp"
#include "render/backend.hpp"

#include <cstdint>
#include <string>

namespace sph {

constexpr uint32_t k_default_substeps = 4;
constexpr int k_default_window_width = 1280;
constexpr int k_default_window_height = 800;

constexpr graphics_api default_api()
{
#ifdef SPH_HAS_VULKAN
    return graphics_api::vulkan;
#else
    return graphics_api::opengl;
#endif
}

struct app_options {
    graphics_api api = default_api();
    bool api_explicit = false;
    sim_settings sim;
    neighbor_search search = neighbor_search::uniform_grid;
    uint32_t substeps = k_default_substeps;
    backend_options backend;
    int width = k_default_window_width;
    int height = k_default_window_height;

    bool validate = false;
    validation_options validation;

    uint32_t benchmark_frames = 0; // > 0: exit after this many frames and print averages
    std::string screenshot_path;   // save the last benchmark frame as PNG
    bool help = false;
};

// Throws std::invalid_argument on malformed input.
[[nodiscard]] app_options parse_options(int argc, char** argv);
[[nodiscard]] std::string usage();

} // namespace sph

#endif // SPH_APP_OPTIONS_HPP
