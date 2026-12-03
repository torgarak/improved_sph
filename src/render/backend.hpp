// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#ifndef SPH_RENDER_BACKEND_HPP
#define SPH_RENDER_BACKEND_HPP

#include "core/image.hpp"
#include "core/simulation.hpp"
#include "platform/window.hpp"

#include <glm/glm.hpp>
#include <memory>
#include <string>
#include <vector>

namespace sph {

struct backend_options {
    bool vsync = true;
    bool debug = false;    // Vulkan validation layer / GL debug output
    int device_index = -1; // Vulkan physical device override (-1 = prefer discrete)
};

// Binding points shared with the shaders (see shaders/common.glsl) and by both backends.
namespace binding {
constexpr uint32_t sim_params = 0; // uniform block, all compute shaders
constexpr uint32_t particles = 1;  // storage buffer
constexpr uint32_t sorted = 2;     // storage buffer
constexpr uint32_t grid = 3;       // storage buffer
constexpr uint32_t bins = 4;       // storage buffer
constexpr uint32_t compute_count = 5;
constexpr uint32_t gl_scan_params =
    1; // OpenGL uniform block of the scan passes (Vulkan: push constants)
constexpr uint32_t frame_params = 2; // uniform block in particle.vert / box.vert
} // namespace binding

// Draw parameters
constexpr uint32_t k_quad_vertex_count = 4; // triangle strip per particle (particle.vert)
constexpr uint32_t k_box_vertex_count = 24; // 12 container edges as a line list (box.vert)
constexpr glm::vec4 k_clear_color{0.07F, 0.08F, 0.10F, 1.0F};
constexpr double k_milliseconds_per_nanosecond = 1e-6;

constexpr float k_default_fov_y = 0.8F;
constexpr float k_default_z_near = 0.01F;
constexpr float k_default_z_far = 100.0F;
constexpr float k_default_sphere_radius = 0.005F;

struct frame_input {
    glm::mat4 view{1.0F};
    float fov_y = k_default_fov_y;
    float z_near = k_default_z_near;
    float z_far = k_default_z_far;
    uint32_t substeps = 0; // simulation steps to run before drawing (0 = paused)
    neighbor_search search = neighbor_search::uniform_grid;
    float sphere_radius = k_default_sphere_radius;
    float color_speed_scale = 1.0F; // 1 / speed shown with the brightest colour
    bool capture = false; // read the rendered image back (see graphics_backend::take_capture)
};

// GPU work of one frame (simulation part only), or a negative value when the
// backend cannot measure it.
struct gpu_timing {
    double simulation_ms = -1.0;
    uint32_t steps = 0;
};

// One graphics API. All backends run the same shaders (see shader_library.hpp)
// with the same buffer layout, so they produce the same simulation.
class graphics_backend {
public:
    virtual ~graphics_backend() = default;

    [[nodiscard]] virtual graphics_api api() const = 0;
    [[nodiscard]] virtual std::string device_name() const = 0;

    // (Re)creates particle and grid buffers for a scene. Waits for the GPU.
    virtual void load_simulation(const simulation_setup& setup) = 0;

    // Runs `input.substeps` simulation steps, draws and presents.
    virtual void render_frame(const frame_input& input) = 0;

    // Runs simulation steps without drawing and waits for completion.
    virtual void simulate(uint32_t steps, neighbor_search search) = 0;

    // Read back the particle buffer (positions after the last step, in sorted
    // order) and the sorted buffer (positions before the last integration, with
    // the density in velocity.w). Wait for the GPU; for validation and tests.
    [[nodiscard]] virtual std::vector<particle> read_particles() = 0;
    [[nodiscard]] virtual std::vector<particle> read_sorted_particles() = 0;
    [[nodiscard]] virtual std::vector<uint32_t> read_grid() = 0;

    // The image of the last frame rendered with frame_input::capture, then cleared.
    virtual rgba_image take_capture() = 0;

    // Timing of the most recent frame whose GPU results are available.
    [[nodiscard]] virtual gpu_timing last_gpu_timing() const = 0;

    virtual void wait_idle() = 0;
};

std::unique_ptr<graphics_backend> create_backend(platform_window& window,
                                                 const backend_options& options);

// Projection for the backend's clip space conventions.
//   OpenGL : y up, depth -1..1
//   Vulkan : y down, depth 0..1
glm::mat4 projection_matrix(graphics_api api, float fov_y, float aspect, float z_near, float z_far);

// std140 mirror of the FrameParams block in particle.vert / box.vert.
struct frame_params_gpu {
    glm::mat4 view;
    glm::mat4 projection;
    glm::vec4 box_size;
    glm::vec4 style; // x: sphere radius, y: colour speed scale
};
static_assert(sizeof(frame_params_gpu) == 2 * (sizeof(glm::mat4) + sizeof(glm::vec4)));

// `viewport` is the image size as the user sees it. `quarter_turns` is the
// clockwise pre-rotation the swapchain expects (Vulkan on Android, 0 elsewhere);
// the scene is rotated in clip space so the compositor does not have to.
frame_params_gpu make_frame_params(graphics_api api,
                                   const frame_input& input,
                                   const glm::vec3& box_size,
                                   glm::ivec2 viewport,
                                   int quarter_turns);

} // namespace sph

#endif // SPH_RENDER_BACKEND_HPP
