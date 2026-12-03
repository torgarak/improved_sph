// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#ifndef SPH_CORE_SIMULATION_HPP
#define SPH_CORE_SIMULATION_HPP

#include <cstddef>
#include <cstdint>
#include <glm/glm.hpp>
#include <vector>

namespace sph {

// Must match WORK_GROUP_SIZE in shaders/common.glsl.
constexpr uint32_t k_work_group_size = 128;
// Elements per invocation in scan_blocks.comp / scan_add.comp.
constexpr uint32_t k_scan_elements_per_invocation = 4;
// Elements scanned by one work group.
constexpr uint32_t k_scan_block_size = k_work_group_size * k_scan_elements_per_invocation;

constexpr uint32_t group_count(uint32_t items, uint32_t group_size = k_work_group_size)
{
    return (items + group_size - 1) / group_size;
}

enum class neighbor_search : std::uint8_t {
    uniform_grid, // counting sort into a uniform grid, 27-cell (9-range) search: O(N)
    brute_force,  // the thesis implementation: every pair, O(N^2)
};

enum class scene_id : std::uint8_t {
    drop_cube = 0,        // thesis test case 1: a block of water dropped into the box
    dam_break = 1,        // thesis test case 2: dam break in a closed channel
    double_dam_break = 2, // two columns collapsing from opposite corners
};
constexpr int k_scene_count = 3;

[[nodiscard]] const char* to_string(scene_id scene);
[[nodiscard]] const char* to_string(neighbor_search search);

struct particle {
    glm::vec4 position; // xyz position [m], w = 1
    glm::vec4 velocity; // xyz velocity [m/s]; w = density in the sorted buffer
};
static_assert(sizeof(particle) == 2 * sizeof(glm::vec4));

// std140 mirror of the sim_params block in shaders/common.glsl. Only vec4/uvec4
// members, so the C++ and GLSL layouts match without manual padding.
struct sim_params_gpu {
    glm::vec4 box_size;   // xyz: container extents [m]
    glm::vec4 gravity_dt; // xyz: gravity [m/s^2], w: time step [s]
    glm::vec4 kernel;     // x: h, y: h^2, z: m * 315 / (64 pi h^9), w: m * 45 / (pi h^6)
    glm::vec4 material;   // x: mass, y: rest density, z: stiffness, w: viscosity
    glm::vec4 grid;       // xyz: cells per metre, w: wall restitution
    glm::uvec4 grid_dim;  // xyz: cells per axis, w: total cells
    glm::uvec4 counts;    // x: particles, y: cell counter offset, z: cell start offset
};
constexpr std::size_t k_sim_params_vec4_count = 7;
static_assert(sizeof(sim_params_gpu) == k_sim_params_vec4_count * sizeof(glm::vec4));

// Push constants (Vulkan) / uniform block at binding 1 (OpenGL) of the scan passes.
struct scan_params_gpu {
    glm::uvec4 scan;  // x: element count, y: src offset, z: dst offset, w: block sums offset
    glm::uvec4 flags; // x: zero the source after reading
};
static_assert(sizeof(scan_params_gpu) == 2 * sizeof(glm::uvec4));

enum class scan_pass_kind : std::uint8_t {
    blocks, // scan_blocks.comp
    add,    // scan_add.comp
};

struct scan_pass {
    scan_pass_kind kind = scan_pass_kind::blocks;
    uint32_t group_count = 0;
    scan_params_gpu params{};
};

// Defaults of sim_settings.
constexpr uint32_t k_default_particles = 60000;
constexpr float k_default_viscosity = 0.08F;
constexpr float k_default_sound_speed_factor = 7.0F;
constexpr float k_default_wall_restitution = 0.3F;
constexpr float k_water_density = 1000.0F;  // [kg/m^3]
constexpr float k_standard_gravity = 9.81F; // [m/s^2]

struct sim_settings {
    scene_id scene = scene_id::dam_break;
    uint32_t target_particles = k_default_particles;
    // Dimensionless viscosity alpha. The Mueller viscosity coefficient is derived
    // as mu = alpha * rho0 * c * h / 10 (Monaghan's artificial viscosity scaling), so
    // the damping of acoustic noise is the same at every particle count.
    float viscosity = k_default_viscosity;
    // c = factor * sqrt(2 g H); stiffness k = c^2
    float sound_speed_factor = k_default_sound_speed_factor;
    float wall_restitution = k_default_wall_restitution;
    float rest_density = k_water_density;
    glm::vec3 gravity{0.0F, -k_standard_gravity, 0.0F};
};

// Everything a backend needs to create its buffers for one scene.
struct simulation_setup {
    sim_params_gpu params{};
    std::vector<particle> particles;
    // Initial contents of the grid buffer:
    //   [cell counters (C)] [cell starts (C + 1)] [scan block sums ...]
    // cell_start[C] = N is written once here and never touched by the GPU.
    std::vector<uint32_t> grid_init;
    // Scan of the cell counters into cell starts, in dispatch order.
    std::vector<scan_pass> scan_passes;

    uint32_t particle_count = 0;
    uint32_t cell_count = 0;
    glm::vec3 box_size{1.0F};
    float particle_spacing = 0.0F;
    float smoothing_length = 0.0F;
    float time_step = 0.0F;
    float mass = 0.0F;
    float stiffness = 0.0F;
    float viscosity_mu = 0.0F;
    float expected_max_speed = 0.0F; // sqrt(2 g H), used for colouring
};

[[nodiscard]] simulation_setup build_simulation(const sim_settings& settings);

// CPU reference of the density pass (brute force, double accumulation), used by
// the validation mode.
[[nodiscard]] float reference_density(const sim_params_gpu& params,
                                      const std::vector<particle>& particles,
                                      uint32_t index);

} // namespace sph

#endif // SPH_CORE_SIMULATION_HPP
