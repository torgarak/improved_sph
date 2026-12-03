// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#include "core/simulation.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <glm/common.hpp>
#include <glm/ext/vector_double3.hpp>
#include <glm/ext/vector_float3.hpp>
#include <glm/ext/vector_uint3.hpp>
#include <glm/geometric.hpp>
#include <numbers>
#include <span>
#include <stdexcept>
#include <vector>

namespace sph {

const char* to_string(scene_id scene)
{
    switch (scene) {
        case scene_id::drop_cube:
            return "drop cube";
        case scene_id::dam_break:
            return "dam break";
        case scene_id::double_dam_break:
            return "double dam break";
    }
    return "?";
}

const char* to_string(neighbor_search search)
{
    return search == neighbor_search::uniform_grid ? "uniform grid" : "brute force";
}

namespace {

struct fluid_block {
    glm::vec3 min;
    glm::vec3 max;
};

glm::vec3 extent(const fluid_block& block)
{
    return block.max - block.min;
}

float volume(const fluid_block& block)
{
    const glm::vec3 e = extent(block);
    return e.x * e.y * e.z;
}

constexpr glm::vec3 k_box_size{1.2F, 1.0F, 0.6F};
constexpr uint32_t k_max_cells = 1U << 24U;
constexpr uint32_t k_min_particles = 64;

// Scene layouts (container is [0, k_box_size]).
constexpr std::array k_drop_cube_blocks = {
    fluid_block{.min = {0.4F, 0.45F, 0.1F}, .max = {0.8F, 0.85F, 0.5F}}};
constexpr std::array k_dam_break_blocks = {
    fluid_block{.min = {0.0F, 0.0F, 0.0F}, .max = {0.45F, 0.8F, 0.6F}}};
constexpr std::array k_double_dam_break_blocks = {
    fluid_block{.min = {0.0F, 0.0F, 0.0F}, .max = {0.35F, 0.7F, 0.3F}},
    fluid_block{.min = {0.85F, 0.0F, 0.3F}, .max = {1.2F, 0.7F, 0.6F}}};

// Lattice placement
constexpr float k_lattice_tolerance = 1e-4F; // absorbs rounding in extent / spacing
constexpr float k_cell_centre = 0.5F;        // particles sit at the centre of lattice cells
constexpr float k_jitter_fraction = 0.02F;   // of the spacing, to break the lattice symmetry

// lowbias32 integer hash (C. Wellons)
constexpr uint32_t k_hash_shift_a = 16;
constexpr uint32_t k_hash_shift_b = 15;
constexpr uint32_t k_hash_multiplier_a = 0x7FEB352DU;
constexpr uint32_t k_hash_multiplier_b = 0x846CA68BU;
constexpr uint32_t k_hash_unit_bits = 24;

// SPH kernel normalisation (Mueller et al. 2003)
constexpr double k_poly6_normalisation = 315.0 / 64.0; // W_poly6 = 315 / (64 pi h^9) (h^2 - r^2)^3
constexpr double k_spiky_normalisation = 45.0; // grad W_spiky, lap W_viscosity: 45 / (pi h^6)

// Time step limits
constexpr double k_cfl_number = 0.4;
constexpr double k_body_force_factor = 0.25;
constexpr double k_viscous_factor = 0.125;
// mu = alpha rho0 c h / 10 (Monaghan's artificial viscosity scaling)
constexpr double k_viscosity_divisor = 10.0;

std::span<const fluid_block> scene_blocks(scene_id scene)
{
    switch (scene) {
        case scene_id::drop_cube:
            return k_drop_cube_blocks;
        case scene_id::dam_break:
            return k_dam_break_blocks;
        case scene_id::double_dam_break:
            return k_double_dam_break_blocks;
    }
    throw std::invalid_argument("unknown scene");
}

// Deterministic value in [0, 1).
float hash_unit(uint32_t x)
{
    x ^= x >> k_hash_shift_a;
    x *= k_hash_multiplier_a;
    x ^= x >> k_hash_shift_b;
    x *= k_hash_multiplier_b;
    x ^= x >> k_hash_shift_a;
    constexpr uint32_t mask = (1U << k_hash_unit_bits) - 1U;
    constexpr auto scale = static_cast<float>(1U << k_hash_unit_bits);
    return static_cast<float>(x & mask) / scale;
}

// Small deterministic offset in [-k_jitter_fraction / 2, k_jitter_fraction / 2) per axis.
glm::vec3 lattice_jitter(uint32_t serial)
{
    const uint32_t seed = serial * 3;
    const glm::vec3 unit(hash_unit(seed), hash_unit(seed + 1), hash_unit(seed + 2));
    return k_jitter_fraction * (unit - k_cell_centre);
}

double cube(double x)
{
    return x * x * x;
}

// Sum of (h^2 - r^2)^3 over a cubic lattice for r < h, including the centre.
double poly6_unnormalised_lattice_sum(double spacing, double h)
{
    const double h2 = h * h;
    const int reach = static_cast<int>(std::ceil(h / spacing));
    double sum = 0.0;
    for (int z = -reach; z <= reach; ++z) {
        for (int y = -reach; y <= reach; ++y) {
            for (int x = -reach; x <= reach; ++x) {
                const double r2 = spacing * spacing * ((x * x) + (y * y) + (z * z));
                if (r2 < h2) {
                    sum += cube(h2 - r2);
                }
            }
        }
    }
    return sum;
}

void fill_lattice(simulation_setup& setup, std::span<const fluid_block> blocks, float spacing)
{
    uint32_t serial = 0;
    for (const fluid_block& block : blocks) {
        const glm::vec3 size = extent(block);
        const glm::uvec3 count =
            glm::max(glm::uvec3(glm::floor(size / spacing + k_lattice_tolerance)), glm::uvec3(1));
        const glm::vec3 margin = (size - glm::vec3(count) * spacing) / 2.0F;
        for (uint32_t z = 0; z < count.z; ++z) {
            for (uint32_t y = 0; y < count.y; ++y) {
                for (uint32_t x = 0; x < count.x; ++x) {
                    const glm::vec3 cell = glm::vec3(x, y, z) + k_cell_centre;
                    glm::vec3 p = block.min + margin + (cell + lattice_jitter(serial)) * spacing;
                    p = glm::clamp(p, glm::vec3(0.0F), setup.box_size);
                    setup.particles.push_back(
                        {.position = glm::vec4(p, 1.0F), .velocity = glm::vec4(0.0F)});
                    ++serial;
                }
            }
        }
    }
    setup.particle_count = static_cast<uint32_t>(setup.particles.size());
}

// Where the cell counters and the cell start table live in the grid buffer.
struct grid_layout {
    uint32_t cells = 0;
    uint32_t count_offset = 0;
    uint32_t start_offset = 0;
};

// Multi-level exclusive scan of the cell counters into the cell start table.
// Returns the total grid buffer size in uints.
uint32_t plan_scan(simulation_setup& setup, const grid_layout& layout)
{
    const uint32_t cells = layout.cells;
    const uint32_t count_offset = layout.count_offset;
    const uint32_t start_offset = layout.start_offset;
    struct scan_level {
        uint32_t n;
        uint32_t dst;
        uint32_t sums;
        uint32_t groups;
    };
    std::vector<scan_level> levels;
    uint32_t next_free = start_offset + cells + 1;
    uint32_t n = cells;
    uint32_t src = count_offset;
    uint32_t dst = start_offset;
    while (true) {
        const uint32_t groups = group_count(n, k_scan_block_size);
        const uint32_t sums = next_free;
        next_free += groups;
        scan_pass pass{.kind = scan_pass_kind::blocks, .group_count = groups, .params = {}};
        pass.params.scan = glm::uvec4(n, src, dst, sums);
        pass.params.flags = glm::uvec4(levels.empty() ? 1U : 0U, 0U, 0U, 0U);
        setup.scan_passes.push_back(pass);
        levels.push_back({.n = n, .dst = dst, .sums = sums, .groups = groups});
        if (groups == 1) {
            break;
        }
        n = groups;
        src = sums;
        dst = sums;
    }
    // Propagate block offsets back down, top level first.
    for (std::size_t level = levels.size() - 1; level-- > 0;) {
        const scan_level& current = levels.at(level);
        scan_pass pass{.kind = scan_pass_kind::add, .group_count = current.groups, .params = {}};
        pass.params.scan = glm::uvec4(current.n, 0U, current.dst, current.sums);
        setup.scan_passes.push_back(pass);
    }
    return next_free;
}

} // namespace

simulation_setup build_simulation(const sim_settings& settings)
{
    if (settings.target_particles < k_min_particles) {
        throw std::invalid_argument("at least 64 particles are required");
    }

    simulation_setup setup;
    setup.box_size = k_box_size;
    const std::span<const fluid_block> blocks = scene_blocks(settings.scene);

    // Particle spacing from the requested count: the fluid volume is shared
    // equally, d = cbrt(V / N). The smoothing length is h = 2d (= 4 particle
    // radii, as in the thesis), which gives ~30 neighbours in 3D.
    double fluid_volume = 0.0;
    float fluid_height = 0.0F;
    for (const fluid_block& block : blocks) {
        fluid_volume += volume(block);
        fluid_height = std::max(fluid_height, block.max.y);
    }
    const double spacing = std::cbrt(fluid_volume / settings.target_particles);
    const double h = 2.0 * spacing;
    setup.particle_spacing = static_cast<float>(spacing);
    setup.smoothing_length = static_cast<float>(h);
    fill_lattice(setup, blocks, setup.particle_spacing);

    // Mass calibrated so that the initial lattice sits exactly at rest density.
    const double pi = std::numbers::pi;
    const double h6 = cube(h) * cube(h);
    const double poly6 = k_poly6_normalisation / (pi * h6 * cube(h));
    const double spiky_viscosity = k_spiky_normalisation / (pi * h6);
    const double rho0 = settings.rest_density;
    const double mass = rho0 / (poly6 * poly6_unnormalised_lattice_sum(spacing, h));
    setup.mass = static_cast<float>(mass);

    // Weakly compressible SPH: the speed of sound c is chosen ~7x the largest
    // expected flow speed (free fall from the top of the fluid), which keeps the
    // density variation around 1-2 %. The equation of state p = k (rho - rho0)
    // gives c^2 = k.
    const double g = glm::length(settings.gravity);
    const double max_speed = std::sqrt(2.0 * g * fluid_height);
    const double sound_speed = settings.sound_speed_factor * max_speed;
    const double stiffness = sound_speed * sound_speed;
    setup.stiffness = static_cast<float>(stiffness);
    setup.expected_max_speed = static_cast<float>(max_speed);

    // Time step: CFL, body force and viscous diffusion limits.
    double dt = k_cfl_number * h / (sound_speed + max_speed);
    if (g > 0.0) {
        dt = std::min(dt, k_body_force_factor * std::sqrt(h / g));
    }
    const double mu = settings.viscosity * rho0 * sound_speed * h / k_viscosity_divisor;
    setup.viscosity_mu = static_cast<float>(mu);
    if (mu > 0.0) {
        dt = std::min(dt, k_viscous_factor * h * h * rho0 / mu);
    }
    setup.time_step = static_cast<float>(dt);

    // Uniform grid with cells of at least h on every axis.
    glm::uvec3 grid_dim =
        glm::max(glm::uvec3(glm::floor(setup.box_size / static_cast<float>(h))), glm::uvec3(1));
    while (static_cast<uint64_t>(grid_dim.x) * grid_dim.y * grid_dim.z > k_max_cells) {
        grid_dim = glm::max(grid_dim / 2U, glm::uvec3(1));
    }
    const uint32_t cells = grid_dim.x * grid_dim.y * grid_dim.z;
    setup.cell_count = cells;

    const uint32_t count_offset = 0;
    const uint32_t start_offset = cells;
    setup.grid_init.assign(
        plan_scan(setup,
                  {.cells = cells, .count_offset = count_offset, .start_offset = start_offset}),
        0U);
    setup.grid_init.at(start_offset + cells) = setup.particle_count;

    sim_params_gpu& p = setup.params;
    p.box_size = glm::vec4(setup.box_size, 0.0F);
    p.gravity_dt = glm::vec4(settings.gravity, static_cast<float>(dt));
    p.kernel = glm::vec4(static_cast<float>(h),
                         static_cast<float>(h * h),
                         static_cast<float>(mass * poly6),
                         static_cast<float>(mass * spiky_viscosity));
    p.material = glm::vec4(static_cast<float>(mass),
                           static_cast<float>(rho0),
                           static_cast<float>(stiffness),
                           static_cast<float>(mu));
    p.grid = glm::vec4(glm::vec3(grid_dim) / setup.box_size, settings.wall_restitution);
    p.grid_dim = glm::uvec4(grid_dim, cells);
    p.counts = glm::uvec4(setup.particle_count, count_offset, start_offset, 0U);
    return setup;
}

float reference_density(const sim_params_gpu& params,
                        const std::vector<particle>& particles,
                        uint32_t index)
{
    const glm::dvec3 xi(particles.at(index).position);
    const double h2 = params.kernel.y;
    double sum = 0.0;
    for (const particle& other : particles) {
        const glm::dvec3 delta = xi - glm::dvec3(other.position);
        const double r2 = glm::dot(delta, delta);
        if (r2 < h2) {
            sum += cube(h2 - r2);
        }
    }
    return static_cast<float>(params.kernel.z * sum);
}

} // namespace sph
