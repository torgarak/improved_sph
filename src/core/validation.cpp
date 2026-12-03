// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#include "core/validation.hpp"

#include "core/simulation.hpp"
#include "platform/window.hpp"
#include "render/backend.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <glm/common.hpp>
#include <glm/ext/vector_float3.hpp>
#include <glm/ext/vector_float4.hpp>
#include <glm/ext/vector_int3.hpp>
#include <glm/geometric.hpp>
#include <glm/vector_relational.hpp>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <ratio>
#include <sstream>
#include <string>
#include <vector>

namespace sph {

namespace {

// Submit in chunks so a long run never exceeds the OS GPU watchdog (TDR, 2 s on Windows).
constexpr uint32_t k_steps_per_submit = 50;
constexpr double k_max_density_relative_error = 1e-4;
// Sanity bounds for the state after the run.
constexpr double k_max_density_ratio = 1.5;
constexpr double k_max_speed_ratio = 20.0;
constexpr int k_report_precision = 3;

constexpr std::size_t k_vec4_words = 4;
constexpr std::size_t k_xyz_words = 3;
// position (4 words) + velocity.xyz (3 words); velocity.w becomes the density.
using key_bits = std::array<uint32_t, k_vec4_words + k_xyz_words>;

// Bit pattern of everything the scatter pass copies unchanged.
key_bits particle_key(const particle& p)
{
    const auto position = std::bit_cast<std::array<uint32_t, k_vec4_words>>(p.position);
    const auto velocity = std::bit_cast<std::array<uint32_t, k_vec4_words>>(p.velocity);
    key_bits key{};
    const auto after_position = std::ranges::copy(position, key.begin()).out;
    std::ranges::copy_n(velocity.begin(), k_xyz_words, after_position);
    return key;
}

uint32_t cpu_cell_index(const sim_params_gpu& params, const glm::vec4& position)
{
    // Same float operations as cell_coord() in shaders/common.glsl.
    const glm::ivec3 dim(params.grid_dim);
    glm::ivec3 c(glm::vec3(position) * glm::vec3(params.grid));
    c = glm::clamp(c, glm::ivec3(0), dim - 1);
    return static_cast<uint32_t>(c.x) +
           (params.grid_dim.x *
            (static_cast<uint32_t>(c.y) + (params.grid_dim.y * static_cast<uint32_t>(c.z))));
}

void report(bool ok, const std::string& what)
{
    std::cout << (ok ? "  [PASS] " : "  [FAIL] ") << what << '\n';
}

// GPU state captured around the last simulation step.
struct step_snapshot {
    std::vector<particle> before; // particle buffer before the step
    std::vector<particle> sorted; // sorted buffer of the step (density in velocity.w)
    std::vector<particle> after;  // particle buffer after the step
    std::vector<uint32_t> grid;
};

bool check_permutation(const step_snapshot& snapshot)
{
    std::vector<key_bits> a;
    std::vector<key_bits> b;
    std::ranges::transform(snapshot.before, std::back_inserter(a), particle_key);
    std::ranges::transform(snapshot.sorted, std::back_inserter(b), particle_key);
    std::ranges::sort(a);
    std::ranges::sort(b);
    const bool ok = a == b;
    report(ok, "sorted buffer is a permutation of the particle buffer");
    return ok;
}

bool check_grid(const simulation_setup& setup, const step_snapshot& snapshot)
{
    const sim_params_gpu& params = setup.params;
    bool ordered = true;
    std::vector<uint32_t> population(setup.cell_count, 0);
    uint32_t previous = 0;
    for (const particle& p : snapshot.sorted) {
        const uint32_t cell = cpu_cell_index(params, p.position);
        ordered &= cell >= previous;
        previous = cell;
        ++population.at(cell);
    }
    report(ordered, "sorted buffer is ordered by grid cell");

    bool starts_ok = true;
    uint32_t running = 0;
    const uint32_t start_base = params.counts.z;
    for (uint32_t c = 0; c < setup.cell_count && starts_ok; ++c) {
        starts_ok &= snapshot.grid.at(start_base + c) == running;
        running += population.at(c);
    }
    starts_ok &= snapshot.grid.at(start_base + setup.cell_count) == setup.particle_count;
    report(starts_ok, "cell start table matches the cell populations (prefix sum)");

    bool counters_cleared = true;
    for (uint32_t c = 0; c < setup.cell_count; ++c) {
        counters_cleared &= snapshot.grid.at(params.counts.y + c) == 0;
    }
    report(counters_cleared, "cell counters were reset by the scan");
    return ordered && starts_ok && counters_cleared;
}

bool check_identity_order(const step_snapshot& snapshot)
{
    const bool identity =
        std::ranges::equal(snapshot.before, snapshot.sorted, {}, particle_key, particle_key);
    report(identity, "brute force copy keeps the particle order");
    return identity;
}

bool check_densities(const simulation_setup& setup,
                     const step_snapshot& snapshot,
                     uint32_t requested_samples)
{
    const uint32_t n = setup.particle_count;
    const uint32_t samples = requested_samples == 0 ? n : std::min(requested_samples, n);
    double max_relative_error = 0.0;
    uint32_t worst = 0;
    for (uint32_t s = 0; s < samples; ++s) {
        const auto i = static_cast<uint32_t>(static_cast<uint64_t>(s) * n / samples);
        const double reference = reference_density(setup.params, snapshot.sorted, i);
        const double gpu = snapshot.sorted.at(i).velocity.w;
        const double error = std::abs(gpu - reference) / reference;
        if (!(error <= max_relative_error)) { // also catches NaN
            max_relative_error = error;
            worst = i;
        }
    }
    const bool ok = max_relative_error < k_max_density_relative_error;
    std::ostringstream text;
    text << "GPU density matches CPU brute force for " << samples
         << " particles (max relative error " << std::scientific << std::setprecision(2)
         << max_relative_error << " at particle " << worst << ")";
    report(ok, text.str());
    return ok;
}

bool is_finite(const glm::vec3& v)
{
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool check_state(const simulation_setup& setup, const step_snapshot& snapshot)
{
    bool inside = true;
    double max_speed = 0.0;
    for (const particle& p : snapshot.after) {
        const glm::vec3 x(p.position);
        const glm::vec3 v(p.velocity);
        const bool finite = is_finite(x) && is_finite(v);
        inside &= finite && glm::all(glm::greaterThanEqual(x, glm::vec3(0.0F))) &&
                  glm::all(glm::lessThanEqual(x, setup.box_size));
        if (finite) {
            max_speed = std::max(max_speed, static_cast<double>(glm::length(v)));
        }
    }
    double min_density = std::numeric_limits<double>::max();
    double max_density = 0.0;
    double sum_density = 0.0;
    for (const particle& p : snapshot.sorted) {
        min_density = std::min(min_density, static_cast<double>(p.velocity.w));
        max_density = std::max(max_density, static_cast<double>(p.velocity.w));
        sum_density += p.velocity.w;
    }
    const double rho0 = setup.params.material.y;
    std::ostringstream text;
    text << std::fixed << std::setprecision(k_report_precision)
         << "state is finite and inside the container (density/rho0 min " << min_density / rho0
         << ", mean " << sum_density / setup.particle_count / rho0 << ", max " << max_density / rho0
         << "; max speed " << max_speed << " m/s)";
    const bool ok = inside && max_density < k_max_density_ratio * rho0 &&
                    max_speed < k_max_speed_ratio * setup.expected_max_speed;
    report(ok, text.str());
    return ok;
}

} // namespace

bool run_validation(graphics_backend& backend,
                    const simulation_setup& setup,
                    const validation_options& options)
{
    std::cout << "[VALIDATE] " << to_string(backend.api()) << " on " << backend.device_name()
              << ", " << setup.particle_count << " particles, " << setup.cell_count << " cells, "
              << to_string(options.search) << ", " << options.steps << " steps\n";

    backend.load_simulation(setup);
    const uint32_t warmup = options.steps > 0 ? options.steps - 1 : 0;
    const auto start = std::chrono::steady_clock::now();
    for (uint32_t done = 0; done < warmup; done += k_steps_per_submit) {
        backend.simulate(std::min(k_steps_per_submit, warmup - done), options.search);
    }
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (warmup > 0) {
        std::cout << std::fixed << std::setprecision(k_report_precision) << "  " << warmup
                  << " steps in " << ms << " ms (" << ms / warmup << " ms/step wall clock)\n";
    }

    step_snapshot snapshot;
    snapshot.before = backend.read_particles();
    backend.simulate(1, options.search);
    snapshot.sorted = backend.read_sorted_particles();
    snapshot.after = backend.read_particles();
    snapshot.grid = backend.read_grid();

    bool all_ok = check_permutation(snapshot);
    all_ok &= options.search == neighbor_search::uniform_grid ? check_grid(setup, snapshot)
                                                              : check_identity_order(snapshot);
    all_ok &= check_densities(setup, snapshot, options.density_samples);
    all_ok &= check_state(setup, snapshot);

    std::cout << (all_ok ? "[VALIDATE] all checks passed\n" : "[VALIDATE] FAILED\n");
    return all_ok;
}

} // namespace sph
