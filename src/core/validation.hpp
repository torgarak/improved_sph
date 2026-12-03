// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#ifndef SPH_CORE_VALIDATION_HPP
#define SPH_CORE_VALIDATION_HPP

#include "core/simulation.hpp"

#include <cstdint>

namespace sph {

class graphics_backend;

constexpr uint32_t k_default_validation_steps = 300;
constexpr uint32_t k_default_density_samples = 4096;

struct validation_options {
    uint32_t steps = k_default_validation_steps;
    neighbor_search search = neighbor_search::uniform_grid;
    // Particles checked against the CPU brute-force density (0 = all).
    uint32_t density_samples = k_default_density_samples;
};

// Runs the simulation headless on the backend and checks it against the CPU:
//   1. the sorted buffer is an exact permutation of the particle buffer
//      (count + scan + scatter lose or duplicate nothing),
//   2. the sorted buffer is ordered by cell and the cell start table matches
//      the cell populations,
//   3. GPU densities match a brute-force O(N^2) CPU reference (this proves the
//      27-cell search finds every neighbour within h),
//   4. after the run all particles are finite and inside the container, and the
//      density stays within a few percent of the rest density.
// Prints a report and returns true when every check passes.
bool run_validation(graphics_backend& backend,
                    const simulation_setup& setup,
                    const validation_options& options);

} // namespace sph

#endif // SPH_CORE_VALIDATION_HPP
