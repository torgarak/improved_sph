// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
//
// Declarations shared by every SPH compute shader.
//
// The shader sources have no #version line. They are compiled three ways:
//   * Vulkan 1.1      : glslc -std=450core --target-env=vulkan1.1 -DVULKAN
//   * OpenGL 4.3 core : "#version 430 core" injected at runtime
//   * OpenGL ES 3.1   : "#version 310 es" injected at runtime (Android)
// so they stay inside the common subset of the three languages:
//   * no implicit int <-> uint conversions (GLSL ES has none),
//   * at most 4 shader storage blocks per shader (the ES 3.1 minimum for
//     GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS),
//   * a work group of 128 invocations (the minimum maxComputeWorkGroupInvocations
//     guaranteed by both Vulkan and ES 3.1),
//   * no subgroup operations (not available on GLES).

#define WORK_GROUP_SIZE 128

// One particle = 32 bytes. Position and velocity are stored as vec4 because a
// vec3 array has a 16 byte stride under std430 anyway.
//   position.w : unused (1.0)
//   velocity.w : 0 in the particle buffer; the density pass stores the
//                particle's density here in the *sorted* buffer, so the force
//                pass gets velocity and density of a neighbour in one 16 byte load.
struct particle {
    vec4 position;
    vec4 velocity;
};

// Simulation constants, std140. Mirrors sph::sim_params_gpu in src/core/simulation.hpp.
// Everything that can be precomputed on the CPU is: the shaders never call pow().
layout(std140, binding = 0) uniform sim_params
{
    vec4 box_size;   // xyz: container extents [m] (container spans [0, box_size])
    vec4 gravity_dt; // xyz: gravitational acceleration [m/s^2], w: time step [s]
    vec4 kernel;     // x: h, y: h^2, z: m * 315 / (64 pi h^9), w: m * 45 / (pi h^6)
    vec4 material;   // x: mass m, y: rest density rho0, z: stiffness k, w: viscosity mu
    vec4 grid;       // xyz: cells per metre on each axis, w: wall restitution
    uvec4 grid_dim;  // xyz: cells per axis, w: total cell count
    uvec4 counts;    // x: particle count, y: offset of the cell counters in the grid
                     // buffer, z: offset of the cell start table, w: unused
}
sim;

#define PARTICLE_COUNT (sim.counts.x)
#define CELL_COUNT_BASE (sim.counts.y)
#define CELL_START_BASE (sim.counts.z)

// Integer cell coordinate of a position. Positions are clamped to the container
// by the integrator, so they are never negative and truncation equals floor().
ivec3 cell_coord(vec3 p)
{
    ivec3 c = ivec3(p * sim.grid.xyz);
    return clamp(c, ivec3(0), ivec3(sim.grid_dim.xyz) - 1);
}

// Linear cell index, x fastest. Because x is the fastest axis, the three cells
// (x-1, y, z), (x, y, z), (x+1, y, z) are adjacent in the sorted particle array,
// so a 3x3x3 neighbourhood is only 9 contiguous ranges instead of 27.
uint cell_index(ivec3 c)
{
    return uint(c.x) + sim.grid_dim.x * (uint(c.y) + sim.grid_dim.y * uint(c.z));
}

// Equation of state (Mueller et al. 2003) with negative pressure clamped to 0
// to avoid tensile clumping at the free surface.
float pressure_from_density(float rho)
{
    return max(sim.material.z * (rho - sim.material.y), 0.0);
}
