// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
//
// Neighbour iteration used by density.comp and force_integrate.comp.
//
//     NEIGHBOR_SEARCH_BEGIN(position)
//     FOR_EACH_NEIGHBOR(j)
//     {
//         ... sorted_particles[j] ...
//     }
//
// Uniform grid (default): the particles have been counting-sorted by cell, so
// the candidates are the particles of the 3x3x3 cells around `position`. With
// x-fastest cell numbering the 3 cells of each (y, z) row are consecutive in the
// sorted array, giving 9 contiguous index ranges [cell_start[first], cell_start[last + 1]).
// The cell size is >= h, so every particle closer than h is inside this block.
//
// BRUTE_FORCE: the O(N^2) loop of the original thesis implementation, kept as a
// reference for validation and for benchmarking.
//
// The including shader must declare `grid_data` (binding 3) for the grid variant.

#ifdef BRUTE_FORCE

#define NEIGHBOR_SEARCH_BEGIN(p)
#define FOR_EACH_NEIGHBOR(j) for (uint j = 0u; j < PARTICLE_COUNT; ++j)

#else

#define NEIGHBOR_SEARCH_BEGIN(p)                                                                   \
    ivec3 ns_center = cell_coord(p);                                                               \
    ivec3 ns_lo = max(ns_center - 1, ivec3(0));                                                    \
    ivec3 ns_hi = min(ns_center + 1, ivec3(sim.grid_dim.xyz) - 1);

#define FOR_EACH_NEIGHBOR(j)                                                                       \
    for (int ns_z = ns_lo.z; ns_z <= ns_hi.z; ++ns_z)                                              \
        for (int ns_y = ns_lo.y; ns_y <= ns_hi.y; ++ns_y)                                          \
            for (uint                                                                              \
                     j = grid_data[CELL_START_BASE + cell_index(ivec3(ns_lo.x, ns_y, ns_z))],      \
                     ns_end =                                                                      \
                         grid_data[CELL_START_BASE + cell_index(ivec3(ns_hi.x, ns_y, ns_z)) + 1u]; \
                 j < ns_end;                                                                       \
                 ++j)

#endif
