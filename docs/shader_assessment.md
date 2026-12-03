# Shader assessment and neighbour search design

This document reviews the compute shaders of the thesis implementations
([sph_opengl](https://github.com/multiprecision/sph_opengl),
[sph_vulkan](https://github.com/multiprecision/sph_vulkan)), explains the
uniform-grid neighbour search that replaces them in `improved_sph`, and records
the Vulkan version decision.

## 1. Findings in the original shaders

The two projects share the same three shaders
(`compute_density_pressure.comp`, `compute_force.comp`, `integrate.comp`); the
only difference is the sign of `GRAVITY_FORCE`.

### Performance

| # | Finding | Effect |
|---|---------|--------|
| P1 | Density and force loop over **all** `NUM_PARTICLES` for every particle. | O(N^2): 2 x 20 000^2 = 8 x 10^8 pair tests per step. The thesis notes a uniform grid was not used "because of GLSL limitations", but everything needed (SSBO atomics, shared memory, `barrier()`) is core since GL 4.3 / GLES 3.1 / Vulkan 1.0. |
| P2 | Particles never reordered. | Neighbouring particles are scattered in memory, so even a grid search would be cache-unfriendly without sorting. |
| P3 | `length(delta)` (a `sqrt`) is computed before the `r < h` test. | Most pairs fail the test; comparing `r^2 < h^2` avoids the `sqrt`. |
| P4 | `pow(h^2 - r^2, 3)`, `pow(h - r, 2)` and the kernel constants are evaluated per pair. | `pow` with variable base is `exp2(log2(x) * y)`; `t * t * t` is cheaper and exact. Constants can be premultiplied (with the mass) on the CPU. |
| P5 | Pressure is stored in its own buffer. | It is a cheap function of density; storing it costs bandwidth in the force loop. |
| P6 | Integration is a third dispatch reading a force buffer. | One extra dispatch + barrier per step and 8 B/particle written and read back. It can be fused into the force pass. |
| P7 | Structure-of-arrays of `vec2`. | Fine in 2D, but in 3D `vec3` arrays have a 16-byte stride in std430 anyway. An array of `{vec4 position; vec4 velocity}` lets the force loop fetch a neighbour with two 16-byte loads. |

### Correctness

| # | Finding | Effect |
|---|---------|--------|
| C1 | No `if (i >= NUM_PARTICLES) return;`. | 20 000 / 128 rounds up to 157 groups = 20 096 invocations, so 96 invocations read and write past the end of every array. In the packed buffer this aliases the next sub-array (e.g. `position[20000..]` is the start of `velocity`). Undefined behaviour. |
| C2 | Wall handling is an `if / else if` chain. | Only one wall is resolved per step, so a particle crossing a corner can leave the box. |
| C3 | `normalize(delta)` when two distinct particles coincide. | `normalize(0)` is NaN, which then spreads. Coincident particles happen after wall clamping. |
| C4 | 3D kernels (poly6, spiky, viscosity) used in a 2D simulation. | Acknowledged in the thesis; the normalisation constants are wrong in 2D. Moving to 3D makes them correct. |
| C5 | Gravity sign differs between the two projects to compensate for clip-space Y. | Physics should not depend on the graphics API; the Y flip belongs in the projection matrix. |

### Host side (synchronisation)

| # | Finding | Effect |
|---|---------|--------|
| H1 | Vulkan: `vkCmdPipelineBarrier` between dispatches has no `VkMemoryBarrier`. | Only an execution dependency; shader writes are not guaranteed visible to the next dispatch. It works on NVIDIA by accident. |
| H2 | Vulkan: compute and graphics are submitted to different queues with no semaphore. | The draw can read positions while the compute pass is still writing them. |
| H3 | Vulkan: three queues requested from one family. | Fails on GPUs whose family exposes fewer than 3 queues (common on mobile). |
| H4 | Vulkan: `vkQueueWaitIdle` after every present. | No CPU/GPU overlap. |
| H5 | OpenGL: `check_program_linked(render_program_handle)` after linking each compute program. | Compute link errors are never reported. |
| H6 | OpenGL: SPIR-V via `glSpecializeShader` needs GL 4.6. | Not available on GLES (Android) or macOS. |

All of these are fixed in `improved_sph`.

## 2. The new step

Each simulation step is five kinds of compute dispatch, separated by
compute-to-compute memory barriers:

```
count  ->  scan_blocks (x L)  ->  scan_add (x L-1)  ->  scatter  ->  density  ->  force_integrate
```

| Pass | Reads | Writes | Work |
|------|-------|--------|------|
| `count.comp` | particles | grid counters (atomic), bins | one `atomicAdd` per particle; the return value is the particle's rank in its cell |
| `scan_blocks.comp` | grid | grid | exclusive prefix sum of 512 elements per work group (shared memory); also zeroes the counters for the next step |
| `scan_add.comp` | grid | grid | adds block offsets back down the levels |
| `scatter.comp` | particles, bins, grid | sorted | `sorted[cell_start[cell] + rank] = particle` |
| `density.comp` | sorted, grid | sorted (`velocity.w`) | poly6 density over the 27 neighbour cells |
| `force_integrate.comp` | sorted, grid | particles | pressure + viscosity force, then the semi-implicit Euler step and the walls |

Key points:

* **Counting sort, not radix sort.** Cells are bounded (one uint each), so a
  single atomic pass plus one prefix sum sorts the particles. This follows
  Hoetzlein, *Fast Fixed-Radius Nearest Neighbors* (GTC 2014). The rank returned
  by `atomicAdd` removes the second atomic pass that a naive scatter would need.
* **Cell size >= h**, so every neighbour closer than `h` lies in the 3x3x3 block
  around the particle's cell.
* **9 ranges instead of 27 cells.** Cells are numbered x-fastest. After sorting,
  the three cells `(x-1..x+1, y, z)` are contiguous, so each `(y, z)` row is one
  range `[cell_start[first], cell_start[last + 1])`. That is 9 range lookups and
  9 loops per particle (`shaders/neighbor_search.glsl`).
* **Particles stay sorted.** `force_integrate` writes the result into the
  particle buffer *in sorted order*, so the next step's count and scatter passes
  read nearly sorted data. The render pass draws that buffer directly.
* **Density lives in `velocity.w` of the sorted buffer.** The force loop gets a
  neighbour's velocity and density in one 16-byte load, and pressure is
  recomputed from density (no pressure buffer). The density pass reads only
  `position` of neighbours and writes only its own `velocity.w`, so there is no
  race inside the dispatch.
* **Force and integration are fused.** The pass reads only `sorted` and writes
  only `particles`, so there is no hazard and no force buffer.
* **At most 4 SSBOs per shader, 128-invocation work groups, no subgroup ops, no
  implicit int/uint conversion.** These are the GLES 3.1 minimums, so the same
  source runs on Vulkan, desktop GL and Android GLES. `glslangValidator` checks
  every shader in all three dialects.

Complexity: O(N + C) per step (C = cell count), against O(N^2) before.

### Verification

`improved_sph --validate STEPS` runs the GPU pipeline headless and checks:

1. the sorted buffer is a bit-exact permutation of the particle buffer,
2. it is ordered by cell, and `cell_start` matches the populations,
3. GPU densities match a CPU **brute-force** O(N^2) reference (max relative
   error about 4e-7, i.e. float rounding), which proves the grid search misses
   no neighbour,
4. the state is finite and inside the box, with density close to rho0.

This passes on Vulkan and OpenGL, on the GeForce MX450 and the Intel Iris Xe,
from 5k to 400k particles. 400k particles needs a 3-level scan (556 600 cells).

### Measured (GeForce MX450, 2 GB, driver 621.40, dam break, GPU time per step)

| Particles | Brute force (thesis method) | Uniform grid | Speed-up |
|----------:|----------------------------:|-------------:|---------:|
| 9 408     | 4.17 ms | 0.16 ms | 26x |
| 19 440    | 18.8 ms | 0.50 ms | 38x |
| 38 250    | 61.9 ms | 0.71 ms | 87x |
| 95 404    | (est. 390 ms) | 1.41 ms | - |
| 241 862   | -       | 4.03 ms | - |
| 489 405   | -       | 8.69 ms | - |

Vulkan and OpenGL are within a few percent of each other, as expected, since
the GPU work is the same SPIR-V/GLSL. Reproduce with:

```powershell
.\improved_sph.exe --api vulkan --particles 40000 --search brute --substeps 1 --benchmark 60 --no-vsync
.\improved_sph.exe --api vulkan --particles 40000 --substeps 4 --benchmark 200 --no-vsync
```

## 3. Physical parameters in 3D

`src/core/simulation.cpp` derives everything from the requested particle count,
so the scene looks the same at any resolution:

* spacing `d = cbrt(V_fluid / N)`, smoothing length `h = 2d` (= 4 radii, as in the thesis);
* particle mass calibrated so the initial lattice is exactly at rest density;
* speed of sound `c = 7 sqrt(2 g H)` and stiffness `k = c^2` (about 1-2 % compression);
* viscosity `mu = alpha rho0 c h / 10` with `alpha = 0.08`. With a fixed mu,
  acoustic noise made the fluid "boil" (mean density fell to 0.79 rho0); with
  this scaling it stays within about +/-4 %;
* time step from the CFL, body-force and viscous limits.

## 4. Vulkan 1.1 vs 1.3 / 1.4

The project targets **Vulkan 1.1** (`apiVersion = VK_API_VERSION_1_1`, SPIR-V
compiled with `--target-env=vulkan1.1`).

The steps are memory-bound in the two neighbour loops. Nothing in 1.2-1.4 reduces
that traffic or changes the algorithm:

| Feature (version) | Useful here? |
|-------------------|--------------|
| Subgroup arithmetic (1.1 core, optional ops) | Could speed up the prefix sum, but the scan is a small fraction of a step and GLES 3.1 has no subgroups. Not worth diverging the shaders. |
| 16-bit storage (`storageBuffer16BitAccess`, 1.1 core feature) | The most promising bandwidth saving: fp16 velocity/density in the sorted buffer. Already available in 1.1. Needs a GLES fallback. |
| Timeline semaphores, buffer device address, descriptor indexing (1.2) | API convenience only for this workload. |
| `synchronization2`, dynamic rendering (1.3) | Cleaner code, no GPU-side gain. On tile-based mobile GPUs a classic render pass is just as good. |
| Subgroup size control (1.3) | Marginal tuning. |
| Push descriptors, dynamic rendering local read, maintenance5/6 (1.4) | Not relevant to a compute-bound particle solver. |

Staying on 1.1 keeps the Android reach (1.1 is broadly available on 64-bit
Android 10+ devices, 1.3 is much narrower) with no performance loss.

## 5. Next optimisations, by expected payoff

1. **Incompressible solver (PCISPH / DFSPH).** The weakly compressible scheme
   needs `dt ~ 0.4 h / c`, so about 40 steps per 60 Hz frame for real-time
   physical time. A pressure solver allows 10-50x larger steps.
2. **Boundary particles** (Akinci et al. 2012) instead of position clamping:
   fixes the density deficit at walls and removes the remaining wall-impact
   spikes.
3. **fp16 sorted buffer** (16-bit storage on Vulkan 1.1): roughly halves the
   force loop's bandwidth.
4. **Shared-memory cell tiling:** when a work group's particles share cells,
   stage the neighbour ranges in shared memory once per group.
5. **Z-order cell numbering:** better cache locality across y/z rows (at the cost
   of the 9-range trick).
6. **Subgroup scan** on Vulkan.
