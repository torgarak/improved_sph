// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#ifndef SPH_RENDER_GL_GL_BACKEND_HPP
#define SPH_RENDER_GL_GL_BACKEND_HPP

#include "render/backend.hpp"
#include "render/shader_library.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace sph {

// OpenGL 4.3 core (desktop) / OpenGL ES 3.1 (Android) backend.
// Only API that exists in both is used: no glBufferStorage, glClearBufferData,
// SPIR-V shaders or glGetBufferSubData. Shaders are compiled from GLSL at startup.
class gl_backend final : public graphics_backend {
public:
    gl_backend(platform_window& window, const backend_options& options);
    ~gl_backend() override;
    gl_backend(const gl_backend&) = delete;
    gl_backend& operator=(const gl_backend&) = delete;
    gl_backend(gl_backend&&) = delete;
    gl_backend& operator=(gl_backend&&) = delete;

    [[nodiscard]] graphics_api api() const override { return graphics_api::opengl; }
    [[nodiscard]] std::string device_name() const override { return device_name_; }
    void load_simulation(const simulation_setup& setup) override;
    void render_frame(const frame_input& input) override;
    void simulate(uint32_t steps, neighbor_search search) override;
    [[nodiscard]] std::vector<particle> read_particles() override;
    [[nodiscard]] std::vector<particle> read_sorted_particles() override;
    [[nodiscard]] std::vector<uint32_t> read_grid() override;
    rgba_image take_capture() override { return std::move(capture_); }
    [[nodiscard]] gpu_timing last_gpu_timing() const override { return last_timing_; }
    void wait_idle() override;

private:
    // Index 0: uniform grid variant, 1: BRUTE_FORCE variant.
    using program_pair = std::array<uint32_t, 2>;

    [[nodiscard]] uint32_t
    build_program(std::initializer_list<std::pair<uint32_t, shader_id>> stages,
                  bool brute_force) const;
    [[nodiscard]] program_pair build_program_pair(shader_id compute_shader) const;
    void destroy_simulation_buffers();
    void bind_particle_vertex_stream() const;
    void dispatch_steps(uint32_t steps, neighbor_search search);
    void collect_timer_queries();
    void draw(const frame_input& input, int width, int height);
    void capture_framebuffer(int width, int height);
    // Fills `result` (already sized) from the start of `buffer`.
    template <typename T>
    void read_buffer(uint32_t buffer, std::vector<T>& result);

    platform_window& window_;
    std::string device_name_;
    bool es_ = false;
    bool has_timer_queries_ = false;

    uint32_t count_program_ = 0;
    uint32_t scan_blocks_program_ = 0;
    uint32_t scan_add_program_ = 0;
    program_pair scatter_programs_{};
    program_pair density_programs_{};
    program_pair force_programs_{};
    uint32_t particle_program_ = 0;
    uint32_t box_program_ = 0;

    uint32_t particle_buffer_ = 0;
    uint32_t sorted_buffer_ = 0;
    uint32_t grid_buffer_ = 0;
    uint32_t bin_buffer_ = 0;
    uint32_t sim_ubo_ = 0;
    uint32_t scan_ubo_ = 0;
    uint32_t frame_ubo_ = 0;
    uint32_t particle_vao_ = 0;
    uint32_t empty_vao_ = 0;

    uint32_t particle_count_ = 0;
    std::size_t grid_size_ = 0;
    glm::vec3 box_size_{1.0F};
    std::vector<scan_pass> scan_passes_;
    std::size_t scan_ubo_stride_ = 0;

    static constexpr std::size_t query_count = 4;
    std::array<uint32_t, query_count> timer_queries_{};
    std::array<uint32_t, query_count> query_steps_{};
    std::array<bool, query_count> query_pending_{};
    std::size_t next_query_ = 0;
    gpu_timing last_timing_;
    rgba_image capture_;
};

} // namespace sph

#endif // SPH_RENDER_GL_GL_BACKEND_HPP
