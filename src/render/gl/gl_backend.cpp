// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#include "render/gl/gl_backend.hpp"

#include "core/image.hpp"
#include "core/simulation.hpp"
#include "platform/window.hpp"
#include "render/backend.hpp"
#include "render/shader_library.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <glm/ext/vector_uint2.hpp>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef __ANDROID__
#include <GLES3/gl31.h>
#define SPH_GLES 1
#else
#include <GL/gl3w.h> // function loader (defines the gl* entry points)
#include <GL/glcorearb.h>
#endif

namespace sph {

namespace {

constexpr int k_required_gl_major = 4;
constexpr int k_required_gl_minor = 3;
// Used when the driver does not report GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT.
constexpr GLint k_default_ubo_alignment = 256;
constexpr GLint k_vec4_components = 4;

#ifndef SPH_GLES
// APIENTRY comes from the platform headers via glcorearb.h; the signature is fixed by GL.
// NOLINTBEGIN(misc-include-cleaner,bugprone-easily-swappable-parameters)
void APIENTRY gl_debug_callback(GLenum /*source*/,
                                GLenum type,
                                GLuint id,
                                GLenum severity,
                                GLsizei /*length*/,
                                const GLchar* message,
                                const void* /*user*/)
// NOLINTEND(misc-include-cleaner,bugprone-easily-swappable-parameters)
{
    if (severity == GL_DEBUG_SEVERITY_NOTIFICATION) {
        return;
    }
    std::cerr << "[GL] " << (type == GL_DEBUG_TYPE_ERROR ? "error " : "") << id << ": " << message
              << '\n';
}
#endif

std::string gl_string(GLenum name)
{
    const GLubyte* text = glGetString(name);
    if (text == nullptr) {
        return {};
    }
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): GL returns unsigned char text
    return reinterpret_cast<const char*>(text);
}

std::string shader_preamble(bool es, bool brute_force)
{
    std::string preamble = es ? "#version 310 es\nprecision highp float;\nprecision highp int;\n"
                              : "#version 430 core\n";
    if (brute_force) {
        preamble += "#define BRUTE_FORCE 1\n";
    }
    preamble += "#line 1\n";
    return preamble;
}

GLuint compile_shader(GLenum type, shader_id id, bool es, bool brute_force)
{
    const std::string preamble = shader_preamble(es, brute_force);
    const std::string_view body = glsl_source(id);
    // Lengths are passed explicitly: neither piece needs to be NUL-terminated.
    const std::array<const GLchar*, 2> sources = {std::to_address(preamble.begin()),
                                                  std::to_address(body.begin())};
    const std::array<GLint, 2> lengths = {static_cast<GLint>(preamble.size()),
                                          static_cast<GLint>(body.size())};
    const GLuint shader = glCreateShader(type);
    glShaderSource(shader, static_cast<GLsizei>(sources.size()), sources.data(), lengths.data());
    glCompileShader(shader);
    GLint ok = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (ok != GL_TRUE) {
        GLint length = 0;
        glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &length);
        std::string log(static_cast<std::size_t>(std::max(length, 1)), '\0');
        glGetShaderInfoLog(shader, length, nullptr, log.data());
        glDeleteShader(shader);
        throw std::runtime_error("GLSL compilation failed (shader " +
                                 std::to_string(static_cast<int>(id)) + "):\n" + log);
    }
    return shader;
}

template <typename T>
GLuint create_buffer(GLenum target, std::size_t count, const T* data, GLenum usage)
{
    GLuint buffer = 0;
    glGenBuffers(1, &buffer);
    glBindBuffer(target, buffer);
    glBufferData(target, static_cast<GLsizeiptr>(count * sizeof(T)), data, usage);
    glBindBuffer(target, 0);
    return buffer;
}

void delete_buffer(GLuint& buffer)
{
    if (buffer != 0) {
        glDeleteBuffers(1, &buffer);
        buffer = 0;
    }
}

std::size_t variant_index(neighbor_search search)
{
    return search == neighbor_search::brute_force ? 1 : 0;
}

} // namespace

gl_backend::gl_backend(platform_window& window, const backend_options& options) : window_(window)
{
#ifdef SPH_GLES
    es_ = true;
#else
    if (gl3wInit() != GL3W_OK) {
        throw std::runtime_error("failed to load OpenGL functions");
    }
    if (gl3wIsSupported(k_required_gl_major, k_required_gl_minor) == 0) {
        throw std::runtime_error("OpenGL 4.3 is required (compute shaders)");
    }
    if (options.debug) {
        glEnable(GL_DEBUG_OUTPUT);
        glEnable(GL_DEBUG_OUTPUT_SYNCHRONOUS);
        glDebugMessageCallback(gl_debug_callback, nullptr);
    }
    has_timer_queries_ = true;
#endif
    device_name_ = gl_string(GL_RENDERER);
    std::cout << "[INFO] OpenGL vendor:   " << gl_string(GL_VENDOR) << '\n'
              << "[INFO] OpenGL renderer: " << device_name_ << '\n'
              << "[INFO] OpenGL version:  " << gl_string(GL_VERSION) << '\n';

    window_.set_swap_interval(options.vsync ? 1 : 0);

    GLint alignment = k_default_ubo_alignment;
    glGetIntegerv(GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT, &alignment);
    const auto align = static_cast<std::size_t>(std::max(alignment, 1));
    scan_ubo_stride_ = (sizeof(scan_params_gpu) + align - 1) / align * align;

    count_program_ = build_program({{GL_COMPUTE_SHADER, shader_id::count}}, false);
    scan_blocks_program_ = build_program({{GL_COMPUTE_SHADER, shader_id::scan_blocks}}, false);
    scan_add_program_ = build_program({{GL_COMPUTE_SHADER, shader_id::scan_add}}, false);
    scatter_programs_ = build_program_pair(shader_id::scatter);
    density_programs_ = build_program_pair(shader_id::density);
    force_programs_ = build_program_pair(shader_id::force_integrate);
    particle_program_ = build_program({{GL_VERTEX_SHADER, shader_id::particle_vert},
                                       {GL_FRAGMENT_SHADER, shader_id::particle_frag}},
                                      false);
    box_program_ = build_program(
        {{GL_VERTEX_SHADER, shader_id::box_vert}, {GL_FRAGMENT_SHADER, shader_id::box_frag}},
        false);

    glGenVertexArrays(1, &particle_vao_);
    glGenVertexArrays(1, &empty_vao_);
    frame_ubo_ = create_buffer<frame_params_gpu>(GL_UNIFORM_BUFFER, 1, nullptr, GL_STREAM_DRAW);

#ifndef SPH_GLES
    glGenQueries(static_cast<GLsizei>(timer_queries_.size()), timer_queries_.data());
#endif
}

gl_backend::~gl_backend()
{
    destroy_simulation_buffers();
    delete_buffer(frame_ubo_);
    glDeleteVertexArrays(1, &particle_vao_);
    glDeleteVertexArrays(1, &empty_vao_);
    for (const GLuint program : {count_program_,
                                 scan_blocks_program_,
                                 scan_add_program_,
                                 particle_program_,
                                 box_program_}) {
        glDeleteProgram(program);
    }
    for (const program_pair& pair : {scatter_programs_, density_programs_, force_programs_}) {
        for (const GLuint program : pair) {
            glDeleteProgram(program);
        }
    }
#ifndef SPH_GLES
    glDeleteQueries(static_cast<GLsizei>(timer_queries_.size()), timer_queries_.data());
#endif
}

uint32_t gl_backend::build_program(std::initializer_list<std::pair<uint32_t, shader_id>> stages,
                                   bool brute_force) const
{
    const GLuint program = glCreateProgram();
    std::vector<GLuint> shaders;
    for (const auto& [type, id] : stages) {
        shaders.push_back(compile_shader(type, id, es_, brute_force));
        glAttachShader(program, shaders.back());
    }
    glLinkProgram(program);
    for (const GLuint shader : shaders) {
        glDetachShader(program, shader);
        glDeleteShader(shader);
    }
    GLint ok = GL_FALSE;
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (ok != GL_TRUE) {
        GLint length = 0;
        glGetProgramiv(program, GL_INFO_LOG_LENGTH, &length);
        std::string log(static_cast<std::size_t>(std::max(length, 1)), '\0');
        glGetProgramInfoLog(program, length, nullptr, log.data());
        glDeleteProgram(program);
        throw std::runtime_error("GLSL link failed:\n" + log);
    }
    return program;
}

gl_backend::program_pair gl_backend::build_program_pair(shader_id compute_shader) const
{
    return {build_program({{GL_COMPUTE_SHADER, compute_shader}}, false),
            build_program({{GL_COMPUTE_SHADER, compute_shader}}, true)};
}

void gl_backend::destroy_simulation_buffers()
{
    delete_buffer(particle_buffer_);
    delete_buffer(sorted_buffer_);
    delete_buffer(grid_buffer_);
    delete_buffer(bin_buffer_);
    delete_buffer(sim_ubo_);
    delete_buffer(scan_ubo_);
}

void gl_backend::load_simulation(const simulation_setup& setup)
{
    glFinish();
    destroy_simulation_buffers();

    particle_count_ = setup.particle_count;
    grid_size_ = setup.grid_init.size();
    box_size_ = setup.box_size;
    scan_passes_ = setup.scan_passes;

    particle_buffer_ = create_buffer(
        GL_SHADER_STORAGE_BUFFER, setup.particles.size(), setup.particles.data(), GL_DYNAMIC_DRAW);
    const std::vector<particle> zero_particles(setup.particle_count, particle{});
    sorted_buffer_ = create_buffer(
        GL_SHADER_STORAGE_BUFFER, zero_particles.size(), zero_particles.data(), GL_DYNAMIC_COPY);
    grid_buffer_ = create_buffer(
        GL_SHADER_STORAGE_BUFFER, setup.grid_init.size(), setup.grid_init.data(), GL_DYNAMIC_COPY);
    const std::vector<glm::uvec2> zero_bins(setup.particle_count, glm::uvec2(0));
    bin_buffer_ = create_buffer(
        GL_SHADER_STORAGE_BUFFER, zero_bins.size(), zero_bins.data(), GL_DYNAMIC_COPY);
    sim_ubo_ = create_buffer(GL_UNIFORM_BUFFER, 1, &setup.params, GL_STATIC_DRAW);

    // One aligned uniform block per scan pass, selected with glBindBufferRange.
    std::vector<uint8_t> scan_data(std::max<std::size_t>(scan_passes_.size(), 1) *
                                   scan_ubo_stride_);
    const std::span<uint8_t> scan_bytes(scan_data);
    for (std::size_t i = 0; i < scan_passes_.size(); ++i) {
        std::memcpy(scan_bytes.subspan(i * scan_ubo_stride_).data(),
                    &scan_passes_.at(i).params,
                    sizeof(scan_params_gpu));
    }
    scan_ubo_ =
        create_buffer(GL_UNIFORM_BUFFER, scan_data.size(), scan_data.data(), GL_STATIC_DRAW);

    glBindBufferBase(GL_UNIFORM_BUFFER, binding::sim_params, sim_ubo_);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, binding::particles, particle_buffer_);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, binding::sorted, sorted_buffer_);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, binding::grid, grid_buffer_);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, binding::bins, bin_buffer_);
    glBindBufferBase(GL_UNIFORM_BUFFER, binding::frame_params, frame_ubo_);
    bind_particle_vertex_stream();
    glFinish();
}

// The particle buffer doubles as the per-instance vertex stream (see particle.vert).
void gl_backend::bind_particle_vertex_stream() const
{
    constexpr GLuint stream = 0;
    constexpr GLuint position_location = 0;
    constexpr GLuint velocity_location = 1;
    glBindVertexArray(particle_vao_);
    glBindVertexBuffer(stream, particle_buffer_, 0, sizeof(particle));
    glVertexBindingDivisor(stream, 1);
    glVertexAttribFormat(
        position_location, k_vec4_components, GL_FLOAT, GL_FALSE, offsetof(particle, position));
    glVertexAttribFormat(
        velocity_location, k_vec4_components, GL_FLOAT, GL_FALSE, offsetof(particle, velocity));
    glVertexAttribBinding(position_location, stream);
    glVertexAttribBinding(velocity_location, stream);
    glEnableVertexAttribArray(position_location);
    glEnableVertexAttribArray(velocity_location);
    glBindVertexArray(0);
}

void gl_backend::dispatch_steps(uint32_t steps, neighbor_search search)
{
    const std::size_t variant = variant_index(search);
    const GLuint groups = group_count(particle_count_);
    for (uint32_t step = 0; step < steps; ++step) {
        if (search == neighbor_search::uniform_grid) {
            glUseProgram(count_program_);
            glDispatchCompute(groups, 1, 1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
            for (std::size_t i = 0; i < scan_passes_.size(); ++i) {
                const scan_pass& pass = scan_passes_.at(i);
                glBindBufferRange(GL_UNIFORM_BUFFER,
                                  binding::gl_scan_params,
                                  scan_ubo_,
                                  static_cast<GLintptr>(i * scan_ubo_stride_),
                                  sizeof(scan_params_gpu));
                glUseProgram(pass.kind == scan_pass_kind::blocks ? scan_blocks_program_
                                                                 : scan_add_program_);
                glDispatchCompute(pass.group_count, 1, 1);
                glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
            }
        }
        glUseProgram(scatter_programs_.at(variant));
        glDispatchCompute(groups, 1, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        glUseProgram(density_programs_.at(variant));
        glDispatchCompute(groups, 1, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        glUseProgram(force_programs_.at(variant));
        glDispatchCompute(groups, 1, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT |
                        GL_BUFFER_UPDATE_BARRIER_BIT);
    }
}

void gl_backend::collect_timer_queries()
{
#ifndef SPH_GLES
    for (std::size_t i = 0; i < query_count; ++i) {
        if (!query_pending_.at(i)) {
            continue;
        }
        GLint available = GL_FALSE;
        glGetQueryObjectiv(timer_queries_.at(i), GL_QUERY_RESULT_AVAILABLE, &available);
        if (available != GL_FALSE) {
            GLuint64 ns = 0;
            glGetQueryObjectui64v(timer_queries_.at(i), GL_QUERY_RESULT, &ns);
            last_timing_ = {.simulation_ms =
                                static_cast<double>(ns) * k_milliseconds_per_nanosecond,
                            .steps = query_steps_.at(i)};
            query_pending_.at(i) = false;
        }
    }
#endif
}

void gl_backend::render_frame(const frame_input& input)
{
    if (input.substeps > 0) {
#ifdef SPH_GLES
        dispatch_steps(input.substeps, input.search);
#else
        collect_timer_queries();
        const bool timed = has_timer_queries_ && !query_pending_.at(next_query_);
        if (timed) {
            glBeginQuery(GL_TIME_ELAPSED, timer_queries_.at(next_query_));
        }
        dispatch_steps(input.substeps, input.search);
        if (timed) {
            glEndQuery(GL_TIME_ELAPSED);
            query_steps_.at(next_query_) = input.substeps;
            query_pending_.at(next_query_) = true;
            next_query_ = (next_query_ + 1) % query_count;
        }
#endif
    }

    int width = 0;
    int height = 0;
    window_.framebuffer_size(width, height);
    if (width <= 0 || height <= 0) {
        return;
    }
    draw(input, width, height);
    if (input.capture) {
        capture_framebuffer(width, height);
    }
    window_.swap_buffers();
}

void gl_backend::draw(const frame_input& input, int width, int height)
{
    const frame_params_gpu frame =
        make_frame_params(graphics_api::opengl, input, box_size_, width, height);
    glBindBuffer(GL_UNIFORM_BUFFER, frame_ubo_);
    glBufferData(GL_UNIFORM_BUFFER, sizeof(frame), &frame, GL_STREAM_DRAW);
    glBindBuffer(GL_UNIFORM_BUFFER, 0);
    glBindBufferBase(GL_UNIFORM_BUFFER, binding::frame_params, frame_ubo_);

    glViewport(0, 0, width, height);
    glClearColor(k_clear_color.x, k_clear_color.y, k_clear_color.z, k_clear_color.w);
    glClearDepthf(1.0F);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glUseProgram(box_program_);
    glBindVertexArray(empty_vao_);
    glDrawArrays(GL_LINES, 0, k_box_vertex_count);

    glUseProgram(particle_program_);
    glBindVertexArray(particle_vao_);
    glDrawArraysInstanced(
        GL_TRIANGLE_STRIP, 0, k_quad_vertex_count, static_cast<GLsizei>(particle_count_));
    glBindVertexArray(0);
}

void gl_backend::capture_framebuffer(int width, int height)
{
    capture_.width = width;
    capture_.height = height;
    const std::size_t stride = row_bytes(capture_);
    const auto rows = static_cast<std::size_t>(height);
    std::vector<uint8_t> bottom_up(stride * rows);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, bottom_up.data());

    // GL rows start at the bottom; images here start at the top.
    capture_.rgba.resize(bottom_up.size());
    const std::span<const uint8_t> source(bottom_up);
    const std::span<uint8_t> destination(capture_.rgba);
    for (std::size_t y = 0; y < rows; ++y) {
        std::ranges::copy(source.subspan((rows - 1 - y) * stride, stride),
                          destination.subspan(y * stride, stride).begin());
    }
}

void gl_backend::simulate(uint32_t steps, neighbor_search search)
{
    dispatch_steps(steps, search);
    glFinish();
}

template <typename T>
void gl_backend::read_buffer(uint32_t buffer, std::vector<T>& result)
{
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    const std::size_t count = result.size();
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
    const void* mapped = glMapBufferRange(
        GL_SHADER_STORAGE_BUFFER, 0, static_cast<GLsizeiptr>(count * sizeof(T)), GL_MAP_READ_BIT);
    if (mapped == nullptr) {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        throw std::runtime_error("glMapBufferRange failed");
    }
    std::memcpy(result.data(), mapped, count * sizeof(T));
    glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
}

std::vector<particle> gl_backend::read_particles()
{
    std::vector<particle> result(particle_count_);
    read_buffer(particle_buffer_, result);
    return result;
}

std::vector<particle> gl_backend::read_sorted_particles()
{
    std::vector<particle> result(particle_count_);
    read_buffer(sorted_buffer_, result);
    return result;
}

std::vector<uint32_t> gl_backend::read_grid()
{
    std::vector<uint32_t> result(grid_size_);
    read_buffer(grid_buffer_, result);
    return result;
}

void gl_backend::wait_idle()
{
    glFinish();
}

} // namespace sph
