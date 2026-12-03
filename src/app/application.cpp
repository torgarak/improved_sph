// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#include "app/application.hpp"

#include "app/options.hpp"
#include "core/image.hpp"
#include "core/simulation.hpp"
#include "core/validation.hpp"
#include "platform/window.hpp"
#include "render/backend.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <glm/ext/vector_float2.hpp>
#include <glm/trigonometric.hpp>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace sph {

namespace {

constexpr float k_rotate_step = glm::radians(5.0F);
constexpr float k_drag_radians_per_pixel = 0.005F;
constexpr float k_zoom_step = 0.9F;
constexpr float k_aspect_tolerance = 1e-3F;
constexpr uint32_t k_max_substeps = 64;
// Spheres slightly larger than half the spacing so the fluid looks closed.
constexpr float k_sphere_radius_per_spacing = 0.55F;
// Speed (relative to the free-fall speed) drawn with the brightest colour.
constexpr float k_color_speed_fraction = 0.6F;
constexpr float k_min_color_speed = 1e-3F;
// Frames skipped before benchmark averages start (pipeline warm-up).
constexpr uint32_t k_benchmark_warmup_frames = 10;
constexpr double k_title_update_seconds = 0.5;
constexpr double k_milliseconds_per_second = 1e3;
constexpr int k_info_precision = 5;
constexpr int k_benchmark_precision = 3;

} // namespace

application::application(app_options options, window_factory make_window)
    : options_(std::move(options)), make_window_(std::move(make_window)), search_(options_.search),
      substeps_(options_.substeps)
{
}

application::~application()
{
    if (backend_) {
        backend_->wait_idle();
    }
    backend_.reset();
    window_.reset();
}

void application::create_window_and_backend(bool visible)
{
    std::vector<graphics_api> candidates{options_.api};
    if (!options_.api_explicit) {
        candidates.push_back(options_.api == graphics_api::vulkan ? graphics_api::opengl
                                                                  : graphics_api::vulkan);
    }
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const graphics_api api = candidates.at(i);
        try {
            window_ = make_window_(api, options_.width, options_.height, visible);
            backend_ = create_backend(*window_, options_.backend);
            window_->set_input_listener(this);
            return;
        }
        catch (const std::exception& e) {
            backend_.reset();
            window_.reset();
            if (i + 1 == candidates.size()) {
                throw;
            }
            std::cerr << "[WARN] " << to_string(api) << " unavailable (" << e.what() << "), trying "
                      << to_string(candidates.at(i + 1)) << '\n';
        }
    }
}

void application::load_scene(scene_id scene)
{
    options_.sim.scene = scene;
    if (!backend_) {
        scene_loaded_ = false; // loaded by the next attach_graphics()
        return;
    }
    setup_ = build_simulation(options_.sim);
    backend_->load_simulation(setup_);
    simulated_time_ = 0.0;
    std::cout << std::fixed << std::setprecision(k_info_precision) << "[INFO] scene '"
              << to_string(scene) << "': " << setup_.particle_count << " particles, spacing "
              << setup_.particle_spacing << " m, h " << setup_.smoothing_length << " m, dt "
              << setup_.time_step * k_milliseconds_per_second << " ms, grid "
              << setup_.params.grid_dim.x << 'x' << setup_.params.grid_dim.y << 'x'
              << setup_.params.grid_dim.z << ", stiffness " << std::setprecision(1)
              << setup_.stiffness << ", mu " << std::setprecision(2) << setup_.viscosity_mu << '\n';
}

int application::run()
{
    if (options_.validate) {
        create_window_and_backend(false);
        setup_ = build_simulation(options_.sim);
        return run_validation(*backend_, setup_, options_.validation) ? 0 : 1;
    }

    attach_graphics();
    while (run_frame()) {
    }
    backend_->wait_idle();
    return 0;
}

void application::attach_graphics()
{
    if (backend_) {
        return;
    }
    create_window_and_backend(true);
    if (scene_loaded_) {
        backend_->load_simulation(setup_); // particles saved by detach_graphics()
    }
    else {
        load_scene(options_.sim.scene);
        frame_camera();
        scene_loaded_ = true;
    }
    stats_start_ = std::chrono::steady_clock::now();
    stats_frames_ = 0;
    if (benchmark_.frames == 0) {
        benchmark_start_ = stats_start_;
    }
    update_title();
}

void application::detach_graphics()
{
    if (!backend_) {
        return;
    }
    // Positions and velocities are all the state there is; the grid is rebuilt every step.
    setup_.particles = backend_->read_particles();
    backend_->wait_idle();
    backend_.reset();
    window_.reset();
}

frame_input application::next_frame_input()
{
    frame_input input;
    input.view = camera_.view();
    input.fov_y = camera_.fov_y();
    input.z_near = camera_.near_plane();
    input.z_far = camera_.far_plane();
    input.search = search_;
    input.sphere_radius = k_sphere_radius_per_spacing * setup_.particle_spacing;
    input.color_speed_scale =
        1.0F / std::max(k_color_speed_fraction * setup_.expected_max_speed, k_min_color_speed);
    if (paused_) {
        input.substeps = pending_single_steps_;
        pending_single_steps_ = 0;
    }
    else {
        input.substeps = substeps_;
    }
    return input;
}

bool application::run_frame()
{
    if (quit_ || !backend_ || window_->should_close()) {
        return !quit_ && backend_ == nullptr; // no surface yet: keep waiting
    }
    window_->poll_events();
    int width = 0;
    int height = 0;
    window_->framebuffer_size(width, height);
    if (width <= 0 || height <= 0) {
        window_->wait_events(); // minimised
        return true;
    }

    if (camera_framed_ && std::abs(viewport_aspect() - framed_aspect_) > k_aspect_tolerance) {
        frame_camera();
    }
    frame_input input = next_frame_input();
    const bool last_benchmark_frame =
        options_.benchmark_frames > 0 && benchmark_.frames + 1 >= options_.benchmark_frames;
    input.capture = capture_next_ || (last_benchmark_frame && !options_.screenshot_path.empty());
    backend_->render_frame(input);
    if (input.capture) {
        save_capture();
    }
    simulated_time_ += input.substeps * static_cast<double>(setup_.time_step);
    ++stats_frames_;
    ++benchmark_.frames;
    update_statistics();

    if (options_.benchmark_frames > 0 && benchmark_.frames >= options_.benchmark_frames) {
        backend_->wait_idle();
        print_benchmark();
        return false;
    }
    return true;
}

void application::save_capture()
{
    std::string path = options_.screenshot_path;
    if (capture_next_ || path.empty()) {
        path = "screenshot_" + std::to_string(++screenshot_counter_) + ".png";
    }
    capture_next_ = false;
    const rgba_image image = backend_->take_capture();
    if (write_png(path, image)) {
        std::cout << "[INFO] saved " << path << " (" << image.width << 'x' << image.height << ")\n";
    }
    else {
        std::cerr << "[WARN] could not save " << path << '\n';
    }
}

void application::update_statistics()
{
    const gpu_timing timing = backend_->last_gpu_timing();
    if (timing.simulation_ms >= 0.0 && timing.steps > 0) {
        stats_gpu_ms_per_step_ = timing.simulation_ms / timing.steps;
        if (options_.benchmark_frames > 0 && benchmark_.frames > k_benchmark_warmup_frames) {
            benchmark_.gpu_ms += timing.simulation_ms;
            benchmark_.gpu_steps += timing.steps;
        }
    }

    const auto now = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(now - stats_start_).count();
    if (elapsed >= k_title_update_seconds) {
        last_fps_ = stats_frames_ / elapsed;
        stats_frames_ = 0;
        stats_start_ = now;
        update_title();
    }
}

void application::print_benchmark() const
{
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - benchmark_start_).count();
    std::cout << std::fixed << std::setprecision(k_benchmark_precision) << "[BENCHMARK] "
              << to_string(backend_->api()) << " | " << backend_->device_name() << " | "
              << setup_.particle_count << " particles | " << to_string(search_) << " | "
              << substeps_ << " steps/frame | " << benchmark_.frames / seconds << " FPS";
    if (benchmark_.gpu_steps > 0) {
        std::cout << " | GPU " << benchmark_.gpu_ms / static_cast<double>(benchmark_.gpu_steps)
                  << " ms/step";
    }
    std::cout << '\n';
}

void application::update_title()
{
    if (!backend_) {
        return;
    }
    std::ostringstream title;
    title << std::fixed << "SPH 3D | " << to_string(backend_->api()) << " | "
          << backend_->device_name() << " | " << setup_.particle_count << " particles | "
          << to_string(search_) << " | " << substeps_ << " steps/frame | " << std::setprecision(1)
          << last_fps_ << " FPS";
    if (stats_gpu_ms_per_step_ >= 0.0) {
        title << " | GPU " << std::setprecision(k_benchmark_precision) << stats_gpu_ms_per_step_
              << " ms/step";
    }
    title << " | t = " << std::setprecision(2) << simulated_time_ << " s";
    if (paused_) {
        title << " | PAUSED";
    }
    window_->set_title(title.str());
}

void application::on_action(input_action action)
{
    switch (action) {
        case input_action::quit:
            quit_ = true;
            break;
        case input_action::toggle_pause:
            paused_ = !paused_;
            update_title();
            break;
        case input_action::single_step:
            paused_ = true;
            ++pending_single_steps_;
            break;
        case input_action::reset_scene:
            load_scene(options_.sim.scene);
            break;
        case input_action::next_scene:
            load_scene(
                static_cast<scene_id>((static_cast<int>(options_.sim.scene) + 1) % k_scene_count));
            break;
        case input_action::scene_1:
            load_scene(scene_id::drop_cube);
            break;
        case input_action::scene_2:
            load_scene(scene_id::dam_break);
            break;
        case input_action::scene_3:
            load_scene(scene_id::double_dam_break);
            break;
        case input_action::toggle_neighbor_search:
            search_ = search_ == neighbor_search::uniform_grid ? neighbor_search::brute_force
                                                               : neighbor_search::uniform_grid;
            stats_gpu_ms_per_step_ = -1.0;
            std::cout << "[INFO] neighbour search: " << to_string(search_) << '\n';
            update_title();
            break;
        case input_action::more_substeps:
            substeps_ = std::min(substeps_ * 2, k_max_substeps);
            update_title();
            break;
        case input_action::fewer_substeps:
            substeps_ = std::max(substeps_ / 2, 1U);
            update_title();
            break;
        case input_action::reset_camera:
            frame_camera();
            break;
        case input_action::rotate_left:
            camera_.orbit(-k_rotate_step);
            camera_framed_ = false;
            break;
        case input_action::rotate_right:
            camera_.orbit(k_rotate_step);
            camera_framed_ = false;
            break;
        case input_action::rotate_up:
            camera_.tilt(k_rotate_step);
            camera_framed_ = false;
            break;
        case input_action::rotate_down:
            camera_.tilt(-k_rotate_step);
            camera_framed_ = false;
            break;
        case input_action::zoom_in:
            camera_.zoom(k_zoom_step);
            camera_framed_ = false;
            break;
        case input_action::zoom_out:
            camera_.zoom(1.0F / k_zoom_step);
            camera_framed_ = false;
            break;
        case input_action::screenshot:
            capture_next_ = true;
            break;
    }
}

void application::frame_camera()
{
    framed_aspect_ = viewport_aspect();
    camera_.frame_box(setup_.box_size, framed_aspect_);
    camera_framed_ = true;
}

float application::viewport_aspect() const
{
    int width = 0;
    int height = 0;
    if (window_) {
        window_->framebuffer_size(width, height);
    }
    return width > 0 && height > 0 ? static_cast<float>(width) / static_cast<float>(height) : 1.0F;
}

void application::on_rotate_drag(glm::vec2 delta_pixels)
{
    camera_framed_ = false;
    camera_.orbit(-delta_pixels.x * k_drag_radians_per_pixel);
    camera_.tilt(delta_pixels.y * k_drag_radians_per_pixel);
}

void application::on_pan_drag(glm::vec2 delta_pixels)
{
    camera_framed_ = false;
    int width = 0;
    int height = 0;
    if (window_) {
        window_->framebuffer_size(width, height);
    }
    const float scale = 1.0F / static_cast<float>(std::max(height, 1));
    camera_.pan(-delta_pixels.x * scale, delta_pixels.y * scale);
}

void application::on_zoom(float factor)
{
    camera_framed_ = false;
    camera_.zoom(factor);
}

} // namespace sph
