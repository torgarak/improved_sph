// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#ifndef SPH_APP_APPLICATION_HPP
#define SPH_APP_APPLICATION_HPP

#include "app/options.hpp"
#include "core/camera.hpp"
#include "core/simulation.hpp"
#include "platform/window.hpp"
#include "render/backend.hpp"

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>

namespace sph {

// Creates the platform window for a graphics API (GLFW on desktop, the
// ANativeWindow on Android). Throws when the API is not available.
using window_factory = std::function<std::unique_ptr<platform_window>(
    graphics_api api, int width, int height, bool visible)>;

class application final : public input_listener {
public:
    application(app_options options, window_factory make_window);
    ~application() override;
    application(const application&) = delete;
    application& operator=(const application&) = delete;
    application(application&&) = delete;
    application& operator=(application&&) = delete;

    // Desktop main loop (or --validate). Returns the process exit code.
    int run();

    // Lifecycle for platforms that own the loop (Android): the window can be
    // destroyed and recreated while the app lives. detach_graphics() keeps the
    // particle state, so attach_graphics() resumes the simulation where it stopped.
    void attach_graphics();
    void detach_graphics();
    [[nodiscard]] bool has_graphics() const { return backend_ != nullptr; }
    // Simulates and draws one frame. Returns false when the app should exit.
    bool run_frame();

    void on_action(input_action action) override;
    void on_rotate_drag(glm::vec2 delta_pixels) override;
    void on_pan_drag(glm::vec2 delta_pixels) override;
    void on_zoom(float factor) override;

private:
    struct benchmark_totals {
        uint32_t frames = 0;
        double gpu_ms = 0.0;
        uint64_t gpu_steps = 0;
    };

    void create_window_and_backend(bool visible);
    void load_scene(scene_id scene);
    [[nodiscard]] frame_input next_frame_input();
    void save_capture();
    void update_statistics();
    void print_benchmark() const;
    void update_title();
    [[nodiscard]] float viewport_aspect() const;
    void frame_camera();

    app_options options_;
    window_factory make_window_;
    std::unique_ptr<platform_window> window_;
    std::unique_ptr<graphics_backend> backend_;
    orbit_camera camera_;
    simulation_setup setup_;

    neighbor_search search_;
    uint32_t substeps_;
    bool paused_ = false;
    bool quit_ = false;
    uint32_t pending_single_steps_ = 0;
    bool capture_next_ = false;
    uint32_t screenshot_counter_ = 0;
    double simulated_time_ = 0.0;
    bool scene_loaded_ = false;
    // The camera is still where frame_camera() put it: re-frame when the
    // viewport aspect changes (device rotation) until the user moves it.
    bool camera_framed_ = false;
    float framed_aspect_ = 1.0F;

    // statistics for the title bar
    std::chrono::steady_clock::time_point stats_start_;
    uint32_t stats_frames_ = 0;
    double stats_gpu_ms_per_step_ = -1.0;
    double last_fps_ = 0.0;
    benchmark_totals benchmark_;
    std::chrono::steady_clock::time_point benchmark_start_;
};

} // namespace sph

#endif // SPH_APP_APPLICATION_HPP
