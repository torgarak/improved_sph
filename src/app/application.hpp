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
#include <memory>

namespace sph {

class application final : public input_listener {
public:
    explicit application(app_options options);
    ~application() override;
    application(const application&) = delete;
    application& operator=(const application&) = delete;
    application(application&&) = delete;
    application& operator=(application&&) = delete;

    // Returns the process exit code.
    int run();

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
    // Simulates and draws one frame. Returns false when the loop should stop.
    bool run_frame(benchmark_totals& totals);
    void save_capture();
    void update_statistics(benchmark_totals& totals);
    void print_benchmark(const benchmark_totals& totals,
                         std::chrono::steady_clock::time_point start) const;
    void update_title();

    app_options options_;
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

    // statistics for the title bar
    std::chrono::steady_clock::time_point stats_start_;
    uint32_t stats_frames_ = 0;
    double stats_gpu_ms_per_step_ = -1.0;
    double last_fps_ = 0.0;
};

} // namespace sph

#endif // SPH_APP_APPLICATION_HPP
