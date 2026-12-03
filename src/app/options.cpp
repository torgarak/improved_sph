// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#include "app/options.hpp"

#include "core/simulation.hpp"
#include "platform/window.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace sph {

namespace {

// --screenshot without --benchmark renders this many frames before capturing.
constexpr uint32_t k_screenshot_benchmark_frames = 240;

template <typename T>
T parse_number(std::string_view flag, std::string_view text)
{
    T value{};
    const char* const last = std::to_address(text.end());
    const auto [end, error] = std::from_chars(std::to_address(text.begin()), last, value);
    if (error != std::errc{} || end != last) {
        throw std::invalid_argument("invalid value '" + std::string(text) + "' for " +
                                    std::string(flag));
    }
    return value;
}

// Sequential access to the command line arguments (without the program name).
class argument_reader {
public:
    explicit argument_reader(std::vector<std::string_view> arguments)
        : arguments_(std::move(arguments))
    {
    }

    [[nodiscard]] bool done() const { return index_ >= arguments_.size(); }

    std::string_view take() { return arguments_.at(index_++); }

    // The value that must follow `flag`.
    std::string_view value(std::string_view flag)
    {
        if (done()) {
            throw std::invalid_argument("missing value for " + std::string(flag));
        }
        return take();
    }

    // The next argument if it is a value rather than another flag, else empty.
    std::string_view optional_value()
    {
        if (!done() && !arguments_.at(index_).starts_with('-')) {
            return take();
        }
        return {};
    }

private:
    std::vector<std::string_view> arguments_;
    std::size_t index_ = 0;
};

using option_handler = void (*)(app_options& options, argument_reader& reader);

struct option_entry {
    std::string_view flag;
    option_handler handler;
};

void parse_api(app_options& options, argument_reader& reader)
{
    const std::string_view value = reader.value("--api");
    if (value == "vulkan" || value == "vk") {
        options.api = graphics_api::vulkan;
    }
    else if (value == "opengl" || value == "gl") {
        options.api = graphics_api::opengl;
    }
    else {
        throw std::invalid_argument("--api must be vulkan or opengl");
    }
    options.api_explicit = true;
}

void parse_size(app_options& options, argument_reader& reader)
{
    const std::string_view value = reader.value("--size");
    const std::size_t separator = value.find('x');
    if (separator == std::string_view::npos) {
        throw std::invalid_argument("--size must be WIDTHxHEIGHT");
    }
    options.width = parse_number<int>("--size", value.substr(0, separator));
    options.height = parse_number<int>("--size", value.substr(separator + 1));
}

void parse_scene(app_options& options, argument_reader& reader)
{
    const int scene = parse_number<int>("--scene", reader.value("--scene"));
    if (scene < 1 || scene > k_scene_count) {
        throw std::invalid_argument("--scene must be 1, 2 or 3");
    }
    options.sim.scene = static_cast<scene_id>(scene - 1);
}

void parse_search(app_options& options, argument_reader& reader)
{
    const std::string_view value = reader.value("--search");
    if (value == "grid") {
        options.search = neighbor_search::uniform_grid;
    }
    else if (value == "brute") {
        options.search = neighbor_search::brute_force;
    }
    else {
        throw std::invalid_argument("--search must be grid or brute");
    }
}

void parse_validate(app_options& options, argument_reader& reader)
{
    options.validate = true;
    const std::string_view value = reader.optional_value();
    if (!value.empty()) {
        options.validation.steps = std::max(1U, parse_number<uint32_t>("--validate", value));
    }
}

constexpr std::array k_option_table = {
    option_entry{.flag = "--help",
                 .handler = [](app_options& o, argument_reader&) { o.help = true; }},
    option_entry{.flag = "-h", .handler = [](app_options& o, argument_reader&) { o.help = true; }},
    option_entry{.flag = "--api", .handler = parse_api},
    option_entry{.flag = "--gpu",
                 .handler =
                     [](app_options& o, argument_reader& r) {
                         o.backend.device_index = parse_number<int>("--gpu", r.value("--gpu"));
                     }},
    option_entry{.flag = "--size", .handler = parse_size},
    option_entry{.flag = "--no-vsync",
                 .handler = [](app_options& o, argument_reader&) { o.backend.vsync = false; }},
    option_entry{.flag = "--debug",
                 .handler = [](app_options& o, argument_reader&) { o.backend.debug = true; }},
    option_entry{.flag = "--scene", .handler = parse_scene},
    option_entry{.flag = "--particles",
                 .handler =
                     [](app_options& o, argument_reader& r) {
                         o.sim.target_particles =
                             parse_number<uint32_t>("--particles", r.value("--particles"));
                     }},
    option_entry{.flag = "--search", .handler = parse_search},
    option_entry{.flag = "--substeps",
                 .handler =
                     [](app_options& o, argument_reader& r) {
                         o.substeps = std::max(
                             1U, parse_number<uint32_t>("--substeps", r.value("--substeps")));
                     }},
    option_entry{.flag = "--viscosity",
                 .handler =
                     [](app_options& o, argument_reader& r) {
                         o.sim.viscosity =
                             parse_number<float>("--viscosity", r.value("--viscosity"));
                     }},
    option_entry{.flag = "--validate", .handler = parse_validate},
    option_entry{.flag = "--samples",
                 .handler =
                     [](app_options& o, argument_reader& r) {
                         o.validation.density_samples =
                             parse_number<uint32_t>("--samples", r.value("--samples"));
                     }},
    option_entry{.flag = "--screenshot",
                 .handler =
                     [](app_options& o, argument_reader& r) {
                         o.screenshot_path = std::string(r.value("--screenshot"));
                     }},
    option_entry{.flag = "--benchmark",
                 .handler =
                     [](app_options& o, argument_reader& r) {
                         o.benchmark_frames = std::max(
                             1U, parse_number<uint32_t>("--benchmark", r.value("--benchmark")));
                     }},
};

// The table entry for `flag`, or nullptr.
const option_entry* find_option(std::string_view flag)
{
    for (const option_entry& entry : k_option_table) {
        if (entry.flag == flag) {
            return &entry;
        }
    }
    return nullptr;
}

} // namespace

std::string usage()
{
    return R"(Usage: improved_sph [options]

Graphics
  --api vulkan|opengl     graphics API (default: vulkan if built, falls back to OpenGL)
  --gpu N                 Vulkan physical device index (default: prefer a discrete GPU)
  --size WxH              window size in pixels (default 1280x800)
  --no-vsync              present without waiting for vertical blank
  --debug                 enable the Vulkan validation layer / OpenGL debug output

Simulation
  --scene 1|2|3           1 = drop cube, 2 = dam break (default), 3 = double dam break
  --particles N           approximate particle count (default 60000)
  --search grid|brute     neighbour search: uniform grid (default) or O(N^2) brute force
  --substeps N            simulation steps per rendered frame (default 4)
  --viscosity ALPHA       dimensionless viscosity, mu = alpha rho0 c h / 10 (default 0.08)

Testing
  --validate [STEPS]      run STEPS steps headless, check the GPU against a CPU reference, exit
  --samples N             particles checked against the CPU density in --validate (0 = all, default 4096)
  --benchmark FRAMES      render FRAMES frames, print average timings, exit
  --screenshot FILE       save the last frame as PNG (implies --benchmark 240 if not given)

Controls
  left drag / arrows / WASD   orbit          right or middle drag   pan
  wheel / Q E / + -           zoom           C                      reset camera
  Space  pause   .  single step   R  reset   1 2 3 / Tab  scene   F12 / P  screenshot
  G  toggle grid / brute force    [ ]  substeps per frame          Esc  quit
)";
}

app_options parse_options(int argc, char** argv)
{
    std::vector<std::string_view> arguments;
    for (const char* argument : std::span(argv, static_cast<std::size_t>(argc)).subspan(1)) {
        arguments.emplace_back(argument);
    }
    argument_reader reader(std::move(arguments));

    app_options options;
    while (!reader.done()) {
        const std::string_view flag = reader.take();
        const option_entry* entry = find_option(flag);
        if (entry == nullptr) {
            throw std::invalid_argument("unknown option " + std::string(flag));
        }
        entry->handler(options, reader);
    }
    if (!options.screenshot_path.empty() && options.benchmark_frames == 0) {
        options.benchmark_frames = k_screenshot_benchmark_frames;
    }
    options.validation.search = options.search;
    return options;
}

} // namespace sph
