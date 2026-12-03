// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#include "app/application.hpp"
#include "app/options.hpp"
#include "platform/glfw_window.hpp"
#include "platform/window.hpp"

#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>

#ifdef _WIN32
// Ask hybrid-graphics laptops (NVIDIA Optimus / AMD PowerXpress) for the
// discrete GPU. Matters for the OpenGL backend; Vulkan picks the device itself.
// The drivers look these symbols up by these exact names.
extern "C" {
// NOLINTNEXTLINE(readability-identifier-naming,cppcoreguidelines-avoid-non-const-global-variables)
__declspec(dllexport) unsigned long NvOptimusEnablement = 1;
// NOLINTNEXTLINE(readability-identifier-naming,cppcoreguidelines-avoid-non-const-global-variables)
__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
}
#endif

// The catch handlers only write to std::cerr; nothing sensible remains if that throws.
// NOLINTNEXTLINE(bugprone-exception-escape)
int main(int argc, char** argv)
{
    try {
        const sph::app_options options = sph::parse_options(argc, argv);
        if (options.help) {
            std::cout << sph::usage();
            return 0;
        }
        sph::application app(
            options, [](sph::graphics_api api, int width, int height, bool visible) {
                return std::make_unique<sph::glfw_window>(api, width, height, visible);
            });
        return app.run();
    }
    catch (const std::invalid_argument& e) {
        std::cerr << "[ERROR] " << e.what() << "\n\n" << sph::usage();
        return 2;
    }
    catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << '\n';
        return 1;
    }
    catch (...) {
        std::cerr << "[ERROR] unknown exception\n";
        return 1;
    }
}
