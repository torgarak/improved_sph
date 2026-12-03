// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#ifndef SPH_CORE_IMAGE_HPP
#define SPH_CORE_IMAGE_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sph {

// Bytes per pixel of an RGBA8 image.
constexpr std::size_t k_rgba_channels = 4;

struct rgba_image {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgba; // top row first
};

[[nodiscard]] inline bool is_empty(const rgba_image& image)
{
    return image.width <= 0 || image.height <= 0;
}

// Bytes in one row of the image.
[[nodiscard]] inline std::size_t row_bytes(const rgba_image& image)
{
    return static_cast<std::size_t>(image.width) * k_rgba_channels;
}

// The image turned clockwise by `quarter_turns` x 90 degrees (any integer).
[[nodiscard]] rgba_image rotate_clockwise(const rgba_image& image, int quarter_turns);

// Writes an 8-bit RGBA PNG (stored deflate blocks, no external dependency).
// Returns false if the file cannot be written.
bool write_png(const std::string& path, const rgba_image& image);

} // namespace sph

#endif // SPH_CORE_IMAGE_HPP
