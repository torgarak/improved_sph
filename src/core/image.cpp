// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#include "core/image.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <ios>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sph {

namespace {

constexpr std::size_t k_bits_per_byte = 8;
constexpr uint32_t k_byte_mask = 0xFFU;

// CRC-32 (ISO 3309 / PNG), reflected polynomial.
constexpr uint32_t k_crc_polynomial = 0xEDB88320U;
constexpr std::size_t k_crc_table_size = 256;

// PNG
constexpr std::array<uint8_t, 8> k_png_signature = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
constexpr uint8_t k_png_bit_depth = 8;
constexpr uint8_t k_png_color_type_rgba = 6;
constexpr uint8_t k_png_filter_none = 0;

// zlib with stored (uncompressed) deflate blocks
constexpr std::array<uint8_t, 2> k_zlib_header = {0x78, 0x01}; // deflate, 32K window, no dictionary
constexpr std::size_t k_max_stored_block = 0xFFFF;
constexpr uint32_t k_adler_modulus = 65521;
constexpr uint32_t k_adler_high_shift = 16;

constexpr std::array<uint32_t, k_crc_table_size> make_crc_table()
{
    std::array<uint32_t, k_crc_table_size> table{};
    uint32_t n = 0;
    for (uint32_t& entry : table) {
        uint32_t c = n++;
        for (std::size_t k = 0; k < k_bits_per_byte; ++k) {
            c = ((c & 1U) != 0U) ? k_crc_polynomial ^ (c >> 1U) : c >> 1U;
        }
        entry = c;
    }
    return table;
}

constexpr std::array<uint32_t, k_crc_table_size> k_crc_table = make_crc_table();

uint32_t crc32(std::span<const uint8_t> data)
{
    uint32_t crc = ~0U;
    for (const uint8_t byte : data) {
        crc = k_crc_table.at((crc ^ byte) & k_byte_mask) ^ (crc >> k_bits_per_byte);
    }
    return ~crc;
}

uint32_t adler32(std::span<const uint8_t> data)
{
    uint32_t a = 1;
    uint32_t b = 0;
    for (const uint8_t byte : data) {
        a = (a + byte) % k_adler_modulus;
        b = (b + a) % k_adler_modulus;
    }
    return (b << k_adler_high_shift) | a;
}

void put_u16_le(std::vector<uint8_t>& out, std::size_t value)
{
    out.push_back(static_cast<uint8_t>(value & k_byte_mask));
    out.push_back(static_cast<uint8_t>((value >> k_bits_per_byte) & k_byte_mask));
}

void put_u32_be(std::vector<uint8_t>& out, uint32_t value)
{
    constexpr std::array<uint32_t, 4> shifts = {24, 16, 8, 0};
    for (const uint32_t shift : shifts) {
        out.push_back(static_cast<uint8_t>((value >> shift) & k_byte_mask));
    }
}

void append(std::vector<uint8_t>& out, std::span<const uint8_t> bytes)
{
    out.insert(out.end(), bytes.begin(), bytes.end());
}

void append_chunk(std::vector<uint8_t>& out, std::string_view type, std::span<const uint8_t> data)
{
    put_u32_be(out, static_cast<uint32_t>(data.size()));
    const std::size_t crc_start = out.size();
    out.insert(out.end(), type.begin(), type.end());
    append(out, data);
    put_u32_be(out, crc32(std::span<const uint8_t>(out).subspan(crc_start)));
}

// Scanlines prefixed with the filter byte, as PNG expects before compression.
std::vector<uint8_t> filtered_scanlines(const rgba_image& image)
{
    const std::size_t stride = row_bytes(image);
    const std::span<const uint8_t> pixels(image.rgba);
    std::vector<uint8_t> raw;
    raw.reserve((stride + 1) * static_cast<std::size_t>(image.height));
    for (std::size_t y = 0; std::cmp_less(y, image.height); ++y) {
        raw.push_back(k_png_filter_none);
        append(raw, pixels.subspan(y * stride, stride));
    }
    return raw;
}

std::vector<uint8_t> zlib_stored(std::span<const uint8_t> raw)
{
    std::vector<uint8_t> z(k_zlib_header.begin(), k_zlib_header.end());
    std::size_t offset = 0;
    while (true) {
        const std::size_t length = std::min(k_max_stored_block, raw.size() - offset);
        const bool last = offset + length >= raw.size();
        z.push_back(last ? 1 : 0);
        put_u16_le(z, length);
        put_u16_le(z, ~length);
        append(z, raw.subspan(offset, length));
        offset += length;
        if (last) {
            break;
        }
    }
    put_u32_be(z, adler32(raw));
    return z;
}

struct pixel_position {
    std::size_t x = 0;
    std::size_t y = 0;
};

// Where pixel `p` of `image` lands after `turns` (1, 2 or 3) clockwise quarter turns.
pixel_position rotated_position(pixel_position p, const rgba_image& image, int turns)
{
    const auto width = static_cast<std::size_t>(image.width);
    const auto height = static_cast<std::size_t>(image.height);
    switch (turns) {
        case 1:
            return {.x = height - 1 - p.y, .y = p.x};
        case 2:
            return {.x = width - 1 - p.x, .y = height - 1 - p.y};
        default:
            return {.x = p.y, .y = width - 1 - p.x};
    }
}

} // namespace

rgba_image rotate_clockwise(const rgba_image& image, int quarter_turns)
{
    constexpr int k_turns_per_circle = 4;
    const int turns =
        ((quarter_turns % k_turns_per_circle) + k_turns_per_circle) % k_turns_per_circle;
    if (turns == 0 || is_empty(image)) {
        return image;
    }
    const auto width = static_cast<std::size_t>(image.width);
    const auto height = static_cast<std::size_t>(image.height);
    const bool swap_axes = turns % 2 != 0;
    rgba_image result;
    result.width = swap_axes ? image.height : image.width;
    result.height = swap_axes ? image.width : image.height;
    result.rgba.resize(image.rgba.size());
    const auto result_width = static_cast<std::size_t>(result.width);
    const std::span<const uint8_t> source(image.rgba);
    const std::span<uint8_t> target(result.rgba);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            const pixel_position to = rotated_position({.x = x, .y = y}, image, turns);
            std::ranges::copy(
                source.subspan(((y * width) + x) * k_rgba_channels, k_rgba_channels),
                target.subspan(((to.y * result_width) + to.x) * k_rgba_channels).begin());
        }
    }
    return result;
}

bool write_png(const std::string& path, const rgba_image& image)
{
    if (is_empty(image) ||
        image.rgba.size() < row_bytes(image) * static_cast<std::size_t>(image.height)) {
        return false;
    }

    std::vector<uint8_t> png(k_png_signature.begin(), k_png_signature.end());
    std::vector<uint8_t> header;
    put_u32_be(header, static_cast<uint32_t>(image.width));
    put_u32_be(header, static_cast<uint32_t>(image.height));
    // bit depth, colour type, compression (deflate), filter method, no interlace
    header.insert(header.end(), {k_png_bit_depth, k_png_color_type_rgba, 0, 0, 0});
    append_chunk(png, "IHDR", header);
    append_chunk(png, "IDAT", zlib_stored(filtered_scanlines(image)));
    append_chunk(png, "IEND", {});

    std::ofstream file(path, std::ios::binary);
    if (!file) {
        return false;
    }
    const std::string bytes(png.begin(), png.end());
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(file);
}

} // namespace sph
