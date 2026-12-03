// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#ifndef SPH_RENDER_VK_VK_BACKEND_HPP
#define SPH_RENDER_VK_VK_BACKEND_HPP

#include "render/backend.hpp"
#include "render/shader_library.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>

namespace sph {

// Vulkan 1.1 backend. Uses one queue for compute and graphics (the only layout
// every Android device supports), so the simulation and drawing of a frame go into
// one command buffer, ordered by pipeline barriers, with two frames in flight.
class vulkan_backend final : public graphics_backend {
public:
    vulkan_backend(platform_window& window, const backend_options& options);
    ~vulkan_backend() override;
    vulkan_backend(const vulkan_backend&) = delete;
    vulkan_backend& operator=(const vulkan_backend&) = delete;
    vulkan_backend(vulkan_backend&&) = delete;
    vulkan_backend& operator=(vulkan_backend&&) = delete;

    [[nodiscard]] graphics_api api() const override { return graphics_api::vulkan; }
    [[nodiscard]] std::string device_name() const override;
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
    static constexpr uint32_t frames_in_flight = 2;
    static constexpr uint32_t timestamps_per_frame = 2;

    struct gpu_buffer {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkDeviceSize size = 0;
        void* mapped = nullptr;
    };

    struct buffer_request {
        VkDeviceSize size = 0;
        VkBufferUsageFlags usage = 0;
        VkMemoryPropertyFlags required = 0;
        VkMemoryPropertyFlags preferred = 0; // used when a matching memory type exists
    };

    struct frame_resources {
        VkCommandBuffer command_buffer = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        VkSemaphore image_available = VK_NULL_HANDLE;
        gpu_buffer frame_ubo;
        VkDescriptorSet graphics_set = VK_NULL_HANDLE;
        bool timestamps_written = false;
        uint32_t timed_steps = 0;
    };

    // Index 0: uniform grid variant, 1: BRUTE_FORCE variant.
    using pipeline_pair = std::array<VkPipeline, 2>;

    void create_instance(bool debug);
    void create_surface();
    void pick_physical_device(int device_index);
    void create_device();
    void choose_formats();
    void create_render_pass();
    void create_swapchain();
    void create_depth_buffer(VkExtent2D extent);
    void create_framebuffers(VkExtent2D extent);
    void destroy_swapchain();
    void recreate_swapchain();
    void create_descriptor_layouts();
    void create_pipelines();
    [[nodiscard]] VkPipeline create_compute_pipeline(shader_id id, bool brute_force) const;
    [[nodiscard]] VkPipeline
    create_graphics_pipeline(shader_id vertex, shader_id fragment, bool particles) const;
    void create_frames();
    void destroy_simulation_buffers();
    void write_compute_descriptors();

    [[nodiscard]] gpu_buffer create_buffer(const buffer_request& request);
    void destroy_buffer(gpu_buffer& buffer);
    void upload(const gpu_buffer& destination, const void* data, VkDeviceSize size);
    [[nodiscard]] std::vector<uint8_t> download(const gpu_buffer& source);
    void submit_and_wait(const std::function<void(VkCommandBuffer)>& record);
    [[nodiscard]] std::optional<uint32_t> find_memory_type(uint32_t type_bits,
                                                           VkMemoryPropertyFlags properties) const;
    [[nodiscard]] VkShaderModule create_shader_module(shader_id id, bool brute_force) const;

    void record_simulation(VkCommandBuffer cmd, uint32_t steps, neighbor_search search);
    void read_frame_timestamps(frame_resources& frame);
    // Returns false when no image can be drawn this frame.
    [[nodiscard]] bool ensure_swapchain();
    // Swapchain size as the user sees it (the images are pre-rotated on Android).
    [[nodiscard]] VkExtent2D display_extent() const;
    void record_frame(frame_resources& frame, const frame_input& input, uint32_t image_index);
    void record_draw(VkCommandBuffer cmd, const frame_resources& frame, uint32_t image_index);
    void record_capture(VkCommandBuffer cmd, uint32_t image_index);
    void submit_and_present(frame_resources& frame, uint32_t image_index);
    void finish_capture(const frame_resources& frame);

    platform_window& window_;
    backend_options options_;

    VkInstance instance_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debug_messenger_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties device_properties_{};
    VkPhysicalDeviceMemoryProperties memory_properties_{};
    uint32_t queue_family_ = 0;
    bool timestamps_supported_ = false;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool command_pool_ = VK_NULL_HANDLE;
    VkQueryPool query_pool_ = VK_NULL_HANDLE;

    VkSurfaceFormatKHR surface_format_{};
    VkFormat depth_format_ = VK_FORMAT_UNDEFINED;
    VkRenderPass render_pass_ = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkExtent2D swapchain_extent_{};
    VkSurfaceTransformFlagBitsKHR swapchain_transform_ = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    std::vector<VkImage> swapchain_images_;
    std::vector<VkImageView> swapchain_views_;
    std::vector<VkFramebuffer> framebuffers_;
    std::vector<VkSemaphore> render_finished_; // one per swapchain image
    VkImage depth_image_ = VK_NULL_HANDLE;
    VkDeviceMemory depth_memory_ = VK_NULL_HANDLE;
    VkImageView depth_view_ = VK_NULL_HANDLE;
    bool swapchain_dirty_ = false;

    VkDescriptorSetLayout compute_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout graphics_set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout compute_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout graphics_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool descriptor_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet compute_set_ = VK_NULL_HANDLE;
    VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;

    VkPipeline count_pipeline_ = VK_NULL_HANDLE;
    VkPipeline scan_blocks_pipeline_ = VK_NULL_HANDLE;
    VkPipeline scan_add_pipeline_ = VK_NULL_HANDLE;
    pipeline_pair scatter_pipelines_{};
    pipeline_pair density_pipelines_{};
    pipeline_pair force_pipelines_{};
    VkPipeline particle_pipeline_ = VK_NULL_HANDLE;
    VkPipeline box_pipeline_ = VK_NULL_HANDLE;

    std::array<frame_resources, frames_in_flight> frames_{};
    uint32_t current_frame_ = 0;

    gpu_buffer particle_buffer_;
    gpu_buffer sorted_buffer_;
    gpu_buffer grid_buffer_;
    gpu_buffer bin_buffer_;
    gpu_buffer sim_ubo_;
    uint32_t particle_count_ = 0;
    glm::vec3 box_size_{1.0F};
    std::vector<scan_pass> scan_passes_;

    gpu_timing last_timing_;
    bool capture_supported_ = false;
    bool capture_pending_ = false;
    gpu_buffer capture_buffer_;
    rgba_image capture_;
};

} // namespace sph

#endif // SPH_RENDER_VK_VK_BACKEND_HPP
