// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
#include "render/vk/vk_backend.hpp"

#include "core/image.hpp"
#include "core/simulation.hpp"
#include "platform/window.hpp"
#include "render/backend.hpp"
#include "render/shader_library.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <glm/ext/vector_uint2.hpp>
#include <iostream>
#include <iterator>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <vulkan/vk_platform.h>
#include <vulkan/vulkan_core.h>

namespace sph {

namespace {

constexpr std::string_view k_validation_layer = "VK_LAYER_KHRONOS_validation";
constexpr uint64_t k_no_timeout = std::numeric_limits<uint64_t>::max();
constexpr uint8_t k_opaque_alpha = 0xFF;

const char* result_string(VkResult result)
{
    switch (result) {
        case VK_SUCCESS:
            return "VK_SUCCESS";
        case VK_NOT_READY:
            return "VK_NOT_READY";
        case VK_TIMEOUT:
            return "VK_TIMEOUT";
        case VK_INCOMPLETE:
            return "VK_INCOMPLETE";
        case VK_SUBOPTIMAL_KHR:
            return "VK_SUBOPTIMAL_KHR";
        case VK_ERROR_OUT_OF_HOST_MEMORY:
            return "VK_ERROR_OUT_OF_HOST_MEMORY";
        case VK_ERROR_OUT_OF_DEVICE_MEMORY:
            return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
        case VK_ERROR_INITIALIZATION_FAILED:
            return "VK_ERROR_INITIALIZATION_FAILED";
        case VK_ERROR_DEVICE_LOST:
            return "VK_ERROR_DEVICE_LOST";
        case VK_ERROR_LAYER_NOT_PRESENT:
            return "VK_ERROR_LAYER_NOT_PRESENT";
        case VK_ERROR_EXTENSION_NOT_PRESENT:
            return "VK_ERROR_EXTENSION_NOT_PRESENT";
        case VK_ERROR_FEATURE_NOT_PRESENT:
            return "VK_ERROR_FEATURE_NOT_PRESENT";
        case VK_ERROR_INCOMPATIBLE_DRIVER:
            return "VK_ERROR_INCOMPATIBLE_DRIVER";
        case VK_ERROR_SURFACE_LOST_KHR:
            return "VK_ERROR_SURFACE_LOST_KHR";
        case VK_ERROR_OUT_OF_DATE_KHR:
            return "VK_ERROR_OUT_OF_DATE_KHR";
        default:
            return "VkResult error";
    }
}

void check(VkResult result, const char* what)
{
    if (result != VK_SUCCESS) {
        throw std::runtime_error(std::string(what) + " failed: " + result_string(result));
    }
}

#define VK_CHECK(expr) check((expr), #expr)

// Vulkan hands out extension entry points as a generic function pointer.
template <typename Function>
Function instance_function(VkInstance instance, const char* name)
{
    // The cast is how vkGetInstanceProcAddr is meant to be used.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
    return reinterpret_cast<Function>(vkGetInstanceProcAddr(instance, name));
}

VKAPI_ATTR VkBool32 VKAPI_CALL debug_callback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                              VkDebugUtilsMessageTypeFlagsEXT /*type*/,
                                              const VkDebugUtilsMessengerCallbackDataEXT* data,
                                              void* /*user*/)
{
    const char* level = "info";
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        level = "error";
    }
    else if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        level = "warning";
    }
    std::cerr << "[Vulkan " << level << "] " << data->pMessage << '\n';
    return VK_FALSE;
}

bool has_extension(const std::vector<VkExtensionProperties>& extensions, std::string_view name)
{
    return std::ranges::any_of(extensions, [name](const VkExtensionProperties& e) {
        return std::string_view(std::data(e.extensionName)) == name;
    });
}

// One global memory dependency between two pipeline stages.
struct memory_dependency {
    VkPipelineStageFlags src_stage = 0;
    VkAccessFlags src_access = 0;
    VkPipelineStageFlags dst_stage = 0;
    VkAccessFlags dst_access = 0;
};

void pipeline_barrier(VkCommandBuffer cmd, const memory_dependency& dependency)
{
    const VkMemoryBarrier barrier{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                  .pNext = nullptr,
                                  .srcAccessMask = dependency.src_access,
                                  .dstAccessMask = dependency.dst_access};
    vkCmdPipelineBarrier(
        cmd, dependency.src_stage, dependency.dst_stage, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

// Compute writes -> following compute reads and writes.
constexpr memory_dependency k_compute_to_compute{.src_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                 .src_access = VK_ACCESS_SHADER_WRITE_BIT,
                                                 .dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                 .dst_access = VK_ACCESS_SHADER_READ_BIT |
                                                               VK_ACCESS_SHADER_WRITE_BIT};

constexpr VkImageSubresourceRange k_color_range{.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                                .baseMipLevel = 0,
                                                .levelCount = 1,
                                                .baseArrayLayer = 0,
                                                .layerCount = 1};

int device_type_score(VkPhysicalDeviceType type)
{
    switch (type) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
            return 2;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
            return 1;
        default:
            return 0;
    }
}

struct device_candidate {
    VkPhysicalDevice device = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    bool timestamps = false;
    int score = 0;
};

std::optional<uint32_t> find_queue_family(VkPhysicalDevice device, VkSurfaceKHR surface)
{
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, families.data());
    constexpr VkQueueFlags needed = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
    for (uint32_t family = 0; family < count; ++family) {
        VkBool32 present = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(device, family, surface, &present);
        if ((families.at(family).queueFlags & needed) == needed && present == VK_TRUE) {
            return family;
        }
    }
    return std::nullopt;
}

// Prints the device and returns it as a candidate when it can run this backend.
std::optional<device_candidate>
evaluate_device(VkPhysicalDevice device, VkSurfaceKHR surface, uint32_t index)
{
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(device, &properties);
    uint32_t extension_count = 0;
    vkEnumerateDeviceExtensionProperties(device, nullptr, &extension_count, nullptr);
    std::vector<VkExtensionProperties> extensions(extension_count);
    vkEnumerateDeviceExtensionProperties(device, nullptr, &extension_count, extensions.data());
    const std::optional<uint32_t> family = find_queue_family(device, surface);

    const bool usable = properties.apiVersion >= VK_API_VERSION_1_1 && family.has_value() &&
                        has_extension(extensions, VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    std::cout << "[INFO] Vulkan device " << index << ": " << std::data(properties.deviceName)
              << " (Vulkan " << VK_API_VERSION_MAJOR(properties.apiVersion) << '.'
              << VK_API_VERSION_MINOR(properties.apiVersion) << ')'
              << (usable ? "" : " - not usable") << '\n';
    if (!usable) {
        return std::nullopt;
    }

    uint32_t family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device, &family_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(family_count);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &family_count, families.data());
    const bool timestamps =
        families.at(*family).timestampValidBits > 0 && properties.limits.timestampPeriod > 0.0F;
    return device_candidate{.device = device,
                            .queue_family = *family,
                            .timestamps = timestamps,
                            .score = device_type_score(properties.deviceType)};
}

constexpr int k_degrees_per_quarter_turn = 90;

// Clockwise quarter turns of a rotation transform (0 for identity and mirrored ones).
int quarter_turns(VkSurfaceTransformFlagBitsKHR transform)
{
    switch (transform) {
        case VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR:
            return 1;
        case VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR:
            return 2;
        case VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR:
            return 3; // NOLINT(cppcoreguidelines-avoid-magic-numbers): three quarter turns
        default:
            return 0;
    }
}

// The surface's current rotation when the swapchain can take it (pre-rotation),
// else identity. Mirrored transforms are left to the compositor.
VkSurfaceTransformFlagBitsKHR choose_transform(const VkSurfaceCapabilitiesKHR& capabilities)
{
    const VkSurfaceTransformFlagBitsKHR current = capabilities.currentTransform;
    const bool rotation =
        current == VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR || quarter_turns(current) != 0;
    if (rotation && (capabilities.supportedTransforms & current) != 0U) {
        return current;
    }
    if ((capabilities.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) != 0U) {
        return VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    }
    return current;
}

} // namespace

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

vulkan_backend::vulkan_backend(platform_window& window, const backend_options& options)
    : window_(window), options_(options)
{
    create_instance(options.debug);
    create_surface();
    pick_physical_device(options.device_index);
    create_device();
    choose_formats();
    create_render_pass();
    create_swapchain();
    create_descriptor_layouts();
    create_pipelines();
    create_frames();
}

vulkan_backend::~vulkan_backend()
{
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
        destroy_simulation_buffers();
        destroy_buffer(capture_buffer_);
        for (frame_resources& frame : frames_) {
            destroy_buffer(frame.frame_ubo);
            vkDestroyFence(device_, frame.fence, nullptr);
            vkDestroySemaphore(device_, frame.image_available, nullptr);
        }
        for (const auto& pipeline : {count_pipeline_,
                                     scan_blocks_pipeline_,
                                     scan_add_pipeline_,
                                     particle_pipeline_,
                                     box_pipeline_}) {
            vkDestroyPipeline(device_, pipeline, nullptr);
        }
        for (const pipeline_pair& pair :
             {scatter_pipelines_, density_pipelines_, force_pipelines_}) {
            for (const auto& pipeline : pair) {
                vkDestroyPipeline(device_, pipeline, nullptr);
            }
        }
        vkDestroyPipelineCache(device_, pipeline_cache_, nullptr);
        vkDestroyPipelineLayout(device_, compute_layout_, nullptr);
        vkDestroyPipelineLayout(device_, graphics_layout_, nullptr);
        vkDestroyDescriptorPool(device_, descriptor_pool_, nullptr);
        vkDestroyDescriptorSetLayout(device_, compute_set_layout_, nullptr);
        vkDestroyDescriptorSetLayout(device_, graphics_set_layout_, nullptr);
        destroy_swapchain();
        vkDestroyRenderPass(device_, render_pass_, nullptr);
        vkDestroyQueryPool(device_, query_pool_, nullptr);
        vkDestroyCommandPool(device_, command_pool_, nullptr);
        vkDestroyDevice(device_, nullptr);
    }
    if (surface_ != VK_NULL_HANDLE) {
        vkDestroySurfaceKHR(instance_, surface_, nullptr);
    }
    if (debug_messenger_ != VK_NULL_HANDLE) {
        const auto destroy = instance_function<PFN_vkDestroyDebugUtilsMessengerEXT>(
            instance_, "vkDestroyDebugUtilsMessengerEXT");
        if (destroy != nullptr) {
            destroy(instance_, debug_messenger_, nullptr);
        }
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
    }
}

std::string vulkan_backend::device_name() const
{
    return std::data(device_properties_.deviceName);
}

void vulkan_backend::create_instance(bool debug)
{
    uint32_t loader_version = VK_API_VERSION_1_0;
    const auto enumerate_version = instance_function<PFN_vkEnumerateInstanceVersion>(
        VK_NULL_HANDLE, "vkEnumerateInstanceVersion");
    if (enumerate_version != nullptr) {
        enumerate_version(&loader_version);
    }
    if (loader_version < VK_API_VERSION_1_1) {
        throw std::runtime_error("Vulkan 1.1 loader is required");
    }

    std::vector<const char*> extensions = window_.vulkan_instance_extensions();
    std::vector<const char*> layers;
    if (debug) {
        uint32_t count = 0;
        vkEnumerateInstanceLayerProperties(&count, nullptr);
        std::vector<VkLayerProperties> available(count);
        vkEnumerateInstanceLayerProperties(&count, available.data());
        const bool has_validation = std::ranges::any_of(available, [](const VkLayerProperties& l) {
            return std::string_view(std::data(l.layerName)) == k_validation_layer;
        });
        if (has_validation) {
            layers.push_back(k_validation_layer.data());
            extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        }
        else {
            std::cerr << "[WARN] " << k_validation_layer << " not available\n";
        }
    }

    const VkApplicationInfo app_info{.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                                     .pNext = nullptr,
                                     .pApplicationName = "improved_sph",
                                     .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
                                     .pEngineName = "improved_sph",
                                     .engineVersion = VK_MAKE_VERSION(1, 0, 0),
                                     .apiVersion = VK_API_VERSION_1_1};
    const VkInstanceCreateInfo create_info{
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .pApplicationInfo = &app_info,
        .enabledLayerCount = static_cast<uint32_t>(layers.size()),
        .ppEnabledLayerNames = layers.data(),
        .enabledExtensionCount = static_cast<uint32_t>(extensions.size()),
        .ppEnabledExtensionNames = extensions.data()};
    VK_CHECK(vkCreateInstance(&create_info, nullptr, &instance_));

    if (!layers.empty()) {
        const VkDebugUtilsMessengerCreateInfoEXT messenger_info{
            .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
            .pNext = nullptr,
            .flags = 0,
            .messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                               VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
            .messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                           VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
            .pfnUserCallback = debug_callback,
            .pUserData = nullptr};
        const auto create = instance_function<PFN_vkCreateDebugUtilsMessengerEXT>(
            instance_, "vkCreateDebugUtilsMessengerEXT");
        if (create != nullptr) {
            VK_CHECK(create(instance_, &messenger_info, nullptr, &debug_messenger_));
        }
    }
}

void vulkan_backend::create_surface()
{
    surface_ = std::bit_cast<VkSurfaceKHR>(window_.create_vulkan_surface(instance_));
    if (surface_ == VK_NULL_HANDLE) {
        throw std::runtime_error("failed to create the Vulkan surface");
    }
}

void vulkan_backend::pick_physical_device(int device_index)
{
    uint32_t count = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(instance_, &count, nullptr));
    std::vector<VkPhysicalDevice> devices(count);
    VK_CHECK(vkEnumeratePhysicalDevices(instance_, &count, devices.data()));

    std::optional<device_candidate> best;
    for (uint32_t i = 0; i < count; ++i) {
        const std::optional<device_candidate> candidate =
            evaluate_device(devices.at(i), surface_, i);
        if (!candidate) {
            continue;
        }
        if (device_index >= 0) {
            if (std::cmp_equal(i, device_index)) {
                best = candidate;
            }
        }
        else if (!best || candidate->score > best->score) {
            best = candidate;
        }
    }
    if (!best) {
        throw std::runtime_error(device_index >= 0
                                     ? "the requested Vulkan device is not usable"
                                     : "no Vulkan 1.1 device with graphics + compute + present");
    }
    physical_device_ = best->device;
    queue_family_ = best->queue_family;
    timestamps_supported_ = best->timestamps;
    vkGetPhysicalDeviceProperties(physical_device_, &device_properties_);
    vkGetPhysicalDeviceMemoryProperties(physical_device_, &memory_properties_);
    std::cout << "[INFO] Vulkan device selected: " << device_name() << '\n';
}

void vulkan_backend::create_device()
{
    const float priority = 1.0F;
    const VkDeviceQueueCreateInfo queue_info{.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                             .pNext = nullptr,
                                             .flags = 0,
                                             .queueFamilyIndex = queue_family_,
                                             .queueCount = 1,
                                             .pQueuePriorities = &priority};
    const std::array<const char*, 1> extensions = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    const VkPhysicalDeviceFeatures features{};
    const VkDeviceCreateInfo create_info{.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                                         .pNext = nullptr,
                                         .flags = 0,
                                         .queueCreateInfoCount = 1,
                                         .pQueueCreateInfos = &queue_info,
                                         .enabledLayerCount = 0,
                                         .ppEnabledLayerNames = nullptr,
                                         .enabledExtensionCount =
                                             static_cast<uint32_t>(extensions.size()),
                                         .ppEnabledExtensionNames = extensions.data(),
                                         .pEnabledFeatures = &features};
    VK_CHECK(vkCreateDevice(physical_device_, &create_info, nullptr, &device_));
    vkGetDeviceQueue(device_, queue_family_, 0, &queue_);

    const VkCommandPoolCreateInfo pool_info{.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                            .pNext = nullptr,
                                            .flags =
                                                VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                                            .queueFamilyIndex = queue_family_};
    VK_CHECK(vkCreateCommandPool(device_, &pool_info, nullptr, &command_pool_));

    if (timestamps_supported_) {
        const VkQueryPoolCreateInfo query_info{.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                                               .pNext = nullptr,
                                               .flags = 0,
                                               .queryType = VK_QUERY_TYPE_TIMESTAMP,
                                               .queryCount =
                                                   timestamps_per_frame * frames_in_flight,
                                               .pipelineStatistics = 0};
        VK_CHECK(vkCreateQueryPool(device_, &query_info, nullptr, &query_pool_));
    }

    const VkPipelineCacheCreateInfo cache_info{.sType =
                                                   VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
                                               .pNext = nullptr,
                                               .flags = 0,
                                               .initialDataSize = 0,
                                               .pInitialData = nullptr};
    VK_CHECK(vkCreatePipelineCache(device_, &cache_info, nullptr, &pipeline_cache_));
}

// ---------------------------------------------------------------------------
// Swapchain
// ---------------------------------------------------------------------------

void vulkan_backend::choose_formats()
{
    uint32_t format_count = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_device_, surface_, &format_count, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(format_count);
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_device_, surface_, &format_count, formats.data());
    if (formats.empty()) {
        throw std::runtime_error("surface has no formats");
    }
    // UNORM (not SRGB) so the colours match the OpenGL default framebuffer.
    const auto preferred = std::ranges::find_if(formats, [](const VkSurfaceFormatKHR& format) {
        return (format.format == VK_FORMAT_B8G8R8A8_UNORM ||
                format.format == VK_FORMAT_R8G8B8A8_UNORM) &&
               format.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    });
    surface_format_ = preferred != formats.end() ? *preferred : formats.front();

    for (const VkFormat candidate : {VK_FORMAT_D32_SFLOAT,
                                     VK_FORMAT_X8_D24_UNORM_PACK32,
                                     VK_FORMAT_D24_UNORM_S8_UINT,
                                     VK_FORMAT_D16_UNORM}) {
        VkFormatProperties properties{};
        vkGetPhysicalDeviceFormatProperties(physical_device_, candidate, &properties);
        if ((properties.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) !=
            0U) {
            depth_format_ = candidate;
            break;
        }
    }
}

void vulkan_backend::create_render_pass()
{
    const std::array<VkAttachmentDescription, 2> attachments = {
        VkAttachmentDescription{.flags = 0,
                                .format = surface_format_.format,
                                .samples = VK_SAMPLE_COUNT_1_BIT,
                                .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                                .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                                .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                                .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                                .finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR},
        VkAttachmentDescription{.flags = 0,
                                .format = depth_format_,
                                .samples = VK_SAMPLE_COUNT_1_BIT,
                                .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                                .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                                .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
                                .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                                .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL}};

    const VkAttachmentReference color_ref{.attachment = 0,
                                          .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    const VkAttachmentReference depth_ref{
        .attachment = 1, .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    const VkSubpassDescription subpass{.flags = 0,
                                       .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
                                       .inputAttachmentCount = 0,
                                       .pInputAttachments = nullptr,
                                       .colorAttachmentCount = 1,
                                       .pColorAttachments = &color_ref,
                                       .pResolveAttachments = nullptr,
                                       .pDepthStencilAttachment = &depth_ref,
                                       .preserveAttachmentCount = 0,
                                       .pPreserveAttachments = nullptr};

    // Waits for the acquire semaphore (signalled at colour output) and for the
    // previous frame's depth writes before this frame clears the shared depth buffer.
    const VkSubpassDependency dependency{
        .srcSubpass = VK_SUBPASS_EXTERNAL,
        .dstSubpass = 0,
        .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                        VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
        .srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        .dstAccessMask =
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        .dependencyFlags = 0};

    const VkRenderPassCreateInfo create_info{.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
                                             .pNext = nullptr,
                                             .flags = 0,
                                             .attachmentCount =
                                                 static_cast<uint32_t>(attachments.size()),
                                             .pAttachments = attachments.data(),
                                             .subpassCount = 1,
                                             .pSubpasses = &subpass,
                                             .dependencyCount = 1,
                                             .pDependencies = &dependency};
    VK_CHECK(vkCreateRenderPass(device_, &create_info, nullptr, &render_pass_));
}

void vulkan_backend::create_swapchain()
{
    // Filled by the call below (value-initialising it would set an invalid transform enum).
    VkSurfaceCapabilitiesKHR capabilities;
    VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_device_, surface_, &capabilities));

    int width = 0;
    int height = 0;
    window_.framebuffer_size(width, height);
    VkExtent2D extent = capabilities.currentExtent;
    if (extent.width == std::numeric_limits<uint32_t>::max()) {
        extent.width = std::clamp(static_cast<uint32_t>(width),
                                  capabilities.minImageExtent.width,
                                  capabilities.maxImageExtent.width);
        extent.height = std::clamp(static_cast<uint32_t>(height),
                                   capabilities.minImageExtent.height,
                                   capabilities.maxImageExtent.height);
    }
    // Pre-rotation: render in the display's native orientation and rotate the scene
    // in the projection (see make_frame_params), so the compositor does not need an
    // extra rotation pass. currentExtent is reported in the current orientation.
    swapchain_transform_ = choose_transform(capabilities);
    const int turns = quarter_turns(swapchain_transform_);
    if (turns % 2 != 0) {
        std::swap(extent.width, extent.height);
    }
    if (turns != 0) {
        std::cout << "[INFO] swapchain pre-rotated by " << turns * k_degrees_per_quarter_turn
                  << " degrees\n";
    }
    swapchain_extent_ = extent;
    if (extent.width == 0 || extent.height == 0) {
        return; // minimised; recreated when the window has a size again
    }

    uint32_t mode_count = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(physical_device_, surface_, &mode_count, nullptr);
    std::vector<VkPresentModeKHR> modes(mode_count);
    vkGetPhysicalDeviceSurfacePresentModesKHR(
        physical_device_, surface_, &mode_count, modes.data());
    VkPresentModeKHR present_mode = VK_PRESENT_MODE_FIFO_KHR;
    if (!options_.vsync) {
        // IMMEDIATE first: on some drivers MAILBOX is still capped at the refresh
        // rate in windowed mode.
        for (const VkPresentModeKHR candidate :
             {VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_MAILBOX_KHR}) {
            if (std::ranges::find(modes, candidate) != modes.end()) {
                present_mode = candidate;
                break;
            }
        }
    }

    uint32_t image_count = capabilities.minImageCount + 1;
    if (capabilities.maxImageCount > 0) {
        image_count = std::min(image_count, capabilities.maxImageCount);
    }
    VkCompositeAlphaFlagBitsKHR composite_alpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    for (const VkCompositeAlphaFlagBitsKHR candidate :
         {VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
          VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
          VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
          VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR}) {
        if ((capabilities.supportedCompositeAlpha & candidate) != 0U) {
            composite_alpha = candidate;
            break;
        }
    }
    capture_supported_ = (capabilities.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0U;

    const VkSwapchainCreateInfoKHR create_info{
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .pNext = nullptr,
        .flags = 0,
        .surface = surface_,
        .minImageCount = image_count,
        .imageFormat = surface_format_.format,
        .imageColorSpace = surface_format_.colorSpace,
        .imageExtent = extent,
        .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                      (capture_supported_ ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0U),
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .preTransform = swapchain_transform_,
        .compositeAlpha = composite_alpha,
        .presentMode = present_mode,
        .clipped = VK_TRUE,
        .oldSwapchain = VK_NULL_HANDLE};
    VK_CHECK(vkCreateSwapchainKHR(device_, &create_info, nullptr, &swapchain_));

    uint32_t count = 0;
    VK_CHECK(vkGetSwapchainImagesKHR(device_, swapchain_, &count, nullptr));
    swapchain_images_.resize(count);
    VK_CHECK(vkGetSwapchainImagesKHR(device_, swapchain_, &count, swapchain_images_.data()));

    create_depth_buffer(extent);
    create_framebuffers(extent);
}

// One depth buffer is enough: frames are serialised on the single queue.
void vulkan_backend::create_depth_buffer(VkExtent2D extent)
{
    const VkImageCreateInfo depth_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = depth_format_,
        .extent = {.width = extent.width, .height = extent.height, .depth = 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    VK_CHECK(vkCreateImage(device_, &depth_info, nullptr, &depth_image_));
    VkMemoryRequirements requirements{};
    vkGetImageMemoryRequirements(device_, depth_image_, &requirements);
    const std::optional<uint32_t> memory_type =
        find_memory_type(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!memory_type) {
        throw std::runtime_error("no device-local memory for the depth buffer");
    }
    const VkMemoryAllocateInfo alloc_info{.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                          .pNext = nullptr,
                                          .allocationSize = requirements.size,
                                          .memoryTypeIndex = *memory_type};
    VK_CHECK(vkAllocateMemory(device_, &alloc_info, nullptr, &depth_memory_));
    VK_CHECK(vkBindImageMemory(device_, depth_image_, depth_memory_, 0));

    const VkImageViewCreateInfo view_info{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .image = depth_image_,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = depth_format_,
        .components = {},
        .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
                             .baseMipLevel = 0,
                             .levelCount = 1,
                             .baseArrayLayer = 0,
                             .layerCount = 1}};
    VK_CHECK(vkCreateImageView(device_, &view_info, nullptr, &depth_view_));
}

void vulkan_backend::create_framebuffers(VkExtent2D extent)
{
    const std::size_t count = swapchain_images_.size();
    swapchain_views_.assign(count, VK_NULL_HANDLE);
    framebuffers_.assign(count, VK_NULL_HANDLE);
    render_finished_.assign(count, VK_NULL_HANDLE);
    for (std::size_t i = 0; i < count; ++i) {
        const VkImageViewCreateInfo view_info{.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                                              .pNext = nullptr,
                                              .flags = 0,
                                              .image = swapchain_images_.at(i),
                                              .viewType = VK_IMAGE_VIEW_TYPE_2D,
                                              .format = surface_format_.format,
                                              .components = {},
                                              .subresourceRange = k_color_range};
        VK_CHECK(vkCreateImageView(device_, &view_info, nullptr, &swapchain_views_.at(i)));

        const std::array<VkImageView, 2> views = {swapchain_views_.at(i), depth_view_};
        const VkFramebufferCreateInfo framebuffer_info{
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .renderPass = render_pass_,
            .attachmentCount = static_cast<uint32_t>(views.size()),
            .pAttachments = views.data(),
            .width = extent.width,
            .height = extent.height,
            .layers = 1};
        VK_CHECK(vkCreateFramebuffer(device_, &framebuffer_info, nullptr, &framebuffers_.at(i)));

        const VkSemaphoreCreateInfo semaphore_info{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = nullptr, .flags = 0};
        VK_CHECK(vkCreateSemaphore(device_, &semaphore_info, nullptr, &render_finished_.at(i)));
    }
}

void vulkan_backend::destroy_swapchain()
{
    for (const auto& framebuffer : framebuffers_) {
        vkDestroyFramebuffer(device_, framebuffer, nullptr);
    }
    for (const auto& view : swapchain_views_) {
        vkDestroyImageView(device_, view, nullptr);
    }
    for (const auto& semaphore : render_finished_) {
        vkDestroySemaphore(device_, semaphore, nullptr);
    }
    framebuffers_.clear();
    swapchain_views_.clear();
    render_finished_.clear();
    swapchain_images_.clear();
    vkDestroyImageView(device_, depth_view_, nullptr);
    vkDestroyImage(device_, depth_image_, nullptr);
    vkFreeMemory(device_, depth_memory_, nullptr);
    depth_view_ = VK_NULL_HANDLE;
    depth_image_ = VK_NULL_HANDLE;
    depth_memory_ = VK_NULL_HANDLE;
    vkDestroySwapchainKHR(device_, swapchain_, nullptr);
    swapchain_ = VK_NULL_HANDLE;
}

void vulkan_backend::recreate_swapchain()
{
    vkDeviceWaitIdle(device_);
    destroy_swapchain();
    create_swapchain();
    swapchain_dirty_ = false;
}

// ---------------------------------------------------------------------------
// Pipelines
// ---------------------------------------------------------------------------

void vulkan_backend::create_descriptor_layouts()
{
    // Compute: the binding numbers of shaders/common.glsl, shared by all passes.
    std::array<VkDescriptorSetLayoutBinding, binding::compute_count> compute_bindings{};
    uint32_t binding_index = 0;
    for (VkDescriptorSetLayoutBinding& layout_binding : compute_bindings) {
        layout_binding = {.binding = binding_index,
                          .descriptorType = binding_index == binding::sim_params
                                                ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                                : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                          .descriptorCount = 1,
                          .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
                          .pImmutableSamplers = nullptr};
        ++binding_index;
    }
    const VkDescriptorSetLayoutCreateInfo compute_layout_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .bindingCount = static_cast<uint32_t>(compute_bindings.size()),
        .pBindings = compute_bindings.data()};
    VK_CHECK(
        vkCreateDescriptorSetLayout(device_, &compute_layout_info, nullptr, &compute_set_layout_));

    const VkDescriptorSetLayoutBinding frame_binding{.binding = binding::frame_params,
                                                     .descriptorType =
                                                         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                                     .descriptorCount = 1,
                                                     .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
                                                     .pImmutableSamplers = nullptr};
    const VkDescriptorSetLayoutCreateInfo graphics_layout_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .bindingCount = 1,
        .pBindings = &frame_binding};
    VK_CHECK(vkCreateDescriptorSetLayout(
        device_, &graphics_layout_info, nullptr, &graphics_set_layout_));

    const VkPushConstantRange push_range{
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = sizeof(scan_params_gpu)};
    const VkPipelineLayoutCreateInfo compute_pipeline_layout{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .setLayoutCount = 1,
        .pSetLayouts = &compute_set_layout_,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &push_range};
    VK_CHECK(vkCreatePipelineLayout(device_, &compute_pipeline_layout, nullptr, &compute_layout_));
    const VkPipelineLayoutCreateInfo graphics_pipeline_layout{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .setLayoutCount = 1,
        .pSetLayouts = &graphics_set_layout_,
        .pushConstantRangeCount = 0,
        .pPushConstantRanges = nullptr};
    VK_CHECK(
        vkCreatePipelineLayout(device_, &graphics_pipeline_layout, nullptr, &graphics_layout_));

    // 1 compute set (1 UBO + 4 SSBOs) + one frame UBO set per frame in flight.
    const std::array<VkDescriptorPoolSize, 2> pool_sizes = {
        VkDescriptorPoolSize{.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                             .descriptorCount = 1 + frames_in_flight},
        VkDescriptorPoolSize{.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                             .descriptorCount = binding::compute_count - 1}};
    const VkDescriptorPoolCreateInfo pool_info{
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .maxSets = 1 + frames_in_flight,
        .poolSizeCount = static_cast<uint32_t>(pool_sizes.size()),
        .pPoolSizes = pool_sizes.data()};
    VK_CHECK(vkCreateDescriptorPool(device_, &pool_info, nullptr, &descriptor_pool_));

    const VkDescriptorSetAllocateInfo alloc_info{.sType =
                                                     VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                                 .pNext = nullptr,
                                                 .descriptorPool = descriptor_pool_,
                                                 .descriptorSetCount = 1,
                                                 .pSetLayouts = &compute_set_layout_};
    VK_CHECK(vkAllocateDescriptorSets(device_, &alloc_info, &compute_set_));
}

VkShaderModule vulkan_backend::create_shader_module(shader_id id, bool brute_force) const
{
    const std::span<const std::uint32_t> code = spirv_code(id, brute_force);
    const VkShaderModuleCreateInfo create_info{.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                               .pNext = nullptr,
                                               .flags = 0,
                                               .codeSize = code.size_bytes(),
                                               .pCode = code.data()};
    VkShaderModule module = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(device_, &create_info, nullptr, &module));
    return module;
}

VkPipeline vulkan_backend::create_compute_pipeline(shader_id id, bool brute_force) const
{
    VkShaderModule module = create_shader_module(id, brute_force);
    const VkComputePipelineCreateInfo create_info{
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .pNext = nullptr,
                  .flags = 0,
                  .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                  .module = module,
                  .pName = "main",
                  .pSpecializationInfo = nullptr},
        .layout = compute_layout_,
        .basePipelineHandle = VK_NULL_HANDLE,
        .basePipelineIndex = -1};
    VkPipeline pipeline = VK_NULL_HANDLE;
    VK_CHECK(
        vkCreateComputePipelines(device_, pipeline_cache_, 1, &create_info, nullptr, &pipeline));
    vkDestroyShaderModule(device_, module, nullptr);
    return pipeline;
}

VkPipeline
vulkan_backend::create_graphics_pipeline(shader_id vertex, shader_id fragment, bool particles) const
{
    VkShaderModule vertex_module = create_shader_module(vertex, false);
    VkShaderModule fragment_module = create_shader_module(fragment, false);
    const std::array<VkPipelineShaderStageCreateInfo, 2> stages = {
        VkPipelineShaderStageCreateInfo{.sType =
                                            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                        .pNext = nullptr,
                                        .flags = 0,
                                        .stage = VK_SHADER_STAGE_VERTEX_BIT,
                                        .module = vertex_module,
                                        .pName = "main",
                                        .pSpecializationInfo = nullptr},
        VkPipelineShaderStageCreateInfo{.sType =
                                            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                        .pNext = nullptr,
                                        .flags = 0,
                                        .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
                                        .module = fragment_module,
                                        .pName = "main",
                                        .pSpecializationInfo = nullptr}};

    // The particle buffer is the per-instance vertex stream (see particle.vert).
    const VkVertexInputBindingDescription stream{
        .binding = 0, .stride = sizeof(particle), .inputRate = VK_VERTEX_INPUT_RATE_INSTANCE};
    const std::array<VkVertexInputAttributeDescription, 2> attributes = {
        VkVertexInputAttributeDescription{.location = 0,
                                          .binding = 0,
                                          .format = VK_FORMAT_R32G32B32A32_SFLOAT,
                                          .offset = offsetof(particle, position)},
        VkVertexInputAttributeDescription{.location = 1,
                                          .binding = 0,
                                          .format = VK_FORMAT_R32G32B32A32_SFLOAT,
                                          .offset = offsetof(particle, velocity)}};
    const VkPipelineVertexInputStateCreateInfo vertex_input{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .vertexBindingDescriptionCount = particles ? 1U : 0U,
        .pVertexBindingDescriptions = particles ? &stream : nullptr,
        .vertexAttributeDescriptionCount =
            particles ? static_cast<uint32_t>(attributes.size()) : 0U,
        .pVertexAttributeDescriptions = particles ? attributes.data() : nullptr};
    const VkPipelineInputAssemblyStateCreateInfo input_assembly{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .topology =
            particles ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP : VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
        .primitiveRestartEnable = VK_FALSE};
    const VkPipelineViewportStateCreateInfo viewport{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .viewportCount = 1,
        .pViewports = nullptr,
        .scissorCount = 1,
        .pScissors = nullptr};
    const VkPipelineRasterizationStateCreateInfo raster{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .depthClampEnable = VK_FALSE,
        .rasterizerDiscardEnable = VK_FALSE,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_NONE,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .depthBiasEnable = VK_FALSE,
        .depthBiasConstantFactor = 0.0F,
        .depthBiasClamp = 0.0F,
        .depthBiasSlopeFactor = 0.0F,
        .lineWidth = 1.0F};
    const VkPipelineMultisampleStateCreateInfo multisample{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
        .sampleShadingEnable = VK_FALSE,
        .minSampleShading = 0.0F,
        .pSampleMask = nullptr,
        .alphaToCoverageEnable = VK_FALSE,
        .alphaToOneEnable = VK_FALSE};
    const VkPipelineDepthStencilStateCreateInfo depth{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS,
        .depthBoundsTestEnable = VK_FALSE,
        .stencilTestEnable = VK_FALSE,
        .front = {},
        .back = {},
        .minDepthBounds = 0.0F,
        .maxDepthBounds = 1.0F};
    const VkPipelineColorBlendAttachmentState blend_attachment{
        .blendEnable = VK_FALSE,
        .srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
        .dstColorBlendFactor = VK_BLEND_FACTOR_ZERO,
        .colorBlendOp = VK_BLEND_OP_ADD,
        .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
        .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
        .alphaBlendOp = VK_BLEND_OP_ADD,
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                          VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT};
    const VkPipelineColorBlendStateCreateInfo blend{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .logicOpEnable = VK_FALSE,
        .logicOp = VK_LOGIC_OP_COPY,
        .attachmentCount = 1,
        .pAttachments = &blend_attachment,
        .blendConstants = {}};
    const std::array<VkDynamicState, 2> dynamic_states = {VK_DYNAMIC_STATE_VIEWPORT,
                                                          VK_DYNAMIC_STATE_SCISSOR};
    const VkPipelineDynamicStateCreateInfo dynamic{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .dynamicStateCount = static_cast<uint32_t>(dynamic_states.size()),
        .pDynamicStates = dynamic_states.data()};

    const VkGraphicsPipelineCreateInfo create_info{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .stageCount = static_cast<uint32_t>(stages.size()),
        .pStages = stages.data(),
        .pVertexInputState = &vertex_input,
        .pInputAssemblyState = &input_assembly,
        .pTessellationState = nullptr,
        .pViewportState = &viewport,
        .pRasterizationState = &raster,
        .pMultisampleState = &multisample,
        .pDepthStencilState = &depth,
        .pColorBlendState = &blend,
        .pDynamicState = &dynamic,
        .layout = graphics_layout_,
        .renderPass = render_pass_,
        .subpass = 0,
        .basePipelineHandle = VK_NULL_HANDLE,
        .basePipelineIndex = -1};
    VkPipeline pipeline = VK_NULL_HANDLE;
    VK_CHECK(
        vkCreateGraphicsPipelines(device_, pipeline_cache_, 1, &create_info, nullptr, &pipeline));
    vkDestroyShaderModule(device_, vertex_module, nullptr);
    vkDestroyShaderModule(device_, fragment_module, nullptr);
    return pipeline;
}

void vulkan_backend::create_pipelines()
{
    count_pipeline_ = create_compute_pipeline(shader_id::count, false);
    scan_blocks_pipeline_ = create_compute_pipeline(shader_id::scan_blocks, false);
    scan_add_pipeline_ = create_compute_pipeline(shader_id::scan_add, false);
    for (const bool brute_force : {false, true}) {
        const std::size_t variant = brute_force ? 1 : 0;
        scatter_pipelines_.at(variant) = create_compute_pipeline(shader_id::scatter, brute_force);
        density_pipelines_.at(variant) = create_compute_pipeline(shader_id::density, brute_force);
        force_pipelines_.at(variant) =
            create_compute_pipeline(shader_id::force_integrate, brute_force);
    }
    particle_pipeline_ =
        create_graphics_pipeline(shader_id::particle_vert, shader_id::particle_frag, true);
    box_pipeline_ = create_graphics_pipeline(shader_id::box_vert, shader_id::box_frag, false);
}

void vulkan_backend::create_frames()
{
    for (frame_resources& frame : frames_) {
        const VkCommandBufferAllocateInfo alloc_info{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .pNext = nullptr,
            .commandPool = command_pool_,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1};
        VK_CHECK(vkAllocateCommandBuffers(device_, &alloc_info, &frame.command_buffer));

        const VkFenceCreateInfo fence_info{.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                                           .pNext = nullptr,
                                           .flags = VK_FENCE_CREATE_SIGNALED_BIT};
        VK_CHECK(vkCreateFence(device_, &fence_info, nullptr, &frame.fence));
        const VkSemaphoreCreateInfo semaphore_info{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = nullptr, .flags = 0};
        VK_CHECK(vkCreateSemaphore(device_, &semaphore_info, nullptr, &frame.image_available));

        frame.frame_ubo = create_buffer({.size = sizeof(frame_params_gpu),
                                         .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                                         .required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT});

        const VkDescriptorSetAllocateInfo set_info{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .pNext = nullptr,
            .descriptorPool = descriptor_pool_,
            .descriptorSetCount = 1,
            .pSetLayouts = &graphics_set_layout_};
        VK_CHECK(vkAllocateDescriptorSets(device_, &set_info, &frame.graphics_set));
        const VkDescriptorBufferInfo buffer_info{
            .buffer = frame.frame_ubo.buffer, .offset = 0, .range = sizeof(frame_params_gpu)};
        const VkWriteDescriptorSet write{.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                         .pNext = nullptr,
                                         .dstSet = frame.graphics_set,
                                         .dstBinding = binding::frame_params,
                                         .dstArrayElement = 0,
                                         .descriptorCount = 1,
                                         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                         .pImageInfo = nullptr,
                                         .pBufferInfo = &buffer_info,
                                         .pTexelBufferView = nullptr};
        vkUpdateDescriptorSets(device_, 1, &write, 0, nullptr);
    }
}

// ---------------------------------------------------------------------------
// Buffers
// ---------------------------------------------------------------------------

std::optional<uint32_t> vulkan_backend::find_memory_type(uint32_t type_bits,
                                                         VkMemoryPropertyFlags properties) const
{
    const std::span<const VkMemoryType> types =
        std::span(memory_properties_.memoryTypes).first(memory_properties_.memoryTypeCount);
    uint32_t index = 0;
    for (const VkMemoryType& type : types) {
        if (((type_bits >> index) & 1U) != 0U && (type.propertyFlags & properties) == properties) {
            return index;
        }
        ++index;
    }
    return std::nullopt;
}

vulkan_backend::gpu_buffer vulkan_backend::create_buffer(const buffer_request& request)
{
    gpu_buffer buffer;
    buffer.size = request.size;
    const VkBufferCreateInfo create_info{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                                         .pNext = nullptr,
                                         .flags = 0,
                                         .size = request.size,
                                         .usage = request.usage,
                                         .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                                         .queueFamilyIndexCount = 0,
                                         .pQueueFamilyIndices = nullptr};
    VK_CHECK(vkCreateBuffer(device_, &create_info, nullptr, &buffer.buffer));

    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(device_, buffer.buffer, &requirements);
    std::optional<uint32_t> type =
        find_memory_type(requirements.memoryTypeBits, request.required | request.preferred);
    if (!type) {
        type = find_memory_type(requirements.memoryTypeBits, request.required);
    }
    if (!type) {
        throw std::runtime_error("no suitable Vulkan memory type");
    }
    const VkMemoryAllocateInfo alloc_info{.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                          .pNext = nullptr,
                                          .allocationSize = requirements.size,
                                          .memoryTypeIndex = *type};
    VK_CHECK(vkAllocateMemory(device_, &alloc_info, nullptr, &buffer.memory));
    VK_CHECK(vkBindBufferMemory(device_, buffer.buffer, buffer.memory, 0));
    if ((request.required & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0U) {
        VK_CHECK(vkMapMemory(device_, buffer.memory, 0, VK_WHOLE_SIZE, 0, &buffer.mapped));
    }
    return buffer;
}

void vulkan_backend::destroy_buffer(gpu_buffer& buffer)
{
    if (buffer.buffer != VK_NULL_HANDLE) {
        vkDestroyBuffer(device_, buffer.buffer, nullptr);
    }
    if (buffer.memory != VK_NULL_HANDLE) {
        vkFreeMemory(device_, buffer.memory, nullptr); // implicitly unmaps
    }
    buffer = {};
}

void vulkan_backend::submit_and_wait(const std::function<void(VkCommandBuffer)>& record)
{
    const VkCommandBufferAllocateInfo alloc_info{.sType =
                                                     VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                                 .pNext = nullptr,
                                                 .commandPool = command_pool_,
                                                 .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                                 .commandBufferCount = 1};
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(device_, &alloc_info, &cmd));
    const VkCommandBufferBeginInfo begin_info{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                              .pNext = nullptr,
                                              .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                                              .pInheritanceInfo = nullptr};
    VK_CHECK(vkBeginCommandBuffer(cmd, &begin_info));
    record(cmd);
    VK_CHECK(vkEndCommandBuffer(cmd));
    const VkSubmitInfo submit{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                              .pNext = nullptr,
                              .waitSemaphoreCount = 0,
                              .pWaitSemaphores = nullptr,
                              .pWaitDstStageMask = nullptr,
                              .commandBufferCount = 1,
                              .pCommandBuffers = &cmd,
                              .signalSemaphoreCount = 0,
                              .pSignalSemaphores = nullptr};
    VK_CHECK(vkQueueSubmit(queue_, 1, &submit, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(queue_));
    vkFreeCommandBuffers(device_, command_pool_, 1, &cmd);
}

void vulkan_backend::upload(const gpu_buffer& destination, const void* data, VkDeviceSize size)
{
    gpu_buffer staging = create_buffer(
        {.size = size,
         .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
         .required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT});
    std::memcpy(staging.mapped, data, static_cast<std::size_t>(size));
    submit_and_wait([&](VkCommandBuffer cmd) {
        const VkBufferCopy region{.srcOffset = 0, .dstOffset = 0, .size = size};
        vkCmdCopyBuffer(cmd, staging.buffer, destination.buffer, 1, &region);
        pipeline_barrier(
            cmd,
            {.src_stage = VK_PIPELINE_STAGE_TRANSFER_BIT,
             .src_access = VK_ACCESS_TRANSFER_WRITE_BIT,
             .dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
             .dst_access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                           VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT});
    });
    destroy_buffer(staging);
}

std::vector<uint8_t> vulkan_backend::download(const gpu_buffer& source)
{
    vkDeviceWaitIdle(device_);
    gpu_buffer staging = create_buffer(
        {.size = source.size,
         .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
         .required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
         .preferred = VK_MEMORY_PROPERTY_HOST_CACHED_BIT});
    submit_and_wait([&](VkCommandBuffer cmd) {
        pipeline_barrier(cmd,
                         {.src_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          .src_access = VK_ACCESS_SHADER_WRITE_BIT,
                          .dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT,
                          .dst_access = VK_ACCESS_TRANSFER_READ_BIT});
        const VkBufferCopy region{.srcOffset = 0, .dstOffset = 0, .size = source.size};
        vkCmdCopyBuffer(cmd, source.buffer, staging.buffer, 1, &region);
        pipeline_barrier(cmd,
                         {.src_stage = VK_PIPELINE_STAGE_TRANSFER_BIT,
                          .src_access = VK_ACCESS_TRANSFER_WRITE_BIT,
                          .dst_stage = VK_PIPELINE_STAGE_HOST_BIT,
                          .dst_access = VK_ACCESS_HOST_READ_BIT});
    });
    std::vector<uint8_t> bytes(static_cast<std::size_t>(source.size));
    std::memcpy(bytes.data(), staging.mapped, bytes.size());
    destroy_buffer(staging);
    return bytes;
}

void vulkan_backend::destroy_simulation_buffers()
{
    destroy_buffer(particle_buffer_);
    destroy_buffer(sorted_buffer_);
    destroy_buffer(grid_buffer_);
    destroy_buffer(bin_buffer_);
    destroy_buffer(sim_ubo_);
}

void vulkan_backend::load_simulation(const simulation_setup& setup)
{
    vkDeviceWaitIdle(device_);
    destroy_simulation_buffers();
    for (frame_resources& frame : frames_) {
        frame.timestamps_written = false;
    }

    particle_count_ = setup.particle_count;
    box_size_ = setup.box_size;
    scan_passes_ = setup.scan_passes;

    const VkDeviceSize particle_bytes = sizeof(particle) * setup.particle_count;
    constexpr VkBufferUsageFlags storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                           VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    particle_buffer_ = create_buffer({.size = particle_bytes,
                                      .usage = storage | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                      .required = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT});
    sorted_buffer_ = create_buffer({.size = particle_bytes,
                                    .usage = storage,
                                    .required = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT});
    grid_buffer_ = create_buffer({.size = sizeof(uint32_t) * setup.grid_init.size(),
                                  .usage = storage,
                                  .required = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT});
    bin_buffer_ = create_buffer({.size = sizeof(glm::uvec2) * setup.particle_count,
                                 .usage = storage,
                                 .required = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT});
    sim_ubo_ = create_buffer(
        {.size = sizeof(sim_params_gpu),
         .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
         .required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT});
    std::memcpy(sim_ubo_.mapped, &setup.params, sizeof(sim_params_gpu));

    upload(particle_buffer_, setup.particles.data(), particle_bytes);
    upload(grid_buffer_, setup.grid_init.data(), grid_buffer_.size);
    submit_and_wait([&](VkCommandBuffer cmd) {
        vkCmdFillBuffer(cmd, sorted_buffer_.buffer, 0, VK_WHOLE_SIZE, 0);
        vkCmdFillBuffer(cmd, bin_buffer_.buffer, 0, VK_WHOLE_SIZE, 0);
        pipeline_barrier(cmd,
                         {.src_stage = VK_PIPELINE_STAGE_TRANSFER_BIT,
                          .src_access = VK_ACCESS_TRANSFER_WRITE_BIT,
                          .dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          .dst_access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT});
    });
    write_compute_descriptors();
}

void vulkan_backend::write_compute_descriptors()
{
    // Ordered by binding number (binding::sim_params .. binding::bins).
    const std::array<VkBuffer, binding::compute_count> buffers = {sim_ubo_.buffer,
                                                                  particle_buffer_.buffer,
                                                                  sorted_buffer_.buffer,
                                                                  grid_buffer_.buffer,
                                                                  bin_buffer_.buffer};
    std::array<VkDescriptorBufferInfo, binding::compute_count> infos{};
    std::ranges::transform(buffers, infos.begin(), [](VkBuffer buffer) {
        return VkDescriptorBufferInfo{.buffer = buffer, .offset = 0, .range = VK_WHOLE_SIZE};
    });
    std::array<VkWriteDescriptorSet, binding::compute_count> writes{};
    uint32_t binding_index = 0;
    for (VkWriteDescriptorSet& write : writes) {
        write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                 .pNext = nullptr,
                 .dstSet = compute_set_,
                 .dstBinding = binding_index,
                 .dstArrayElement = 0,
                 .descriptorCount = 1,
                 .descriptorType = binding_index == binding::sim_params
                                       ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
                                       : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                 .pImageInfo = nullptr,
                 .pBufferInfo = &infos.at(binding_index),
                 .pTexelBufferView = nullptr};
        ++binding_index;
    }
    vkUpdateDescriptorSets(
        device_, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

// ---------------------------------------------------------------------------
// Simulation
// ---------------------------------------------------------------------------

void vulkan_backend::record_simulation(VkCommandBuffer cmd, uint32_t steps, neighbor_search search)
{
    const std::size_t variant = search == neighbor_search::brute_force ? 1 : 0;
    const uint32_t groups = group_count(particle_count_);

    // The previous frame's draw read the particle buffer as vertex input (WAR) and
    // the previous compute work wrote everything (RAW / WAW).
    pipeline_barrier(
        cmd,
        {.src_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
         .src_access = VK_ACCESS_SHADER_WRITE_BIT,
         .dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
         .dst_access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT});
    vkCmdBindDescriptorSets(
        cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compute_layout_, 0, 1, &compute_set_, 0, nullptr);
    auto dispatch = [&](VkPipeline pipeline, uint32_t group_total) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdDispatch(cmd, group_total, 1, 1);
        pipeline_barrier(cmd, k_compute_to_compute);
    };
    for (uint32_t step = 0; step < steps; ++step) {
        if (search == neighbor_search::uniform_grid) {
            dispatch(count_pipeline_, groups);
            for (const scan_pass& pass : scan_passes_) {
                vkCmdPushConstants(cmd,
                                   compute_layout_,
                                   VK_SHADER_STAGE_COMPUTE_BIT,
                                   0,
                                   sizeof(scan_params_gpu),
                                   &pass.params);
                dispatch(pass.kind == scan_pass_kind::blocks ? scan_blocks_pipeline_
                                                             : scan_add_pipeline_,
                         pass.group_count);
            }
        }
        dispatch(scatter_pipelines_.at(variant), groups);
        dispatch(density_pipelines_.at(variant), groups);
        dispatch(force_pipelines_.at(variant), groups);
    }
}

void vulkan_backend::simulate(uint32_t steps, neighbor_search search)
{
    vkDeviceWaitIdle(device_);
    submit_and_wait([&](VkCommandBuffer cmd) { record_simulation(cmd, steps, search); });
}

std::vector<particle> vulkan_backend::read_particles()
{
    const std::vector<uint8_t> bytes = download(particle_buffer_);
    std::vector<particle> particles(particle_count_);
    std::memcpy(particles.data(), bytes.data(), particles.size() * sizeof(particle));
    return particles;
}

std::vector<particle> vulkan_backend::read_sorted_particles()
{
    const std::vector<uint8_t> bytes = download(sorted_buffer_);
    std::vector<particle> particles(particle_count_);
    std::memcpy(particles.data(), bytes.data(), particles.size() * sizeof(particle));
    return particles;
}

std::vector<uint32_t> vulkan_backend::read_grid()
{
    const std::vector<uint8_t> bytes = download(grid_buffer_);
    std::vector<uint32_t> grid(bytes.size() / sizeof(uint32_t));
    std::memcpy(grid.data(), bytes.data(), grid.size() * sizeof(uint32_t));
    return grid;
}

void vulkan_backend::wait_idle()
{
    vkDeviceWaitIdle(device_);
}

// ---------------------------------------------------------------------------
// Frame
// ---------------------------------------------------------------------------

void vulkan_backend::render_frame(const frame_input& input)
{
    frame_resources& frame = frames_.at(current_frame_);
    VK_CHECK(vkWaitForFences(device_, 1, &frame.fence, VK_TRUE, k_no_timeout));
    read_frame_timestamps(frame);
    if (!ensure_swapchain()) {
        return;
    }

    uint32_t image_index = 0;
    const VkResult acquired = vkAcquireNextImageKHR(
        device_, swapchain_, k_no_timeout, frame.image_available, VK_NULL_HANDLE, &image_index);
    if (acquired == VK_ERROR_OUT_OF_DATE_KHR) {
        swapchain_dirty_ = true;
        return;
    }
    if (acquired != VK_SUBOPTIMAL_KHR) {
        VK_CHECK(acquired);
    }
    VK_CHECK(vkResetFences(device_, 1, &frame.fence));

    record_frame(frame, input, image_index);
    submit_and_present(frame, image_index);
    if (capture_pending_) {
        finish_capture(frame);
    }
    current_frame_ = (current_frame_ + 1) % frames_in_flight;
}

void vulkan_backend::read_frame_timestamps(frame_resources& frame)
{
    if (!frame.timestamps_written) {
        return;
    }
    std::array<uint64_t, timestamps_per_frame> timestamps{};
    if (vkGetQueryPoolResults(device_,
                              query_pool_,
                              current_frame_ * timestamps_per_frame,
                              timestamps_per_frame,
                              sizeof(timestamps),
                              timestamps.data(),
                              sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
        const double ns = static_cast<double>(timestamps.back() - timestamps.front()) *
                          device_properties_.limits.timestampPeriod;
        last_timing_ = {.simulation_ms = ns * k_milliseconds_per_nanosecond,
                        .steps = frame.timed_steps};
    }
    frame.timestamps_written = false;
}

bool vulkan_backend::ensure_swapchain()
{
    int width = 0;
    int height = 0;
    window_.framebuffer_size(width, height);
    if (width <= 0 || height <= 0) {
        return false; // minimised
    }
    bool rotated = false;
    if (swapchain_ != VK_NULL_HANDLE) {
        // A 180 degree turn changes neither the window size nor the result codes,
        // so the transform is polled.
        VkSurfaceCapabilitiesKHR capabilities; // filled by the call below
        VK_CHECK(
            vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_device_, surface_, &capabilities));
        rotated = choose_transform(capabilities) != swapchain_transform_;
    }
    const VkExtent2D display = display_extent();
    if (swapchain_dirty_ || swapchain_ == VK_NULL_HANDLE || rotated ||
        std::cmp_not_equal(display.width, width) || std::cmp_not_equal(display.height, height)) {
        recreate_swapchain();
    }
    return swapchain_ != VK_NULL_HANDLE;
}

VkExtent2D vulkan_backend::display_extent() const
{
    if (quarter_turns(swapchain_transform_) % 2 != 0) {
        return {.width = swapchain_extent_.height, .height = swapchain_extent_.width};
    }
    return swapchain_extent_;
}

void vulkan_backend::record_frame(frame_resources& frame,
                                  const frame_input& input,
                                  uint32_t image_index)
{
    const VkExtent2D display = display_extent();
    const frame_params_gpu frame_params =
        make_frame_params(graphics_api::vulkan,
                          input,
                          box_size_,
                          {static_cast<int>(display.width), static_cast<int>(display.height)},
                          quarter_turns(swapchain_transform_));
    std::memcpy(frame.frame_ubo.mapped, &frame_params, sizeof(frame_params));

    VkCommandBuffer cmd = frame.command_buffer;
    VK_CHECK(vkResetCommandBuffer(cmd, 0));
    const VkCommandBufferBeginInfo begin_info{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                              .pNext = nullptr,
                                              .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                                              .pInheritanceInfo = nullptr};
    VK_CHECK(vkBeginCommandBuffer(cmd, &begin_info));

    if (input.substeps > 0) {
        const bool timed = query_pool_ != VK_NULL_HANDLE;
        const uint32_t first_query = current_frame_ * timestamps_per_frame;
        if (timed) {
            vkCmdResetQueryPool(cmd, query_pool_, first_query, timestamps_per_frame);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool_, first_query);
        }
        record_simulation(cmd, input.substeps, input.search);
        if (timed) {
            vkCmdWriteTimestamp(
                cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pool_, first_query + 1);
            frame.timestamps_written = true;
            frame.timed_steps = input.substeps;
        }
    }
    // Compute writes -> vertex attribute reads of the particle buffer.
    pipeline_barrier(cmd,
                     {.src_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                      .src_access = VK_ACCESS_SHADER_WRITE_BIT,
                      .dst_stage = VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                      .dst_access = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT});
    record_draw(cmd, frame, image_index);

    capture_pending_ = input.capture && capture_supported_;
    if (capture_pending_) {
        record_capture(cmd, image_index);
    }
    VK_CHECK(vkEndCommandBuffer(cmd));
}

void vulkan_backend::record_draw(VkCommandBuffer cmd,
                                 const frame_resources& frame,
                                 uint32_t image_index)
{
    const std::array<VkClearValue, 2> clear_values = {
        VkClearValue{.color = {.float32 = {k_clear_color.x,
                                           k_clear_color.y,
                                           k_clear_color.z,
                                           k_clear_color.w}}},
        VkClearValue{.depthStencil = {.depth = 1.0F, .stencil = 0}}};
    const VkRect2D area{.offset = {.x = 0, .y = 0}, .extent = swapchain_extent_};
    const VkRenderPassBeginInfo pass_info{.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                                          .pNext = nullptr,
                                          .renderPass = render_pass_,
                                          .framebuffer = framebuffers_.at(image_index),
                                          .renderArea = area,
                                          .clearValueCount =
                                              static_cast<uint32_t>(clear_values.size()),
                                          .pClearValues = clear_values.data()};
    vkCmdBeginRenderPass(cmd, &pass_info, VK_SUBPASS_CONTENTS_INLINE);

    const VkViewport viewport{.x = 0.0F,
                              .y = 0.0F,
                              .width = static_cast<float>(swapchain_extent_.width),
                              .height = static_cast<float>(swapchain_extent_.height),
                              .minDepth = 0.0F,
                              .maxDepth = 1.0F};
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    vkCmdSetScissor(cmd, 0, 1, &area);
    vkCmdBindDescriptorSets(cmd,
                            VK_PIPELINE_BIND_POINT_GRAPHICS,
                            graphics_layout_,
                            0,
                            1,
                            &frame.graphics_set,
                            0,
                            nullptr);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, box_pipeline_);
    vkCmdDraw(cmd, k_box_vertex_count, 1, 0, 0);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, particle_pipeline_);
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &particle_buffer_.buffer, &offset);
    vkCmdDraw(cmd, k_quad_vertex_count, particle_count_, 0, 0);

    vkCmdEndRenderPass(cmd);
}

void vulkan_backend::record_capture(VkCommandBuffer cmd, uint32_t image_index)
{
    const VkDeviceSize bytes =
        VkDeviceSize{swapchain_extent_.width} * swapchain_extent_.height * k_rgba_channels;
    if (capture_buffer_.size != bytes) {
        vkDeviceWaitIdle(device_);
        destroy_buffer(capture_buffer_);
        capture_buffer_ = create_buffer(
            {.size = bytes,
             .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
             .required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
             .preferred = VK_MEMORY_PROPERTY_HOST_CACHED_BIT});
    }
    const auto& image = swapchain_images_.at(image_index);
    const VkImageMemoryBarrier to_transfer{.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                           .pNext = nullptr,
                                           .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                           .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                                           .oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                                           .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                           .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                           .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                           .image = image,
                                           .subresourceRange = k_color_range};
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0,
                         0,
                         nullptr,
                         0,
                         nullptr,
                         1,
                         &to_transfer);
    const VkBufferImageCopy region{.bufferOffset = 0,
                                   .bufferRowLength = 0,
                                   .bufferImageHeight = 0,
                                   .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                                        .mipLevel = 0,
                                                        .baseArrayLayer = 0,
                                                        .layerCount = 1},
                                   .imageOffset = {.x = 0, .y = 0, .z = 0},
                                   .imageExtent = {.width = swapchain_extent_.width,
                                                   .height = swapchain_extent_.height,
                                                   .depth = 1}};
    vkCmdCopyImageToBuffer(
        cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, capture_buffer_.buffer, 1, &region);
    const VkImageMemoryBarrier to_present{.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                          .pNext = nullptr,
                                          .srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
                                          .dstAccessMask = 0,
                                          .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                          .newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                                          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                          .image = image,
                                          .subresourceRange = k_color_range};
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                         0,
                         0,
                         nullptr,
                         0,
                         nullptr,
                         1,
                         &to_present);
    pipeline_barrier(cmd,
                     {.src_stage = VK_PIPELINE_STAGE_TRANSFER_BIT,
                      .src_access = VK_ACCESS_TRANSFER_WRITE_BIT,
                      .dst_stage = VK_PIPELINE_STAGE_HOST_BIT,
                      .dst_access = VK_ACCESS_HOST_READ_BIT});
}

void vulkan_backend::submit_and_present(frame_resources& frame, uint32_t image_index)
{
    const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSemaphore render_finished = render_finished_.at(image_index);
    const VkSubmitInfo submit{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                              .pNext = nullptr,
                              .waitSemaphoreCount = 1,
                              .pWaitSemaphores = &frame.image_available,
                              .pWaitDstStageMask = &wait_stage,
                              .commandBufferCount = 1,
                              .pCommandBuffers = &frame.command_buffer,
                              .signalSemaphoreCount = 1,
                              .pSignalSemaphores = &render_finished};
    VK_CHECK(vkQueueSubmit(queue_, 1, &submit, frame.fence));

    const VkPresentInfoKHR present{.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
                                   .pNext = nullptr,
                                   .waitSemaphoreCount = 1,
                                   .pWaitSemaphores = &render_finished,
                                   .swapchainCount = 1,
                                   .pSwapchains = &swapchain_,
                                   .pImageIndices = &image_index,
                                   .pResults = nullptr};
    const VkResult presented = vkQueuePresentKHR(queue_, &present);
    // SUBOPTIMAL is not acted on: size and transform changes are detected in
    // ensure_swapchain(), and on Android SUBOPTIMAL also reports a transform the
    // swapchain deliberately does not use (recreating would not help).
    if (presented == VK_ERROR_OUT_OF_DATE_KHR) {
        swapchain_dirty_ = true;
    }
    else if (presented != VK_SUBOPTIMAL_KHR) {
        VK_CHECK(presented);
    }
}

void vulkan_backend::finish_capture(const frame_resources& frame)
{
    VK_CHECK(vkWaitForFences(device_, 1, &frame.fence, VK_TRUE, k_no_timeout));
    capture_pending_ = false;
    capture_.width = static_cast<int>(swapchain_extent_.width);
    capture_.height = static_cast<int>(swapchain_extent_.height);
    capture_.rgba.resize(static_cast<std::size_t>(capture_buffer_.size));
    std::memcpy(capture_.rgba.data(), capture_buffer_.mapped, capture_.rgba.size());

    const bool bgra = surface_format_.format == VK_FORMAT_B8G8R8A8_UNORM ||
                      surface_format_.format == VK_FORMAT_B8G8R8A8_SRGB;
    const std::span<uint8_t> bytes(capture_.rgba);
    for (std::size_t offset = 0; offset + k_rgba_channels <= bytes.size();
         offset += k_rgba_channels) {
        const std::span<uint8_t, k_rgba_channels> texel =
            bytes.subspan(offset).first<k_rgba_channels>();
        std::array<uint8_t, k_rgba_channels> pixel{};
        std::ranges::copy(texel, pixel.begin());
        if (bgra) {
            std::swap(std::get<0>(pixel), std::get<2>(pixel));
        }
        pixel.back() = k_opaque_alpha;
        std::ranges::copy(pixel, texel.begin());
    }
    // Undo the pre-rotation so the file shows what is on screen.
    capture_ = rotate_clockwise(capture_, -quarter_turns(swapchain_transform_));
}

} // namespace sph
