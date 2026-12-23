#pragma once

#include <android/asset_manager.h>
#include <android/native_window.h>
#include <vulkan/vulkan.h>

#include <cstdint>
#include <vector>

namespace hpd {

struct BufferResource {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
};

struct ImageResource {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
};

class VulkanContext {
public:
    static constexpr uint32_t kMaxFramesInFlight = 2;

    bool Init(ANativeWindow* window, AAssetManager* assets);
    void Shutdown();
    bool RecreateSwapchain(ANativeWindow* window);
    bool SwapchainNeedsRecreate(ANativeWindow* window) const;

    uint32_t FindMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags props) const;
    bool CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags memProps, BufferResource& out, bool persistentMap = false) const;
    void DestroyBuffer(BufferResource& buf) const;
    bool CreateImage(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags aspect, ImageResource& out, uint32_t mipLevels = 1) const;
    void DestroyImage(ImageResource& img) const;
    VkShaderModule LoadShaderModule(const char* assetPath) const;

    VkInstance Instance() const { return instance_; }
    AAssetManager* Assets() const { return assets_; }
    VkPhysicalDevice PhysicalDevice() const { return physicalDevice_; }
    VkDevice Device() const { return device_; }
    VkQueue GraphicsQueue() const { return graphicsQueue_; }
    uint32_t GraphicsFamily() const { return graphicsFamily_; }
    VkCommandPool CommandPool() const { return commandPool_; }
    VkSwapchainKHR Swapchain() const { return swapchain_; }
    VkFormat SwapchainFormat() const { return swapchainFormat_; }
    VkExtent2D SwapchainExtent() const { return swapchainExtent_; }
    const std::vector<VkImageView>& SwapchainViews() const { return swapchainViews_; }
    const std::vector<VkImage>& SwapchainImages() const { return swapchainImages_; }
    VkFormat DepthFormat() const { return depthFormat_; }
    VkSurfaceTransformFlagBitsKHR CurrentTransform() const { return currentTransform_; }

    bool BeginFrame(uint32_t& outImageIndex, VkCommandBuffer& outCmd);
    void EndFrame(uint32_t imageIndex);

    void TransitionImage(VkCommandBuffer cmd, VkImage img, VkImageAspectFlags aspect,
                         VkImageLayout oldLayout, VkImageLayout newLayout,
                         VkAccessFlags srcAccess, VkAccessFlags dstAccess,
                         VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage) const;

    uint32_t CurrentFrame() const { return currentFrame_; }

private:
    bool CreateSwapchainInternal(ANativeWindow* window);
    void DestroySwapchainInternal();

    AAssetManager* assets_ = nullptr;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue graphicsQueue_ = VK_NULL_HANDLE;
    uint32_t graphicsFamily_ = 0;

    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat swapchainFormat_ = VK_FORMAT_R8G8B8A8_UNORM;
    VkFormat depthFormat_ = VK_FORMAT_D32_SFLOAT;
    VkExtent2D swapchainExtent_{};
    VkSurfaceTransformFlagBitsKHR currentTransform_ = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    uint32_t windowW_ = 0;
    uint32_t windowH_ = 0;
    mutable bool swapchainDirty_ = false;
    mutable uint32_t frameCheckCounter_ = 0;
    std::vector<VkImage> swapchainImages_;
    std::vector<VkImageView> swapchainViews_;

    VkCommandPool commandPool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmdBuffers_[kMaxFramesInFlight]{};
    VkSemaphore imageAvailable_[kMaxFramesInFlight]{};
    VkSemaphore renderFinished_[kMaxFramesInFlight]{};
    VkFence inFlightFences_[kMaxFramesInFlight]{};
    uint32_t currentFrame_ = 0;
};

} // namespace hpd
