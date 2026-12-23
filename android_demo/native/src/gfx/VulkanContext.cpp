#include "gfx/VulkanContext.h"

#include <android/log.h>
#include <algorithm>
#include <cstring>

#define HPD_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "HPD", __VA_ARGS__)
#define HPD_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "HPD", __VA_ARGS__)

namespace hpd {

bool VulkanContext::Init(ANativeWindow* window, AAssetManager* assets) {
    assets_ = assets;

    VkApplicationInfo appInfo{};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "HumanPhysicsDemo";
    appInfo.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    appInfo.pEngineName = "HPD";
    appInfo.engineVersion = VK_MAKE_VERSION(0, 1, 0);
    appInfo.apiVersion = VK_API_VERSION_1_1;

    const char* instExts[] = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_KHR_ANDROID_SURFACE_EXTENSION_NAME,
    };

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &appInfo;
    ici.enabledExtensionCount = 2;
    ici.ppEnabledExtensionNames = instExts;
    if (vkCreateInstance(&ici, nullptr, &instance_) != VK_SUCCESS) {
        HPD_LOGE("vkCreateInstance failed");
        return false;
    }

    VkAndroidSurfaceCreateInfoKHR sci{};
    sci.sType = VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR;
    sci.window = window;
    if (vkCreateAndroidSurfaceKHR(instance_, &sci, nullptr, &surface_) != VK_SUCCESS) {
        HPD_LOGE("vkCreateAndroidSurfaceKHR failed");
        return false;
    }

    uint32_t devCount = 0;
    vkEnumeratePhysicalDevices(instance_, &devCount, nullptr);
    if (devCount == 0) {
        HPD_LOGE("No Vulkan physical devices found");
        return false;
    }
    std::vector<VkPhysicalDevice> devs(devCount);
    vkEnumeratePhysicalDevices(instance_, &devCount, devs.data());
    physicalDevice_ = devs[0];

    uint32_t qCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice_, &qCount, nullptr);
    std::vector<VkQueueFamilyProperties> qProps(qCount);
    vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice_, &qCount, qProps.data());
    bool foundQ = false;
    for (uint32_t i = 0; i < qCount; ++i) {
        VkBool32 present = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(physicalDevice_, i, surface_, &present);
        if ((qProps[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
            (qProps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && present) {
            graphicsFamily_ = i;
            foundQ = true;
            break;
        }
    }
    if (!foundQ) {
        for (uint32_t i = 0; i < qCount; ++i) {
            VkBool32 present = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(physicalDevice_, i, surface_, &present);
            if ((qProps[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && present) {
                graphicsFamily_ = i;
                foundQ = true;
                break;
            }
        }
    }
    if (!foundQ) {
        HPD_LOGE("No suitable graphics+present queue family");
        return false;
    }

    const float qPriority = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = graphicsFamily_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &qPriority;

    const char* devExts[] = { VK_KHR_SWAPCHAIN_EXTENSION_NAME };
    VkPhysicalDeviceFeatures feats{};
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = devExts;
    dci.pEnabledFeatures = &feats;

    if (vkCreateDevice(physicalDevice_, &dci, nullptr, &device_) != VK_SUCCESS) {
        HPD_LOGE("vkCreateDevice failed");
        return false;
    }
    vkGetDeviceQueue(device_, graphicsFamily_, 0, &graphicsQueue_);

    // Choose depth format
    depthFormat_ = VK_FORMAT_D32_SFLOAT;
    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(physicalDevice_, depthFormat_, &fp);
    if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) {
        depthFormat_ = VK_FORMAT_D24_UNORM_S8_UINT;
    }

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = graphicsFamily_;
    if (vkCreateCommandPool(device_, &cpci, nullptr, &commandPool_) != VK_SUCCESS) {
        HPD_LOGE("vkCreateCommandPool failed");
        return false;
    }

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = commandPool_;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = kMaxFramesInFlight;
    vkAllocateCommandBuffers(device_, &cbai, cmdBuffers_);

    VkSemaphoreCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        vkCreateSemaphore(device_, &smci, nullptr, &imageAvailable_[i]);
        vkCreateSemaphore(device_, &smci, nullptr, &renderFinished_[i]);
        vkCreateFence(device_, &fci, nullptr, &inFlightFences_[i]);
    }

    if (!CreateSwapchainInternal(window)) {
        return false;
    }
    HPD_LOGI("VulkanContext initialized (%ux%u)", swapchainExtent_.width, swapchainExtent_.height);
    return true;
}

bool VulkanContext::CreateSwapchainInternal(ANativeWindow* window) {
    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physicalDevice_, surface_, &caps);

    uint32_t fmtCount = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice_, surface_, &fmtCount, nullptr);
    std::vector<VkSurfaceFormatKHR> fmts(fmtCount);
    vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice_, surface_, &fmtCount, fmts.data());
    VkSurfaceFormatKHR chosen = fmts[0];
    for (const auto& f : fmts) {
        if (f.format == VK_FORMAT_R8G8B8A8_UNORM && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            chosen = f;
            break;
        }
    }
    swapchainFormat_ = chosen.format;

    windowW_ = static_cast<uint32_t>(std::max(1, ANativeWindow_getWidth(window)));
    windowH_ = static_cast<uint32_t>(std::max(1, ANativeWindow_getHeight(window)));

    VkExtent2D extent = caps.currentExtent;
    const bool curValid = (extent.width != UINT32_MAX && extent.width > 0 && extent.height > 0);
    const bool winPortrait = (windowH_ > windowW_);
    const bool curPortrait = (extent.height > extent.width);
    if (!curValid || (winPortrait != curPortrait && windowW_ > 1 && windowH_ > 1)) {
        // Match logical ANativeWindow orientation when preTransform is IDENTITY (prevents portrait/landscape stretch!)
        extent.width = windowW_;
        extent.height = windowH_;
    }
    extent.width = std::clamp(extent.width, caps.minImageExtent.width, caps.maxImageExtent.width);
    extent.height = std::clamp(extent.height, caps.minImageExtent.height, caps.maxImageExtent.height);
    swapchainExtent_ = extent;

    uint32_t imgCount = std::max(caps.minImageCount + 1, 3u);
    if (caps.maxImageCount > 0 && imgCount > caps.maxImageCount) imgCount = caps.maxImageCount;

    VkSwapchainCreateInfoKHR ci{};
    ci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    ci.surface = surface_;
    ci.minImageCount = imgCount;
    ci.imageFormat = chosen.format;
    ci.imageColorSpace = chosen.colorSpace;
    ci.imageExtent = extent;
    ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.preTransform = (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR)
                          ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR
                          : caps.currentTransform;
    currentTransform_ = caps.currentTransform;
    HPD_LOGI("Swapchain: fmt=%d extent=%ux%u win=%ux%u curExt=%ux%u currentXform=%u chosenXform=%u",
             static_cast<int>(chosen.format), extent.width, extent.height,
             windowW_, windowH_, caps.currentExtent.width, caps.currentExtent.height,
             static_cast<unsigned>(caps.currentTransform), static_cast<unsigned>(ci.preTransform));
    if (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) {
        ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    } else if (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR) {
        ci.compositeAlpha = VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    } else {
        ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    }
    ci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    ci.clipped = VK_TRUE;

    if (vkCreateSwapchainKHR(device_, &ci, nullptr, &swapchain_) != VK_SUCCESS) {
        if (curValid && (extent.width != caps.currentExtent.width || extent.height != caps.currentExtent.height)) {
            ci.imageExtent = caps.currentExtent;
            swapchainExtent_ = caps.currentExtent;
            if (vkCreateSwapchainKHR(device_, &ci, nullptr, &swapchain_) != VK_SUCCESS) {
                HPD_LOGE("vkCreateSwapchainKHR fallback failed");
                return false;
            }
        } else {
            HPD_LOGE("vkCreateSwapchainKHR failed");
            return false;
        }
    }
    swapchainDirty_ = false;

    uint32_t scCount = 0;
    vkGetSwapchainImagesKHR(device_, swapchain_, &scCount, nullptr);
    swapchainImages_.resize(scCount);
    vkGetSwapchainImagesKHR(device_, swapchain_, &scCount, swapchainImages_.data());

    swapchainViews_.resize(scCount);
    for (uint32_t i = 0; i < scCount; ++i) {
        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = swapchainImages_[i];
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = swapchainFormat_;
        ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        ivci.subresourceRange.levelCount = 1;
        ivci.subresourceRange.layerCount = 1;
        vkCreateImageView(device_, &ivci, nullptr, &swapchainViews_[i]);
    }
    return true;
}

void VulkanContext::DestroySwapchainInternal() {
    for (VkImageView v : swapchainViews_) {
        if (v != VK_NULL_HANDLE) vkDestroyImageView(device_, v, nullptr);
    }
    swapchainViews_.clear();
    swapchainImages_.clear();
    if (swapchain_ != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(device_, swapchain_, nullptr);
        swapchain_ = VK_NULL_HANDLE;
    }
}

bool VulkanContext::RecreateSwapchain(ANativeWindow* window) {
    if (!device_ || !window) return false;
    vkDeviceWaitIdle(device_);
    DestroySwapchainInternal();
    return CreateSwapchainInternal(window);
}

bool VulkanContext::SwapchainNeedsRecreate(ANativeWindow* window) const {
    if (!device_ || !window || swapchain_ == VK_NULL_HANDLE) return true;
    if (swapchainDirty_) return true;
    const uint32_t w = static_cast<uint32_t>(std::max(1, ANativeWindow_getWidth(window)));
    const uint32_t h = static_cast<uint32_t>(std::max(1, ANativeWindow_getHeight(window)));
    if (w != windowW_ || h != windowH_) return true;
    // Periodically double-check SurfaceCapabilities in case SurfaceFlinger updated asynchronously after CONFIG_CHANGED
    if ((++frameCheckCounter_ % 20) == 0 && surface_ != VK_NULL_HANDLE) {
        VkSurfaceCapabilitiesKHR caps{};
        if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physicalDevice_, surface_, &caps) == VK_SUCCESS) {
            const bool curValid = (caps.currentExtent.width != UINT32_MAX && caps.currentExtent.width > 0 && caps.currentExtent.height > 0);
            if (curValid) {
                const bool winPortrait = (h > w);
                const bool curPortrait = (caps.currentExtent.height > caps.currentExtent.width);
                if (winPortrait == curPortrait &&
                    (caps.currentExtent.width != swapchainExtent_.width || caps.currentExtent.height != swapchainExtent_.height)) {
                    return true;
                }
            }
        }
    }
    return false;
}

void VulkanContext::Shutdown() {
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
        DestroySwapchainInternal();
        for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
            if (imageAvailable_[i]) vkDestroySemaphore(device_, imageAvailable_[i], nullptr);
            if (renderFinished_[i]) vkDestroySemaphore(device_, renderFinished_[i], nullptr);
            if (inFlightFences_[i]) vkDestroyFence(device_, inFlightFences_[i], nullptr);
            imageAvailable_[i] = VK_NULL_HANDLE;
            renderFinished_[i] = VK_NULL_HANDLE;
            inFlightFences_[i] = VK_NULL_HANDLE;
        }
        if (commandPool_) {
            vkDestroyCommandPool(device_, commandPool_, nullptr);
            commandPool_ = VK_NULL_HANDLE;
        }
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (surface_ != VK_NULL_HANDLE && instance_ != VK_NULL_HANDLE) {
        vkDestroySurfaceKHR(instance_, surface_, nullptr);
        surface_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
}

uint32_t VulkanContext::FindMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags props) const {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(physicalDevice_, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((typeFilter & (1u << i)) && ((mp.memoryTypes[i].propertyFlags & props) == props)) {
            return i;
        }
    }
    return 0;
}

bool VulkanContext::CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags memProps, BufferResource& out, bool persistentMap) const {
    DestroyBuffer(out);
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(device_, &bci, nullptr, &out.buffer) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, out.buffer, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = FindMemoryType(req.memoryTypeBits, memProps);
    if (vkAllocateMemory(device_, &mai, nullptr, &out.memory) != VK_SUCCESS) {
        vkDestroyBuffer(device_, out.buffer, nullptr);
        out.buffer = VK_NULL_HANDLE;
        return false;
    }
    vkBindBufferMemory(device_, out.buffer, out.memory, 0);
    out.size = size;
    if (persistentMap) {
        vkMapMemory(device_, out.memory, 0, size, 0, &out.mapped);
    }
    return true;
}

void VulkanContext::DestroyBuffer(BufferResource& buf) const {
    if (!device_) return;
    if (buf.mapped && buf.memory) {
        vkUnmapMemory(device_, buf.memory);
        buf.mapped = nullptr;
    }
    if (buf.buffer) {
        vkDestroyBuffer(device_, buf.buffer, nullptr);
        buf.buffer = VK_NULL_HANDLE;
    }
    if (buf.memory) {
        vkFreeMemory(device_, buf.memory, nullptr);
        buf.memory = VK_NULL_HANDLE;
    }
    buf.size = 0;
}

bool VulkanContext::CreateImage(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags aspect, ImageResource& out, uint32_t mipLevels) const {
    DestroyImage(out);
    if (mipLevels == 0) mipLevels = 1;
    VkImageCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = {w, h, 1};
    ci.mipLevels = mipLevels;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(device_, &ci, nullptr, &out.image) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device_, out.image, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (vkAllocateMemory(device_, &mai, nullptr, &out.memory) != VK_SUCCESS) {
        vkDestroyImage(device_, out.image, nullptr);
        out.image = VK_NULL_HANDLE;
        return false;
    }
    vkBindImageMemory(device_, out.image, out.memory, 0);

    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = out.image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = fmt;
    ivci.subresourceRange.aspectMask = aspect;
    ivci.subresourceRange.levelCount = mipLevels;
    ivci.subresourceRange.layerCount = 1;
    if (vkCreateImageView(device_, &ivci, nullptr, &out.view) != VK_SUCCESS) {
        DestroyImage(out);
        return false;
    }
    out.format = fmt;
    out.width = w;
    out.height = h;
    return true;
}

void VulkanContext::DestroyImage(ImageResource& img) const {
    if (!device_) return;
    if (img.view) { vkDestroyImageView(device_, img.view, nullptr); img.view = VK_NULL_HANDLE; }
    if (img.image) { vkDestroyImage(device_, img.image, nullptr); img.image = VK_NULL_HANDLE; }
    if (img.memory) { vkFreeMemory(device_, img.memory, nullptr); img.memory = VK_NULL_HANDLE; }
    img.width = img.height = 0;
}

VkShaderModule VulkanContext::LoadShaderModule(const char* assetPath) const {
    if (!assets_) return VK_NULL_HANDLE;
    AAsset* asset = AAssetManager_open(assets_, assetPath, AASSET_MODE_BUFFER);
    if (!asset) {
        HPD_LOGE("Failed to open shader asset: %s", assetPath);
        return VK_NULL_HANDLE;
    }
    const size_t sz = static_cast<size_t>(AAsset_getLength(asset));
    std::vector<uint8_t> bytes(sz);
    AAsset_read(asset, bytes.data(), sz);
    AAsset_close(asset);

    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = sz;
    ci.pCode = reinterpret_cast<const uint32_t*>(bytes.data());
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device_, &ci, nullptr, &mod) != VK_SUCCESS) {
        HPD_LOGE("vkCreateShaderModule failed: %s", assetPath);
        return VK_NULL_HANDLE;
    }
    return mod;
}

bool VulkanContext::BeginFrame(uint32_t& outImageIndex, VkCommandBuffer& outCmd) {
    vkWaitForFences(device_, 1, &inFlightFences_[currentFrame_], VK_TRUE, UINT64_MAX);
    const VkResult res = vkAcquireNextImageKHR(
        device_, swapchain_, UINT64_MAX, imageAvailable_[currentFrame_], VK_NULL_HANDLE, &outImageIndex);
    if (res == VK_ERROR_OUT_OF_DATE_KHR) {
        HPD_LOGE("vkAcquireNextImageKHR: OUT_OF_DATE");
        swapchainDirty_ = true;
        return false;
    }
    if (res != VK_SUCCESS && res != VK_SUBOPTIMAL_KHR) {
        HPD_LOGE("vkAcquireNextImageKHR failed: %d", static_cast<int>(res));
        return false;
    }

    vkResetFences(device_, 1, &inFlightFences_[currentFrame_]);
    outCmd = cmdBuffers_[currentFrame_];
    vkResetCommandBuffer(outCmd, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(outCmd, &bi);
    return true;
}

void VulkanContext::EndFrame(uint32_t imageIndex) {
    VkCommandBuffer cmd = cmdBuffers_[currentFrame_];
    const VkResult endRes = vkEndCommandBuffer(cmd);
    if (endRes != VK_SUCCESS) HPD_LOGE("vkEndCommandBuffer failed: %d", static_cast<int>(endRes));

    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &imageAvailable_[currentFrame_];
    si.pWaitDstStageMask = &waitStage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &renderFinished_[currentFrame_];
    const VkResult subRes = vkQueueSubmit(graphicsQueue_, 1, &si, inFlightFences_[currentFrame_]);
    if (subRes != VK_SUCCESS) HPD_LOGE("vkQueueSubmit failed: %d", static_cast<int>(subRes));

    VkPresentInfoKHR pi{};
    pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &renderFinished_[currentFrame_];
    pi.swapchainCount = 1;
    pi.pSwapchains = &swapchain_;
    pi.pImageIndices = &imageIndex;
    const VkResult preRes = vkQueuePresentKHR(graphicsQueue_, &pi);
    if (preRes == VK_ERROR_OUT_OF_DATE_KHR) {
        swapchainDirty_ = true;
    } else if (preRes != VK_SUCCESS && preRes != VK_SUBOPTIMAL_KHR) {
        HPD_LOGE("vkQueuePresentKHR failed: %d", static_cast<int>(preRes));
    }

    currentFrame_ = (currentFrame_ + 1) % kMaxFramesInFlight;
}

void VulkanContext::TransitionImage(VkCommandBuffer cmd, VkImage img, VkImageAspectFlags aspect,
                                    VkImageLayout oldLayout, VkImageLayout newLayout,
                                    VkAccessFlags srcAccess, VkAccessFlags dstAccess,
                                    VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage) const {
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask = srcAccess;
    b.dstAccessMask = dstAccess;
    b.oldLayout = oldLayout;
    b.newLayout = newLayout;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange.aspectMask = aspect;
    b.subresourceRange.levelCount = 1;
    b.subresourceRange.layerCount = 1;
    vkCmdPipelineBarrier(cmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &b);
}

} // namespace hpd
