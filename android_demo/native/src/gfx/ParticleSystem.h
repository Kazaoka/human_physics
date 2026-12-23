#pragma once

#include <cstdint>
#include <vector>

#include "bridge/SimulationBridge.h"
#include "gfx/VulkanContext.h"

namespace hpd {

struct alignas(16) GpuParticle {
    float pos[3];
    float life;
    float vel[3];
    float size;
    float color[4];
};

class ParticleSystem {
public:
    static constexpr uint32_t kMaxParticles = 4096;

    bool Init(VulkanContext& ctx, VkRenderPass hdrRenderPass);
    void Shutdown(VulkanContext& ctx);

    void EmitEvents(const std::vector<ParticleEmitEvent>& events);
    void DispatchUpdate(VkCommandBuffer cmd, float dt, float simTime);
    void Draw(VkCommandBuffer cmd, const Mat4& viewProj);

private:
    float Rand01();

    BufferResource particleBuf_{};
    VkDescriptorSetLayout descLayout_ = VK_NULL_HANDLE;
    VkDescriptorPool descPool_ = VK_NULL_HANDLE;
    VkDescriptorSet descSet_ = VK_NULL_HANDLE;

    VkPipelineLayout compLayout_ = VK_NULL_HANDLE;
    VkPipeline compPipeline_ = VK_NULL_HANDLE;

    VkPipelineLayout gfxLayout_ = VK_NULL_HANDLE;
    VkPipeline gfxPipeline_ = VK_NULL_HANDLE;

    uint32_t writeCursor_ = 0;
    uint32_t rng_ = 0x9E3779B9u;
    float activeTimer_ = 0.0f; // skips compute dispatch + barrier + 4096-vert draw when all particles are dead!
};

} // namespace hpd
