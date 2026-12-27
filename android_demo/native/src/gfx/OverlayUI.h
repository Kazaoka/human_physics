#pragma once

#include <cstdint>
#include <vector>

#include "gfx/VulkanContext.h"
#include "platform/InputHandler.h"

namespace hpd {

struct UIVertex {
    float x, y;
    float r, g, b, a;
};

struct OverlayState {
    int agentCount = 3;
    bool runOn = false;
    int locoMode = 0; // 0=Walk ("RUN"), 1=Jog ("JOG"), 2=Sprint ("SPR")
    bool xrayOn = false;
    bool xmasOn = false;
    bool nwyrOn = false;
    bool iceOn = false;
    bool tiltOn = false;
    bool slowMoOn = false;
    Vec2 lockScreenPos{0.5f, 0.5f};
    bool hasLock = false;
};

class OverlayUI {
public:
    static constexpr uint32_t kMaxVerts = 8192;

    bool Init(VulkanContext& ctx, VkRenderPass swapchainRenderPass);
    void Shutdown(VulkanContext& ctx);
    void BuildAndDraw(VkCommandBuffer cmd, const InputHandler& input, const OverlayState& st);

private:
    void PushQuad(float x0, float y0, float x1, float y1, float r, float g, float b, float a);
    void PushBorder(const UIButtonRect& rc, float t, float r, float g, float b, float a);

    std::vector<UIVertex> verts_;
    uint32_t cachedVertCount_ = 0;
    bool cacheValid_ = false;
    bool cachedPortrait_ = false;
    OverlayState cachedState_{};
    BufferResource vb_{};
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
};

} // namespace hpd
