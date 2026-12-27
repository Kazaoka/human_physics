#include "gfx/OverlayUI.h"

#include <cstring>

namespace hpd {

bool OverlayUI::Init(VulkanContext& ctx, VkRenderPass swapchainRenderPass) {
    VkDevice dev = ctx.Device();
    if (!ctx.CreateBuffer(sizeof(UIVertex) * kMaxVerts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                          vb_, true)) {
        return false;
    }

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    vkCreatePipelineLayout(dev, &plci, nullptr, &layout_);

    VkShaderModule vMod = ctx.LoadShaderModule("shaders/overlay_ui.vert.spv");
    VkShaderModule fMod = ctx.LoadShaderModule("shaders/overlay_ui.frag.spv");
    if (!vMod || !fMod) return false;

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vMod;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fMod;
    stages[1].pName = "main";

    VkVertexInputBindingDescription bind{0, sizeof(UIVertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription attrs[2]{
        {0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, sizeof(float) * 2},
    };
    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi.vertexBindingDescriptionCount = 1;
    vi.pVertexBindingDescriptions = &bind;
    vi.vertexAttributeDescriptionCount = 2;
    vi.pVertexAttributeDescriptions = attrs;

    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vp{};
    vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = VK_TRUE;
    cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba.colorBlendOp = VK_BLEND_OP_ADD;
    cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba.alphaBlendOp = VK_BLEND_OP_ADD;
    cba.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;

    VkDynamicState dynStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dynStates;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vp;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pColorBlendState = &cb;
    gpci.pDynamicState = &dyn;
    gpci.layout = layout_;
    gpci.renderPass = swapchainRenderPass;

    vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipeline_);
    vkDestroyShaderModule(dev, vMod, nullptr);
    vkDestroyShaderModule(dev, fMod, nullptr);
    cacheValid_ = false;
    cachedVertCount_ = 0;
    return true;
}

void OverlayUI::Shutdown(VulkanContext& ctx) {
    VkDevice dev = ctx.Device();
    if (!dev) return;
    if (pipeline_) { vkDestroyPipeline(dev, pipeline_, nullptr); pipeline_ = VK_NULL_HANDLE; }
    if (layout_) { vkDestroyPipelineLayout(dev, layout_, nullptr); layout_ = VK_NULL_HANDLE; }
    ctx.DestroyBuffer(vb_);
    cacheValid_ = false;
    cachedVertCount_ = 0;
}

void OverlayUI::PushQuad(float x0, float y0, float x1, float y1, float r, float g, float b, float a) {
    if (verts_.size() + 6 > kMaxVerts) return;
    verts_.push_back({x0, y0, r, g, b, a});
    verts_.push_back({x1, y0, r, g, b, a});
    verts_.push_back({x1, y1, r, g, b, a});
    verts_.push_back({x0, y0, r, g, b, a});
    verts_.push_back({x1, y1, r, g, b, a});
    verts_.push_back({x0, y1, r, g, b, a});
}

void OverlayUI::PushBorder(const UIButtonRect& rc, float t, float r, float g, float b, float a) {
    PushQuad(rc.x0, rc.y0, rc.x1, rc.y0 + t, r, g, b, a);
    PushQuad(rc.x0, rc.y1 - t, rc.x1, rc.y1, r, g, b, a);
    PushQuad(rc.x0, rc.y0, rc.x0 + t * 0.6f, rc.y1, r, g, b, a);
    PushQuad(rc.x1 - t * 0.6f, rc.y0, rc.x1, rc.y1, r, g, b, a);
}

void OverlayUI::BuildAndDraw(VkCommandBuffer cmd, const InputHandler& input, const OverlayState& st) {
    const bool portrait = input.IsPortrait();
    const bool dirty = !cacheValid_ ||
        portrait != cachedPortrait_ ||
        st.agentCount != cachedState_.agentCount ||
        st.runOn != cachedState_.runOn ||
        st.locoMode != cachedState_.locoMode ||
        st.xrayOn != cachedState_.xrayOn ||
        st.xmasOn != cachedState_.xmasOn ||
        st.nwyrOn != cachedState_.nwyrOn ||
        st.iceOn != cachedState_.iceOn ||
        st.tiltOn != cachedState_.tiltOn ||
        st.slowMoOn != cachedState_.slowMoOn;
    if (!dirty) {
        if (cachedVertCount_ == 0) return;
        const VkDeviceSize off = 0;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_);
        vkCmdBindVertexBuffers(cmd, 0, 1, &vb_.buffer, &off);
        vkCmdDraw(cmd, cachedVertCount_, 1, 0, 0);
        return;
    }
    verts_.clear();
    const float borderT = portrait ? 0.0022f : 0.0038f;

    auto drawBtn = [&](const UIButtonRect& rc, bool active, float ar, float ag, float ab) {
        if (active) {
            PushQuad(rc.x0, rc.y0, rc.x1, rc.y1, ar, ag, ab, 0.45f);
            PushBorder(rc, borderT * 1.35f, ar, ag, ab, 0.98f);
        } else {
            PushQuad(rc.x0, rc.y0, rc.x1, rc.y1, 0.07f, 0.10f, 0.16f, 0.56f);
            PushBorder(rc, borderT, 0.65f, 0.78f, 0.92f, 0.62f);
        }
    };

    // Minimal zero-dependency 5x7 uppercase bitmap font for crisp button labels
    auto glyphRows = [](char c) -> const uint8_t* {
        static const uint8_t kSpace[7] = {0,0,0,0,0,0,0};
        static const uint8_t kA[7] = {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11};
        static const uint8_t kB[7] = {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E};
        static const uint8_t kC[7] = {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E};
        static const uint8_t kE[7] = {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F};
        static const uint8_t kG[7] = {0x0E,0x11,0x10,0x17,0x11,0x11,0x0E};
        static const uint8_t kH[7] = {0x11,0x11,0x11,0x1F,0x11,0x11,0x11};
        static const uint8_t kI[7] = {0x1F,0x04,0x04,0x04,0x04,0x04,0x1F};
        static const uint8_t kJ[7] = {0x07,0x02,0x02,0x02,0x12,0x12,0x0C};
        static const uint8_t kL[7] = {0x10,0x10,0x10,0x10,0x10,0x10,0x1F};
        static const uint8_t kM[7] = {0x11,0x1B,0x15,0x15,0x11,0x11,0x11};
        static const uint8_t kN[7] = {0x11,0x19,0x15,0x13,0x11,0x11,0x11};
        static const uint8_t kO[7] = {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E};
        static const uint8_t kP[7] = {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10};
        static const uint8_t kR[7] = {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11};
        static const uint8_t kS[7] = {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E};
        static const uint8_t kT[7] = {0x1F,0x04,0x04,0x04,0x04,0x04,0x04};
        static const uint8_t kU[7] = {0x11,0x11,0x11,0x11,0x11,0x11,0x0E};
        static const uint8_t kW[7] = {0x11,0x11,0x11,0x15,0x15,0x1B,0x11};
        static const uint8_t kX[7] = {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11};
        static const uint8_t kY[7] = {0x11,0x11,0x0A,0x04,0x04,0x04,0x04};
        switch (c) {
        case 'A': return kA; case 'B': return kB; case 'C': return kC; case 'E': return kE;
        case 'G': return kG; case 'H': return kH; case 'I': return kI; case 'J': return kJ; case 'L': return kL;
        case 'M': return kM; case 'N': return kN; case 'O': return kO; case 'P': return kP; case 'R': return kR; case 'S': return kS;
        case 'T': return kT; case 'U': return kU; case 'W': return kW; case 'X': return kX;
        case 'Y': return kY; default: return kSpace;
        }
    };

    auto drawLabel = [&](const UIButtonRect& rc, const char* text, float r, float g, float b, float a) {
        int len = 0;
        while (text[len]) ++len;
        if (len == 0) return;
        const float bw = rc.x1 - rc.x0;
        const float bh = rc.y1 - rc.y0;
        const float cols = static_cast<float>(len * 6 - 1);
        const float rows = 7.0f;
        const float pxW = (bw * 0.72f) / cols;
        const float pxH = (bh * 0.44f) / rows;
        const float startX = rc.x0 + 0.5f * (bw - pxW * cols);
        const float startY = rc.y0 + 0.5f * (bh - pxH * rows);
        for (int ci = 0; ci < len; ++ci) {
            const uint8_t* gRows = glyphRows(text[ci]);
            for (int ry = 0; ry < 7; ++ry) {
                for (int rx = 0; rx < 5; ++rx) {
                    if (gRows[ry] & (1u << (4 - rx))) {
                        const float x0 = startX + (ci * 6 + rx) * pxW;
                        const float y0 = startY + ry * pxH;
                        PushQuad(x0, y0, x0 + pxW * 0.96f, y0 + pxH * 0.96f, r, g, b, a);
                    }
                }
            }
        }
    };

    // [+] button
    const auto bp = input.BtnPlus();
    drawBtn(bp, false, 0.3f, 0.9f, 0.5f);
    const float pcx = 0.5f * (bp.x0 + bp.x1), pcy = 0.5f * (bp.y0 + bp.y1);
    const float pBarW = (bp.x1 - bp.x0) * 0.24f;
    const float pBarH = (bp.y1 - bp.y0) * 0.06f;
    const float pVertW = (bp.x1 - bp.x0) * 0.055f;
    const float pVertH = (bp.y1 - bp.y0) * 0.27f;
    PushQuad(pcx - pBarW, pcy - pBarH, pcx + pBarW, pcy + pBarH, 0.95f, 0.98f, 1.0f, 0.94f);
    PushQuad(pcx - pVertW, pcy - pVertH, pcx + pVertW, pcy + pVertH, 0.95f, 0.98f, 1.0f, 0.94f);

    // [-] button
    const auto bm = input.BtnMinus();
    drawBtn(bm, false, 0.9f, 0.4f, 0.3f);
    const float mcx = 0.5f * (bm.x0 + bm.x1), mcy = 0.5f * (bm.y0 + bm.y1);
    PushQuad(mcx - pBarW, mcy - pBarH, mcx + pBarW, mcy + pBarH, 0.95f, 0.98f, 1.0f, 0.94f);

    // Agent count pips below [+] / [-] (rows of 8 up to 32 agents)
    const float pipBaseY = bp.y1 + (portrait ? 0.008f : 0.015f);
    const float pipStepY = portrait ? 0.014f : 0.024f;
    const float pipH = portrait ? 0.009f : 0.016f;
    const float pipStepX = portrait ? 0.020f : 0.011f;
    const float pipW = portrait ? 0.014f : 0.008f;
    for (int i = 0; i < st.agentCount && i < 32; ++i) {
        const int row = i / 8;
        const int col = i % 8;
        const float px = bp.x0 + col * pipStepX;
        const float py = pipBaseY + row * pipStepY;
        PushQuad(px, py, px + pipW, py + pipH, 0.35f, 0.92f, 0.72f, 0.92f);
    }

    // Gather all agents to center button
    drawBtn(input.BtnGather(), false, 0.25f, 0.85f, 0.95f);
    PushBorder(input.BtnGather(), borderT * 1.1f, 0.30f, 0.88f, 0.98f, 0.85f);
    drawLabel(input.BtnGather(), "GATH", 0.72f, 0.96f, 1.0f, 0.96f);

    // Locomotion mode cycle button: Walk ("RUN") -> Jog ("JOG") -> Full Sprint ("SPR")
    if (st.locoMode == 2) {
        drawBtn(input.BtnRun(), true, 1.00f, 0.34f, 0.16f);
        drawLabel(input.BtnRun(), "SPR", 1.0f, 0.96f, 0.90f, 0.98f);
    } else if (st.locoMode == 1 || st.runOn) {
        drawBtn(input.BtnRun(), true, 0.95f, 0.72f, 0.16f);
        drawLabel(input.BtnRun(), "JOG", 1.0f, 0.98f, 0.85f, 0.96f);
    } else {
        drawBtn(input.BtnRun(), false, 0.95f, 0.72f, 0.16f);
        drawLabel(input.BtnRun(), "RUN", 0.92f, 0.86f, 0.65f, 0.96f);
    }

    // X-Ray button
    drawBtn(input.BtnXRay(), st.xrayOn, 0.15f, 0.95f, 0.55f);
    drawLabel(input.BtnXRay(), "XRAY", st.xrayOn ? 0.95f : 0.85f, 1.0f, st.xrayOn ? 0.92f : 0.92f, 0.95f);

    // Christmas Mode toggle button (festive red/green/gold!)
    drawBtn(input.BtnXmas(), st.xmasOn, 0.88f, 0.18f, 0.22f);
    PushBorder(input.BtnXmas(), borderT * 1.15f, st.xmasOn ? 1.00f : 0.30f, st.xmasOn ? 0.84f : 0.78f, st.xmasOn ? 0.26f : 0.42f, 0.94f);
    drawLabel(input.BtnXmas(), "XMAS", st.xmasOn ? 1.00f : 0.94f, st.xmasOn ? 0.92f : 0.88f, st.xmasOn ? 0.55f : 0.80f, 0.98f);

    // New Year Mode toggle button (vermilion lacquered torii + gold trim!)
    drawBtn(input.BtnNwyr(), st.nwyrOn, 0.86f, 0.24f, 0.14f);
    PushBorder(input.BtnNwyr(), borderT * 1.15f, st.nwyrOn ? 1.00f : 0.95f, st.nwyrOn ? 0.84f : 0.68f, st.nwyrOn ? 0.24f : 0.26f, 0.94f);
    drawLabel(input.BtnNwyr(), "NWYR", st.nwyrOn ? 1.00f : 0.98f, st.nwyrOn ? 0.94f : 0.86f, st.nwyrOn ? 0.60f : 0.62f, 0.98f);

    // Ice Floor button
    drawBtn(input.BtnIce(), st.iceOn, 0.35f, 0.80f, 1.00f);
    drawLabel(input.BtnIce(), "ICE", st.iceOn ? 0.95f : 0.82f, 0.97f, 1.0f, 0.95f);

    // Gravity Tilt button
    drawBtn(input.BtnTilt(), st.tiltOn, 1.00f, 0.72f, 0.22f);
    drawLabel(input.BtnTilt(), "TILT", 1.0f, st.tiltOn ? 0.96f : 0.88f, st.tiltOn ? 0.85f : 0.72f, 0.95f);

    // Quick-Throw Ball button (orange accent so user immediately knows how to throw!)
    drawBtn(input.BtnBall(), false, 1.00f, 0.48f, 0.18f);
    PushBorder(input.BtnBall(), borderT * 1.1f, 1.00f, 0.52f, 0.20f, 0.90f);
    drawLabel(input.BtnBall(), "BALL", 1.0f, 0.78f, 0.48f, 0.96f);

    // Slow-Mo Hold button
    drawBtn(input.BtnSlowMo(), st.slowMoOn, 0.35f, 0.78f, 1.00f);
    drawLabel(input.BtnSlowMo(), "SLOW", st.slowMoOn ? 0.96f : 0.85f, st.slowMoOn ? 0.98f : 0.94f, 1.0f, 0.96f);

    // Subtle center reticle for lock-on targeting
    const float rh = portrait ? 0.006f : 0.011f;
    const float rw = portrait ? 0.012f : 0.006f;
    PushQuad(0.5f - rw, 0.499f, 0.5f + rw, 0.501f, 0.85f, 0.95f, 1.0f, 0.42f);
    PushQuad(0.499f, 0.5f - rh, 0.501f, 0.5f + rh, 0.85f, 0.95f, 1.0f, 0.42f);

    cachedVertCount_ = static_cast<uint32_t>(verts_.size());
    cachedPortrait_ = portrait;
    cachedState_ = st;
    cacheValid_ = true;
    if (cachedVertCount_ == 0) return;
    std::memcpy(vb_.mapped, verts_.data(), cachedVertCount_ * sizeof(UIVertex));

    const VkDeviceSize off = 0;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_);
    vkCmdBindVertexBuffers(cmd, 0, 1, &vb_.buffer, &off);
    vkCmdDraw(cmd, cachedVertCount_, 1, 0, 0);
}

} // namespace hpd
