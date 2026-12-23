#include "gfx/ParticleSystem.h"

#include <cmath>
#include <cstring>

namespace hpd {

float ParticleSystem::Rand01() {
    rng_ ^= rng_ << 13;
    rng_ ^= rng_ >> 17;
    rng_ ^= rng_ << 5;
    return static_cast<float>(rng_ & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

bool ParticleSystem::Init(VulkanContext& ctx, VkRenderPass hdrRenderPass) {
    VkDevice dev = ctx.Device();
    const VkDeviceSize bufSize = sizeof(GpuParticle) * kMaxParticles;
    if (!ctx.CreateBuffer(bufSize, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                          particleBuf_, true)) {
        return false;
    }
    std::memset(particleBuf_.mapped, 0, static_cast<size_t>(bufSize));

    VkDescriptorSetLayoutBinding b{};
    b.binding = 0;
    b.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    b.descriptorCount = 1;
    b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT;

    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 1;
    dslci.pBindings = &b;
    vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &descLayout_);

    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &ps;
    vkCreateDescriptorPool(dev, &dpci, nullptr, &descPool_);

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = descPool_;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &descLayout_;
    vkAllocateDescriptorSets(dev, &dsai, &descSet_);

    VkDescriptorBufferInfo dbi{particleBuf_.buffer, 0, bufSize};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = descSet_;
    w.dstBinding = 0;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &dbi;
    vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);

    // Compute pipeline
    VkPushConstantRange cpcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo cplci{};
    cplci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    cplci.setLayoutCount = 1;
    cplci.pSetLayouts = &descLayout_;
    cplci.pushConstantRangeCount = 1;
    cplci.pPushConstantRanges = &cpcr;
    vkCreatePipelineLayout(dev, &cplci, nullptr, &compLayout_);

    VkShaderModule compMod = ctx.LoadShaderModule("shaders/particle.comp.spv");
    if (!compMod) return false;
    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.layout = compLayout_;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = compMod;
    cpci.stage.pName = "main";
    vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &compPipeline_);
    vkDestroyShaderModule(dev, compMod, nullptr);

    // Graphics pipeline (point sprites, additive alpha)
    VkPushConstantRange gpcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Mat4)};
    VkPipelineLayoutCreateInfo gplci{};
    gplci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    gplci.setLayoutCount = 1;
    gplci.pSetLayouts = &descLayout_;
    gplci.pushConstantRangeCount = 1;
    gplci.pPushConstantRanges = &gpcr;
    vkCreatePipelineLayout(dev, &gplci, nullptr, &gfxLayout_);

    VkShaderModule vMod = ctx.LoadShaderModule("shaders/particle.vert.spv");
    VkShaderModule fMod = ctx.LoadShaderModule("shaders/particle.frag.spv");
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

    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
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
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_FALSE;
    ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = VK_TRUE;
    cba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
    cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
    cba.colorBlendOp = VK_BLEND_OP_ADD;
    cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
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
    gpci.pDepthStencilState = &ds;
    gpci.pColorBlendState = &cb;
    gpci.pDynamicState = &dyn;
    gpci.layout = gfxLayout_;
    gpci.renderPass = hdrRenderPass;
    gpci.subpass = 0;

    vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &gfxPipeline_);
    vkDestroyShaderModule(dev, vMod, nullptr);
    vkDestroyShaderModule(dev, fMod, nullptr);
    return true;
}

void ParticleSystem::Shutdown(VulkanContext& ctx) {
    VkDevice dev = ctx.Device();
    if (!dev) return;
    if (gfxPipeline_) { vkDestroyPipeline(dev, gfxPipeline_, nullptr); gfxPipeline_ = VK_NULL_HANDLE; }
    if (gfxLayout_) { vkDestroyPipelineLayout(dev, gfxLayout_, nullptr); gfxLayout_ = VK_NULL_HANDLE; }
    if (compPipeline_) { vkDestroyPipeline(dev, compPipeline_, nullptr); compPipeline_ = VK_NULL_HANDLE; }
    if (compLayout_) { vkDestroyPipelineLayout(dev, compLayout_, nullptr); compLayout_ = VK_NULL_HANDLE; }
    if (descPool_) { vkDestroyDescriptorPool(dev, descPool_, nullptr); descPool_ = VK_NULL_HANDLE; }
    if (descLayout_) { vkDestroyDescriptorSetLayout(dev, descLayout_, nullptr); descLayout_ = VK_NULL_HANDLE; }
    ctx.DestroyBuffer(particleBuf_);
}

void ParticleSystem::EmitEvents(const std::vector<ParticleEmitEvent>& events) {
    if (!particleBuf_.mapped || events.empty()) return;
    activeTimer_ = 1.05f; // max particle life is 0.90s
    auto* arr = static_cast<GpuParticle*>(particleBuf_.mapped);
    for (const auto& e : events) {
        const uint32_t burst = (e.type == kParticleSpark) ? 28u : 18u;
        for (uint32_t i = 0; i < burst; ++i) {
            GpuParticle& p = arr[writeCursor_];
            writeCursor_ = (writeCursor_ + 1u) % kMaxParticles;

            const float ang = Rand01() * 2.0f * kPi;
            const float spd = (0.6f + 1.8f * Rand01()) * clampf(e.impulse, 0.3f, 2.5f);
            p.pos[0] = e.position.x + (Rand01() - 0.5f) * 0.14f;
            p.pos[1] = e.position.y + 0.03f;
            p.pos[2] = e.position.z + (Rand01() - 0.5f) * 0.14f;
            p.life = 0.35f + 0.55f * Rand01();
            p.vel[0] = std::cos(ang) * spd + e.normal.x * 0.8f;
            p.vel[1] = (0.8f + 1.6f * Rand01()) * (e.type == kParticleSpark ? 1.4f : 0.7f);
            p.vel[2] = std::sin(ang) * spd + e.normal.z * 0.8f;
            if (e.type == kParticleSpark) {
                p.size = 0.16f + 0.12f * Rand01();
                p.color[0] = 2.4f; p.color[1] = 1.3f; p.color[2] = 0.35f; p.color[3] = 1.0f;
            } else if (e.type == kParticleSlipSmoke) {
                p.size = 0.28f + 0.18f * Rand01();
                p.color[0] = 0.65f; p.color[1] = 0.90f; p.color[2] = 1.15f; p.color[3] = 0.65f;
            } else {
                p.size = 0.22f + 0.14f * Rand01();
                p.color[0] = 0.72f; p.color[1] = 0.68f; p.color[2] = 0.62f; p.color[3] = 0.55f;
            }
        }
    }
}

void ParticleSystem::DispatchUpdate(VkCommandBuffer cmd, float dt, float simTime) {
    if (activeTimer_ <= 0.0f) return;
    activeTimer_ -= dt;
    if (activeTimer_ < 0.0f) activeTimer_ = 0.0f;
    struct Push { float dt; float time; uint32_t count; float pad; } pc{dt, simTime, kMaxParticles, 0.0f};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compPipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, compLayout_, 0, 1, &descSet_, 0, nullptr);
    vkCmdPushConstants(cmd, compLayout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, (kMaxParticles + 127u) / 128u, 1, 1);

    VkBufferMemoryBarrier bar{};
    bar.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bar.buffer = particleBuf_.buffer;
    bar.size = VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                         0, 0, nullptr, 1, &bar, 0, nullptr);
}

void ParticleSystem::Draw(VkCommandBuffer cmd, const Mat4& viewProj) {
    if (activeTimer_ <= 0.0f) return;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gfxPipeline_);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, gfxLayout_, 0, 1, &descSet_, 0, nullptr);
    vkCmdPushConstants(cmd, gfxLayout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Mat4), &viewProj);
    vkCmdDraw(cmd, kMaxParticles, 1, 0, 0);
}

} // namespace hpd
