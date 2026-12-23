#include "gfx/VulkanRenderer.h"

#include <android/log.h>
#include <cmath>
#include <cstring>
#include <limits>

#define HPD_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "HPD", __VA_ARGS__)
#define HPD_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "HPD", __VA_ARGS__)

namespace hpd {

namespace {

VkPipelineShaderStageCreateInfo MakeStage(VkShaderStageFlagBits stage, VkShaderModule mod) {
    VkPipelineShaderStageCreateInfo s{};
    s.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    s.stage = stage;
    s.module = mod;
    s.pName = "main";
    return s;
}

void PushCircle(std::vector<LineVertex>& out, const Vec3& center, float radius, float r, float g, float b, float a, int segs = 32) {
    for (int i = 0; i < segs; ++i) {
        const float a0 = (2.0f * kPi * i) / segs;
        const float a1 = (2.0f * kPi * (i + 1)) / segs;
        out.push_back({{center.x + std::cos(a0) * radius, center.y, center.z + std::sin(a0) * radius}, {r, g, b, a}});
        out.push_back({{center.x + std::cos(a1) * radius, center.y, center.z + std::sin(a1) * radius}, {r, g, b, a}});
    }
}

} // namespace

bool VulkanRenderer::CreateProceduralMeshes(VulkanContext& ctx) {
    // Unit cube [-0.5, 0.5]^3
    const MeshVertex cubeV[] = {
        // +Z
        {{-0.5f,-0.5f, 0.5f},{0,0,1}}, {{ 0.5f,-0.5f, 0.5f},{0,0,1}}, {{ 0.5f, 0.5f, 0.5f},{0,0,1}}, {{-0.5f, 0.5f, 0.5f},{0,0,1}},
        // -Z
        {{ 0.5f,-0.5f,-0.5f},{0,0,-1}}, {{-0.5f,-0.5f,-0.5f},{0,0,-1}}, {{-0.5f, 0.5f,-0.5f},{0,0,-1}}, {{ 0.5f, 0.5f,-0.5f},{0,0,-1}},
        // +X
        {{ 0.5f,-0.5f, 0.5f},{1,0,0}}, {{ 0.5f,-0.5f,-0.5f},{1,0,0}}, {{ 0.5f, 0.5f,-0.5f},{1,0,0}}, {{ 0.5f, 0.5f, 0.5f},{1,0,0}},
        // -X
        {{-0.5f,-0.5f,-0.5f},{-1,0,0}}, {{-0.5f,-0.5f, 0.5f},{-1,0,0}}, {{-0.5f, 0.5f, 0.5f},{-1,0,0}}, {{-0.5f, 0.5f,-0.5f},{-1,0,0}},
        // +Y
        {{-0.5f, 0.5f, 0.5f},{0,1,0}}, {{ 0.5f, 0.5f, 0.5f},{0,1,0}}, {{ 0.5f, 0.5f,-0.5f},{0,1,0}}, {{-0.5f, 0.5f,-0.5f},{0,1,0}},
        // -Y
        {{-0.5f,-0.5f,-0.5f},{0,-1,0}}, {{ 0.5f,-0.5f,-0.5f},{0,-1,0}}, {{ 0.5f,-0.5f, 0.5f},{0,-1,0}}, {{-0.5f,-0.5f, 0.5f},{0,-1,0}},
    };
    uint16_t cubeI[36];
    for (uint16_t f = 0; f < 6; ++f) {
        const uint16_t b = f * 4;
        cubeI[f*6+0]=b; cubeI[f*6+1]=b+1; cubeI[f*6+2]=b+2;
        cubeI[f*6+3]=b; cubeI[f*6+4]=b+2; cubeI[f*6+5]=b+3;
    }
    boxIndexCount_ = 36;
    ctx.CreateBuffer(sizeof(cubeV), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, boxVB_, true);
    std::memcpy(boxVB_.mapped, cubeV, sizeof(cubeV));
    ctx.CreateBuffer(sizeof(cubeI), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, boxIB_, true);
    std::memcpy(boxIB_.mapped, cubeI, sizeof(cubeI));

    // Unit UV sphere (radius 1.0)
    constexpr int kStacks = 14, kSlices = 20;
    std::vector<MeshVertex> sv;
    std::vector<uint16_t> si;
    for (int st = 0; st <= kStacks; ++st) {
        const float v = static_cast<float>(st) / kStacks;
        const float phi = v * kPi;
        for (int sl = 0; sl <= kSlices; ++sl) {
            const float u = static_cast<float>(sl) / kSlices;
            const float theta = u * 2.0f * kPi;
            const float x = std::sin(phi) * std::cos(theta);
            const float y = std::cos(phi);
            const float z = std::sin(phi) * std::sin(theta);
            sv.push_back({{x, y, z}, {x, y, z}});
        }
    }
    for (int st = 0; st < kStacks; ++st) {
        for (int sl = 0; sl < kSlices; ++sl) {
            const uint16_t a = static_cast<uint16_t>(st * (kSlices + 1) + sl);
            const uint16_t b = static_cast<uint16_t>(a + kSlices + 1);
            si.push_back(a); si.push_back(b); si.push_back(a + 1);
            si.push_back(b); si.push_back(b + 1); si.push_back(a + 1);
        }
    }
    sphereIndexCount_ = static_cast<uint32_t>(si.size());
    ctx.CreateBuffer(sv.size() * sizeof(MeshVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, sphereVB_, true);
    std::memcpy(sphereVB_.mapped, sv.data(), sv.size() * sizeof(MeshVertex));
    ctx.CreateBuffer(si.size() * sizeof(uint16_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, sphereIB_, true);
    std::memcpy(sphereIB_.mapped, si.data(), si.size() * sizeof(uint16_t));

    // Floor quad (40m x 40m)
    const float S = 20.0f;
    const MeshVertex floorV[6] = {
        {{-S, 0, -S}, {0,1,0}}, {{-S, 0,  S}, {0,1,0}}, {{ S, 0,  S}, {0,1,0}},
        {{-S, 0, -S}, {0,1,0}}, {{ S, 0,  S}, {0,1,0}}, {{ S, 0, -S}, {0,1,0}},
    };
    ctx.CreateBuffer(sizeof(floorV), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, floorVB_, true);
    std::memcpy(floorVB_.mapped, floorV, sizeof(floorV));

    ctx.CreateBuffer(sizeof(LineVertex) * kMaxLineVerts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, lineVB_, true);
    ctx.CreateBuffer(sizeof(SceneUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, sceneUBO_, true);
    ctx.CreateBuffer(sizeof(float) * kMaxMuscles, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, muscleSSBO_, true);
    std::memset(muscleSSBO_.mapped, 0, sizeof(float) * kMaxMuscles);

    // Load exported realistic MPFB/MakeHuman mesh (fallback to procedural if absent)
    SkinnedHumanMeshData human;
    if (!LoadSkinnedHumanMeshFromAsset(ctx.Assets(), "models/human_mesh.bin", human)) {
        HPD_LOGI("Using fallback procedural SkinnedHumanMesh");
        human = BuildSkinnedHumanMesh();
    }
    invBind_ = human.invBind;
    skinIndexCount_ = static_cast<uint32_t>(human.indices.size());
    ctx.CreateBuffer(human.vertices.size() * sizeof(SkinnedVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, skinVB_, true);
    std::memcpy(skinVB_.mapped, human.vertices.data(), human.vertices.size() * sizeof(SkinnedVertex));
    ctx.CreateBuffer(human.indices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, skinIB_, true);
    std::memcpy(skinIB_.mapped, human.indices.data(), human.indices.size() * sizeof(uint32_t));
    ctx.CreateBuffer(sizeof(Mat4) * kMaxMuscles, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, skinSSBO_, true);
    std::memset(skinSSBO_.mapped, 0, sizeof(Mat4) * kMaxMuscles);
    HPD_LOGI("SkinnedHumanMesh ready: %zu verts, %u indices", human.vertices.size(), skinIndexCount_);

    // Load HPT1 RGBA8 PBR atlases: Albedo (SRGB), Normal (UNORM), ORM (UNORM: R=AO, G=Rough, B=Metal)
    auto uploadTex = [&](const char* assetPath, VkFormat fmt, const std::vector<uint8_t>& fallbackPx, ImageResource& outImg) {
        TextureDataRGBA tex;
        if (!LoadTextureRGBAFromAsset(ctx.Assets(), assetPath, tex)) {
            tex.width = 1;
            tex.height = 1;
            tex.pixels = fallbackPx;
        }
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(ctx.PhysicalDevice(), fmt, &fp);
        const bool canMip = (tex.width >= 256 && tex.height >= 256 &&
                             (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) &&
                             (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) &&
                             (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT));
        const uint32_t mipLevels = canMip ? 3u : 1u; // 1024 -> 512 -> 256 (slashes texture BW w/ zero tile bleed!)
        const VkDeviceSize bytes = static_cast<VkDeviceSize>(tex.width) * tex.height * 4u;
        BufferResource staging{};
        ctx.CreateBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, staging, true);
        std::memcpy(staging.mapped, tex.pixels.data(), static_cast<size_t>(bytes));
        const VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                        (canMip ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0u);
        ctx.CreateImage(tex.width, tex.height, fmt, usage, VK_IMAGE_ASPECT_COLOR_BIT, outImg, mipLevels);
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ai.commandPool = ctx.CommandPool();
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        VkCommandBuffer upCmd = VK_NULL_HANDLE;
        vkAllocateCommandBuffers(ctx.Device(), &ai, &upCmd);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(upCmd, &bi);

        VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        bar.image = outImg.image;
        bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mipLevels, 0, 1};
        bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        bar.srcAccessMask = 0;
        bar.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(upCmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &bar);

        VkBufferImageCopy region{};
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.layerCount = 1;
        region.imageExtent = {tex.width, tex.height, 1};
        vkCmdCopyBufferToImage(upCmd, staging.buffer, outImg.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

        int32_t mipW = static_cast<int32_t>(tex.width);
        int32_t mipH = static_cast<int32_t>(tex.height);
        for (uint32_t m = 1; m < mipLevels; ++m) {
            bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1, 1, 0, 1};
            bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            bar.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(upCmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &bar);

            const int32_t nextW = std::max(1, mipW / 2);
            const int32_t nextH = std::max(1, mipH / 2);
            VkImageBlit blit{};
            blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1, 0, 1};
            blit.srcOffsets[1] = {mipW, mipH, 1};
            blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
            blit.dstOffsets[1] = {nextW, nextH, 1};
            vkCmdBlitImage(upCmd, outImg.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           outImg.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);

            bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            bar.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(upCmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &bar);
            mipW = nextW;
            mipH = nextH;
        }
        bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mipLevels - 1, 1, 0, 1};
        bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(upCmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &bar);

        vkEndCommandBuffer(upCmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &upCmd;
        vkQueueSubmit(ctx.GraphicsQueue(), 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(ctx.GraphicsQueue());
        vkFreeCommandBuffers(ctx.Device(), ctx.CommandPool(), 1, &upCmd);
        ctx.DestroyBuffer(staging);
    };
    uploadTex("models/human_atlas.bin",  VK_FORMAT_R8G8B8A8_SRGB,  {255, 255, 255, 255}, humanAtlasImg_);
    uploadTex("models/human_normal.bin", VK_FORMAT_R8G8B8A8_UNORM, {128, 128, 255, 255}, humanNormalImg_);
    uploadTex("models/human_orm.bin",    VK_FORMAT_R8G8B8A8_UNORM, {255, 160,   0, 255}, humanOrmImg_);
    return true;
}

bool VulkanRenderer::CreateRenderTargets(VulkanContext& ctx) {
    VkDevice dev = ctx.Device();
    const VkExtent2D ext = ctx.SwapchainExtent();
    const uint32_t bw = std::max(1u, ext.width / 4u);  // quarter-res bloom: 4x less GPU fillrate & BW!
    const uint32_t bh = std::max(1u, ext.height / 4u);

    ctx.CreateImage(kShadowSize, kShadowSize, ctx.DepthFormat(),
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                    VK_IMAGE_ASPECT_DEPTH_BIT, shadowImg_);
    ctx.CreateImage(ext.width, ext.height, VK_FORMAT_R16G16B16A16_SFLOAT,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                    VK_IMAGE_ASPECT_COLOR_BIT, hdrImg_);
    ctx.CreateImage(ext.width, ext.height, ctx.DepthFormat(),
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                    VK_IMAGE_ASPECT_DEPTH_BIT, depthImg_);
    ctx.CreateImage(bw, bh, VK_FORMAT_R16G16B16A16_SFLOAT,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                    VK_IMAGE_ASPECT_COLOR_BIT, bloomImgA_);
    ctx.CreateImage(bw, bh, VK_FORMAT_R16G16B16A16_SFLOAT,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                    VK_IMAGE_ASPECT_COLOR_BIT, bloomImgB_);

    auto makeFB = [&](const char* name, VkRenderPass rp, const std::vector<VkImageView>& views, uint32_t w, uint32_t h) {
        VkFramebufferCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fci.renderPass = rp;
        fci.attachmentCount = static_cast<uint32_t>(views.size());
        fci.pAttachments = views.data();
        fci.width = w;
        fci.height = h;
        fci.layers = 1;
        VkFramebuffer fb = VK_NULL_HANDLE;
        const VkResult r = vkCreateFramebuffer(dev, &fci, nullptr, &fb);
        if (r != VK_SUCCESS) HPD_LOGE("vkCreateFramebuffer(%s) failed: %d", name, static_cast<int>(r));
        return fb;
    };

    shadowFB_ = makeFB("shadow", shadowRP_, {shadowImg_.view}, kShadowSize, kShadowSize);
    hdrFB_ = makeFB("hdr", hdrRP_, {hdrImg_.view, depthImg_.view}, ext.width, ext.height);
    bloomFBA_ = makeFB("bloomA", postRP_, {bloomImgA_.view}, bw, bh);
    bloomFBB_ = makeFB("bloomB", postRP_, {bloomImgB_.view}, bw, bh);

    swapFBs_.clear();
    for (VkImageView sv : ctx.SwapchainViews()) {
        swapFBs_.push_back(makeFB("swap", swapRP_, {sv}, ext.width, ext.height));
    }
    if (!shadowFB_ || !hdrFB_ || !bloomFBA_ || !bloomFBB_ || swapFBs_.empty()) {
        HPD_LOGE("CreateRenderTargets: framebuffer creation failed");
        return false;
    }

    // Refresh image descriptors
    VkDescriptorImageInfo shInfo{shadowSampler_, shadowImg_.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet wSh[2]{};
    wSh[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wSh[0].dstSet = sceneDS_; wSh[0].dstBinding = 2; wSh[0].descriptorCount = 1;
    wSh[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; wSh[0].pImageInfo = &shInfo;
    wSh[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wSh[1].dstSet = skinDS_; wSh[1].dstBinding = 2; wSh[1].descriptorCount = 1;
    wSh[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; wSh[1].pImageInfo = &shInfo;
    vkUpdateDescriptorSets(dev, 2, wSh, 0, nullptr);

    VkDescriptorImageInfo hdrInfo{linearSampler_, hdrImg_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo blAInfo{linearSampler_, bloomImgA_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo blBInfo{linearSampler_, bloomImgB_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo depInfo{depthSampler_, depthImg_.view, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};

    VkWriteDescriptorSet ws[5]{};
    ws[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; ws[0].dstSet = brightDS_; ws[0].dstBinding = 0; ws[0].descriptorCount = 1; ws[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; ws[0].pImageInfo = &hdrInfo;
    ws[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; ws[1].dstSet = blurDSA_;  ws[1].dstBinding = 0; ws[1].descriptorCount = 1; ws[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; ws[1].pImageInfo = &blAInfo;
    ws[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; ws[2].dstSet = blurDSB_;  ws[2].dstBinding = 0; ws[2].descriptorCount = 1; ws[2].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; ws[2].pImageInfo = &blBInfo;
    ws[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; ws[3].dstSet = compDS_;   ws[3].dstBinding = 0; ws[3].descriptorCount = 1; ws[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; ws[3].pImageInfo = &hdrInfo;
    ws[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; ws[4].dstSet = compDS_;   ws[4].dstBinding = 1; ws[4].descriptorCount = 1; ws[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; ws[4].pImageInfo = &blAInfo;
    vkUpdateDescriptorSets(dev, 5, ws, 0, nullptr);

    VkWriteDescriptorSet wd{};
    wd.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wd.dstSet = compDS_; wd.dstBinding = 2; wd.descriptorCount = 1;
    wd.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; wd.pImageInfo = &depInfo;
    vkUpdateDescriptorSets(dev, 1, &wd, 0, nullptr);
    return true;
}

void VulkanRenderer::DestroyRenderTargets(VulkanContext& ctx) {
    VkDevice dev = ctx.Device();
    if (!dev) return;
    for (VkFramebuffer fb : swapFBs_) if (fb) vkDestroyFramebuffer(dev, fb, nullptr);
    swapFBs_.clear();
    if (shadowFB_) { vkDestroyFramebuffer(dev, shadowFB_, nullptr); shadowFB_ = VK_NULL_HANDLE; }
    if (hdrFB_) { vkDestroyFramebuffer(dev, hdrFB_, nullptr); hdrFB_ = VK_NULL_HANDLE; }
    if (bloomFBA_) { vkDestroyFramebuffer(dev, bloomFBA_, nullptr); bloomFBA_ = VK_NULL_HANDLE; }
    if (bloomFBB_) { vkDestroyFramebuffer(dev, bloomFBB_, nullptr); bloomFBB_ = VK_NULL_HANDLE; }
    ctx.DestroyImage(shadowImg_);
    ctx.DestroyImage(hdrImg_);
    ctx.DestroyImage(depthImg_);
    ctx.DestroyImage(bloomImgA_);
    ctx.DestroyImage(bloomImgB_);
}

bool VulkanRenderer::CreateDescriptorsAndPipelines(VulkanContext& ctx) {
    VkDevice dev = ctx.Device();

    // Samplers
    VkFormatProperties depthProps{};
    vkGetPhysicalDeviceFormatProperties(ctx.PhysicalDevice(), ctx.DepthFormat(), &depthProps);
    const bool depthLinearOk = (depthProps.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;
    HPD_LOGI("Depth format=%d linearFilter=%d", static_cast<int>(ctx.DepthFormat()), depthLinearOk ? 1 : 0);

    VkSamplerCreateInfo ssci{};
    ssci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    ssci.magFilter = depthLinearOk ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    ssci.minFilter = depthLinearOk ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    ssci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    ssci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    ssci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    ssci.compareEnable = VK_TRUE;
    ssci.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    vkCreateSampler(dev, &ssci, nullptr, &shadowSampler_);

    VkSamplerCreateInfo lsci{};
    lsci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    lsci.magFilter = VK_FILTER_LINEAR;
    lsci.minFilter = VK_FILTER_LINEAR;
    lsci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    lsci.maxLod = 3.0f;
    lsci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    lsci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    lsci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    vkCreateSampler(dev, &lsci, nullptr, &linearSampler_);

    VkSamplerCreateInfo dsci{};
    dsci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    dsci.magFilter = VK_FILTER_NEAREST;
    dsci.minFilter = VK_FILTER_NEAREST;
    dsci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    dsci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    dsci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    vkCreateSampler(dev, &dsci, nullptr, &depthSampler_);

    // Render passes (with explicit subpass dependencies for Mali/TBDR synchronization)
    // 1) Shadow RP
    {
        VkAttachmentDescription ad{};
        ad.format = ctx.DepthFormat();
        ad.samples = VK_SAMPLE_COUNT_1_BIT;
        ad.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ad.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ad.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ad.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        VkAttachmentReference dr{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sp{};
        sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sp.pDepthStencilAttachment = &dr;
        VkSubpassDependency deps[2]{};
        deps[0].srcSubpass = VK_SUBPASS_EXTERNAL; deps[0].dstSubpass = 0;
        deps[0].srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        deps[0].dstStageMask = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        deps[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        deps[0].dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        deps[1].srcSubpass = 0; deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
        deps[1].srcStageMask = VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        deps[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        deps[1].srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        VkRenderPassCreateInfo rpci{};
        rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpci.attachmentCount = 1; rpci.pAttachments = &ad;
        rpci.subpassCount = 1; rpci.pSubpasses = &sp;
        rpci.dependencyCount = 2; rpci.pDependencies = deps;
        if (vkCreateRenderPass(dev, &rpci, nullptr, &shadowRP_) != VK_SUCCESS) {
            HPD_LOGE("vkCreateRenderPass(shadowRP_) failed");
            return false;
        }
    }
    // 2) HDR RP (RGBA16F + Depth)
    {
        VkAttachmentDescription atts[2]{};
        atts[0].format = VK_FORMAT_R16G16B16A16_SFLOAT;
        atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[0].finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        atts[1].format = ctx.DepthFormat();
        atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[1].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        VkAttachmentReference cr{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkAttachmentReference dr{1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sp{};
        sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sp.colorAttachmentCount = 1; sp.pColorAttachments = &cr;
        sp.pDepthStencilAttachment = &dr;
        VkSubpassDependency deps[2]{};
        deps[0].srcSubpass = VK_SUBPASS_EXTERNAL; deps[0].dstSubpass = 0;
        deps[0].srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        deps[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        deps[1].srcSubpass = 0; deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
        deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        deps[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        VkRenderPassCreateInfo rpci{};
        rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpci.attachmentCount = 2; rpci.pAttachments = atts;
        rpci.subpassCount = 1; rpci.pSubpasses = &sp;
        rpci.dependencyCount = 2; rpci.pDependencies = deps;
        if (vkCreateRenderPass(dev, &rpci, nullptr, &hdrRP_) != VK_SUCCESS) {
            HPD_LOGE("vkCreateRenderPass(hdrRP_) failed");
            return false;
        }
    }
    // 3) Post / Bloom RP
    {
        VkAttachmentDescription ad{};
        ad.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        ad.samples = VK_SAMPLE_COUNT_1_BIT;
        ad.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        ad.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ad.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ad.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkAttachmentReference cr{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sp{};
        sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sp.colorAttachmentCount = 1; sp.pColorAttachments = &cr;
        VkSubpassDependency deps[2]{};
        deps[0].srcSubpass = VK_SUBPASS_EXTERNAL; deps[0].dstSubpass = 0;
        deps[0].srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        deps[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        deps[1].srcSubpass = 0; deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
        deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        deps[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        VkRenderPassCreateInfo rpci{};
        rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpci.attachmentCount = 1; rpci.pAttachments = &ad;
        rpci.subpassCount = 1; rpci.pSubpasses = &sp;
        rpci.dependencyCount = 2; rpci.pDependencies = deps;
        if (vkCreateRenderPass(dev, &rpci, nullptr, &postRP_) != VK_SUCCESS) {
            HPD_LOGE("vkCreateRenderPass(postRP_) failed");
            return false;
        }
    }
    // 4) Swapchain RP
    {
        VkAttachmentDescription ad{};
        ad.format = ctx.SwapchainFormat();
        ad.samples = VK_SAMPLE_COUNT_1_BIT;
        ad.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        ad.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ad.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ad.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        VkAttachmentReference cr{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sp{};
        sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sp.colorAttachmentCount = 1; sp.pColorAttachments = &cr;
        VkSubpassDependency dep{};
        dep.srcSubpass = VK_SUBPASS_EXTERNAL; dep.dstSubpass = 0;
        dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        VkRenderPassCreateInfo rpci{};
        rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpci.attachmentCount = 1; rpci.pAttachments = &ad;
        rpci.subpassCount = 1; rpci.pSubpasses = &sp;
        rpci.dependencyCount = 1; rpci.pDependencies = &dep;
        if (vkCreateRenderPass(dev, &rpci, nullptr, &swapRP_) != VK_SUCCESS) {
            HPD_LOGE("vkCreateRenderPass(swapRP_) failed");
            return false;
        }
    }

    // Descriptor layouts & pool
    VkDescriptorSetLayoutBinding sceneBindings[3]{
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dsl1{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 3, sceneBindings};
    vkCreateDescriptorSetLayout(dev, &dsl1, nullptr, &sceneDSL_);

    VkDescriptorSetLayoutBinding skinBindings[7]{
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {5, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dslSkin{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 7, skinBindings};
    vkCreateDescriptorSetLayout(dev, &dslSkin, nullptr, &skinDSL_);

    VkDescriptorSetLayoutBinding oneTex{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dsl2{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 1, &oneTex};
    vkCreateDescriptorSetLayout(dev, &dsl2, nullptr, &brightDSL_);

    VkDescriptorSetLayoutBinding compBindings[3]{
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dsl3{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 3, compBindings};
    vkCreateDescriptorSetLayout(dev, &dsl3, nullptr, &compDSL_);

    VkDescriptorPoolSize poolSizes[3]{
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 24},
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 12, 3, poolSizes};
    vkCreateDescriptorPool(dev, &dpci, nullptr, &descPool_);

    auto allocDS = [&](VkDescriptorSetLayout dsl) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, descPool_, 1, &dsl};
        VkDescriptorSet ds = VK_NULL_HANDLE;
        vkAllocateDescriptorSets(dev, &ai, &ds);
        return ds;
    };
    sceneDS_ = allocDS(sceneDSL_);
    skinDS_ = allocDS(skinDSL_);
    brightDS_ = allocDS(brightDSL_);
    blurDSA_ = allocDS(brightDSL_);
    blurDSB_ = allocDS(brightDSL_);
    compDS_ = allocDS(compDSL_);

    VkDescriptorBufferInfo uboInfo{sceneUBO_.buffer, 0, sizeof(SceneUBO)};
    VkDescriptorBufferInfo ssboInfo{muscleSSBO_.buffer, 0, sizeof(float) * kMaxMuscles};
    VkDescriptorBufferInfo skinInfo{skinSSBO_.buffer, 0, sizeof(Mat4) * kMaxMuscles};
    VkDescriptorImageInfo atlasInfo{linearSampler_, humanAtlasImg_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo normalInfo{linearSampler_, humanNormalImg_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo ormInfo{linearSampler_, humanOrmImg_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet bw[8]{};
    bw[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; bw[0].dstSet = sceneDS_; bw[0].dstBinding = 0; bw[0].descriptorCount = 1; bw[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; bw[0].pBufferInfo = &uboInfo;
    bw[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; bw[1].dstSet = sceneDS_; bw[1].dstBinding = 1; bw[1].descriptorCount = 1; bw[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; bw[1].pBufferInfo = &ssboInfo;
    bw[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; bw[2].dstSet = skinDS_;  bw[2].dstBinding = 0; bw[2].descriptorCount = 1; bw[2].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; bw[2].pBufferInfo = &uboInfo;
    bw[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; bw[3].dstSet = skinDS_;  bw[3].dstBinding = 1; bw[3].descriptorCount = 1; bw[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; bw[3].pBufferInfo = &ssboInfo;
    bw[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; bw[4].dstSet = skinDS_;  bw[4].dstBinding = 3; bw[4].descriptorCount = 1; bw[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; bw[4].pBufferInfo = &skinInfo;
    bw[5].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; bw[5].dstSet = skinDS_;  bw[5].dstBinding = 4; bw[5].descriptorCount = 1; bw[5].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; bw[5].pImageInfo = &atlasInfo;
    bw[6].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; bw[6].dstSet = skinDS_;  bw[6].dstBinding = 5; bw[6].descriptorCount = 1; bw[6].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; bw[6].pImageInfo = &normalInfo;
    bw[7].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; bw[7].dstSet = skinDS_;  bw[7].dstBinding = 6; bw[7].descriptorCount = 1; bw[7].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; bw[7].pImageInfo = &ormInfo;
    vkUpdateDescriptorSets(dev, 8, bw, 0, nullptr);

    // Common pipeline states
    VkDynamicState dynS[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, dynS};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1, nullptr};
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cbaOpaque{}; cbaOpaque.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cbOpaque{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cbaOpaque};
    VkPipelineDepthStencilStateCreateInfo dsOn{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    dsOn.depthTestEnable = VK_TRUE; dsOn.depthWriteEnable = VK_TRUE; dsOn.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipelineDepthStencilStateCreateInfo dsOff{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineRasterizationStateCreateInfo rsBack{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rsBack.polygonMode = VK_POLYGON_MODE_FILL; rsBack.cullMode = VK_CULL_MODE_BACK_BIT; rsBack.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; rsBack.lineWidth = 1.0f;
    VkPipelineRasterizationStateCreateInfo rsNone = rsBack; rsNone.cullMode = VK_CULL_MODE_NONE;

    VkVertexInputBindingDescription meshBind{0, sizeof(MeshVertex), VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputAttributeDescription meshAttr[2]{
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32B32_SFLOAT, sizeof(float) * 3},
    };
    VkPipelineVertexInputStateCreateInfo meshVI{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &meshBind, 2, meshAttr};
    VkPipelineInputAssemblyStateCreateInfo triIA{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
    VkPipelineVertexInputStateCreateInfo emptyVI{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};

    // Shadow pipeline
    {
        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(ShadowPush)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 0, nullptr, 1, &pcr};
        vkCreatePipelineLayout(dev, &plci, nullptr, &shadowPL_);
        VkShaderModule vm = ctx.LoadShaderModule("shaders/shadow.vert.spv");
        auto st = MakeStage(VK_SHADER_STAGE_VERTEX_BIT, vm);
        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.stageCount = 1; gpci.pStages = &st; gpci.pVertexInputState = &meshVI; gpci.pInputAssemblyState = &triIA;
        gpci.pViewportState = &vp; gpci.pRasterizationState = &rsBack; gpci.pMultisampleState = &ms;
        gpci.pDepthStencilState = &dsOn; gpci.pDynamicState = &dyn; gpci.layout = shadowPL_; gpci.renderPass = shadowRP_;
        vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &shadowPipe_);
        vkDestroyShaderModule(dev, vm, nullptr);
    }

    // PBR + X-Ray pipeline
    {
        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PbrPush)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &sceneDSL_, 1, &pcr};
        vkCreatePipelineLayout(dev, &plci, nullptr, &pbrPL_);
        VkShaderModule vm = ctx.LoadShaderModule("shaders/pbr_xray.vert.spv");
        VkShaderModule fm = ctx.LoadShaderModule("shaders/pbr_xray.frag.spv");
        VkPipelineShaderStageCreateInfo sts[2]{MakeStage(VK_SHADER_STAGE_VERTEX_BIT, vm), MakeStage(VK_SHADER_STAGE_FRAGMENT_BIT, fm)};
        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.stageCount = 2; gpci.pStages = sts; gpci.pVertexInputState = &meshVI; gpci.pInputAssemblyState = &triIA;
        gpci.pViewportState = &vp; gpci.pRasterizationState = &rsNone; gpci.pMultisampleState = &ms;
        gpci.pDepthStencilState = &dsOn; gpci.pColorBlendState = &cbOpaque; gpci.pDynamicState = &dyn;
        gpci.layout = pbrPL_; gpci.renderPass = hdrRP_;
        vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &pbrPipe_);
        vkDestroyShaderModule(dev, vm, nullptr); vkDestroyShaderModule(dev, fm, nullptr);
    }

    // GPU-Skinned PBR + X-Ray & Shadow pipelines
    {
        VkVertexInputBindingDescription sb{0, sizeof(SkinnedVertex), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription sa[7]{
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT,    offsetof(SkinnedVertex, pos)},
            {1, 0, VK_FORMAT_R32G32B32_SFLOAT,    offsetof(SkinnedVertex, normal)},
            {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(SkinnedVertex, colorRough)},
            {3, 0, VK_FORMAT_R32G32B32A32_UINT,   offsetof(SkinnedVertex, joints)},
            {4, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(SkinnedVertex, weights)},
            {5, 0, VK_FORMAT_R32_SFLOAT,          offsetof(SkinnedVertex, sss)},
            {6, 0, VK_FORMAT_R32G32_SFLOAT,       offsetof(SkinnedVertex, uv)},
        };
        VkPipelineVertexInputStateCreateInfo svi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &sb, 7, sa};

        // Shadow skin pipeline
        VkPushConstantRange spcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Mat4) + sizeof(float) * 4};
        VkPipelineLayoutCreateInfo splci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &skinDSL_, 1, &spcr};
        vkCreatePipelineLayout(dev, &splci, nullptr, &shadowSkinPL_);
        VkShaderModule svm = ctx.LoadShaderModule("shaders/shadow_skin.vert.spv");
        auto sst = MakeStage(VK_SHADER_STAGE_VERTEX_BIT, svm);
        VkGraphicsPipelineCreateInfo sgp{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        sgp.stageCount = 1; sgp.pStages = &sst; sgp.pVertexInputState = &svi; sgp.pInputAssemblyState = &triIA;
        sgp.pViewportState = &vp; sgp.pRasterizationState = &rsNone; sgp.pMultisampleState = &ms;
        sgp.pDepthStencilState = &dsOn; sgp.pDynamicState = &dyn; sgp.layout = shadowSkinPL_; sgp.renderPass = shadowRP_;
        vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &sgp, nullptr, &shadowSkinPipe_);
        vkDestroyShaderModule(dev, svm, nullptr);

        // PBR skin pipeline
        VkPushConstantRange ppcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float) * 4};
        VkPipelineLayoutCreateInfo pplci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &skinDSL_, 1, &ppcr};
        vkCreatePipelineLayout(dev, &pplci, nullptr, &pbrSkinPL_);
        VkShaderModule pvm = ctx.LoadShaderModule("shaders/pbr_skin.vert.spv");
        VkShaderModule pfm = ctx.LoadShaderModule("shaders/pbr_skin.frag.spv");
        VkPipelineShaderStageCreateInfo psts[2]{MakeStage(VK_SHADER_STAGE_VERTEX_BIT, pvm), MakeStage(VK_SHADER_STAGE_FRAGMENT_BIT, pfm)};
        VkGraphicsPipelineCreateInfo pgp{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        pgp.stageCount = 2; pgp.pStages = psts; pgp.pVertexInputState = &svi; pgp.pInputAssemblyState = &triIA;
        pgp.pViewportState = &vp; pgp.pRasterizationState = &rsNone; pgp.pMultisampleState = &ms;
        pgp.pDepthStencilState = &dsOn; pgp.pColorBlendState = &cbOpaque; pgp.pDynamicState = &dyn;
        pgp.layout = pbrSkinPL_; pgp.renderPass = hdrRP_;
        vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &pgp, nullptr, &pbrSkinPipe_);
        vkDestroyShaderModule(dev, pvm, nullptr); vkDestroyShaderModule(dev, pfm, nullptr);
    }

    // Line pipeline (COM plumb line, support polygon, lock-on ring, target marker)
    {
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &sceneDSL_, 0, nullptr};
        vkCreatePipelineLayout(dev, &plci, nullptr, &linePL_);
        VkShaderModule vm = ctx.LoadShaderModule("shaders/line.vert.spv");
        VkShaderModule fm = ctx.LoadShaderModule("shaders/line.frag.spv");
        VkPipelineShaderStageCreateInfo sts[2]{MakeStage(VK_SHADER_STAGE_VERTEX_BIT, vm), MakeStage(VK_SHADER_STAGE_FRAGMENT_BIT, fm)};
        VkVertexInputBindingDescription lb{0, sizeof(LineVertex), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription la[2]{
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
            {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, sizeof(float) * 3},
        };
        VkPipelineVertexInputStateCreateInfo lvi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, nullptr, 0, 1, &lb, 2, la};
        VkPipelineInputAssemblyStateCreateInfo lia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_LINE_LIST, VK_FALSE};
        VkPipelineColorBlendAttachmentState cbaA{};
        cbaA.blendEnable = VK_TRUE; cbaA.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA; cbaA.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cbaA.colorBlendOp = VK_BLEND_OP_ADD; cbaA.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE; cbaA.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        cbaA.alphaBlendOp = VK_BLEND_OP_ADD; cbaA.colorWriteMask = 0xF;
        VkPipelineColorBlendStateCreateInfo cbA{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, VK_FALSE, VK_LOGIC_OP_COPY, 1, &cbaA};
        VkPipelineDepthStencilStateCreateInfo dsL = dsOn; dsL.depthWriteEnable = VK_FALSE;
        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.stageCount = 2; gpci.pStages = sts; gpci.pVertexInputState = &lvi; gpci.pInputAssemblyState = &lia;
        gpci.pViewportState = &vp; gpci.pRasterizationState = &rsNone; gpci.pMultisampleState = &ms;
        gpci.pDepthStencilState = &dsL; gpci.pColorBlendState = &cbA; gpci.pDynamicState = &dyn;
        gpci.layout = linePL_; gpci.renderPass = hdrRP_;
        vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &linePipe_);
        vkDestroyShaderModule(dev, vm, nullptr); vkDestroyShaderModule(dev, fm, nullptr);
    }

    VkShaderModule fsVert = ctx.LoadShaderModule("shaders/fullscreen.vert.spv");

    // Bright extract
    {
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &brightDSL_, 0, nullptr};
        vkCreatePipelineLayout(dev, &plci, nullptr, &brightPL_);
        VkShaderModule fm = ctx.LoadShaderModule("shaders/post_bright.frag.spv");
        VkPipelineShaderStageCreateInfo sts[2]{MakeStage(VK_SHADER_STAGE_VERTEX_BIT, fsVert), MakeStage(VK_SHADER_STAGE_FRAGMENT_BIT, fm)};
        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.stageCount = 2; gpci.pStages = sts; gpci.pVertexInputState = &emptyVI; gpci.pInputAssemblyState = &triIA;
        gpci.pViewportState = &vp; gpci.pRasterizationState = &rsNone; gpci.pMultisampleState = &ms;
        gpci.pDepthStencilState = &dsOff; gpci.pColorBlendState = &cbOpaque; gpci.pDynamicState = &dyn;
        gpci.layout = brightPL_; gpci.renderPass = postRP_;
        vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &brightPipe_);
        vkDestroyShaderModule(dev, fm, nullptr);
    }

    // Blur
    {
        VkPushConstantRange pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(float) * 2};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &brightDSL_, 1, &pcr};
        vkCreatePipelineLayout(dev, &plci, nullptr, &blurPL_);
        VkShaderModule fm = ctx.LoadShaderModule("shaders/post_blur.frag.spv");
        VkPipelineShaderStageCreateInfo sts[2]{MakeStage(VK_SHADER_STAGE_VERTEX_BIT, fsVert), MakeStage(VK_SHADER_STAGE_FRAGMENT_BIT, fm)};
        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.stageCount = 2; gpci.pStages = sts; gpci.pVertexInputState = &emptyVI; gpci.pInputAssemblyState = &triIA;
        gpci.pViewportState = &vp; gpci.pRasterizationState = &rsNone; gpci.pMultisampleState = &ms;
        gpci.pDepthStencilState = &dsOff; gpci.pColorBlendState = &cbOpaque; gpci.pDynamicState = &dyn;
        gpci.layout = blurPL_; gpci.renderPass = postRP_;
        vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &blurPipe_);
        vkDestroyShaderModule(dev, fm, nullptr);
    }

    // Composite (HDR + Bloom + DoF + ACES + Quake Radial Blur)
    {
        VkPushConstantRange pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(float) * 4};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &compDSL_, 1, &pcr};
        vkCreatePipelineLayout(dev, &plci, nullptr, &compPL_);
        VkShaderModule fm = ctx.LoadShaderModule("shaders/post_composite.frag.spv");
        VkPipelineShaderStageCreateInfo sts[2]{MakeStage(VK_SHADER_STAGE_VERTEX_BIT, fsVert), MakeStage(VK_SHADER_STAGE_FRAGMENT_BIT, fm)};
        VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        gpci.stageCount = 2; gpci.pStages = sts; gpci.pVertexInputState = &emptyVI; gpci.pInputAssemblyState = &triIA;
        gpci.pViewportState = &vp; gpci.pRasterizationState = &rsNone; gpci.pMultisampleState = &ms;
        gpci.pDepthStencilState = &dsOff; gpci.pColorBlendState = &cbOpaque; gpci.pDynamicState = &dyn;
        gpci.layout = compPL_; gpci.renderPass = swapRP_;
        vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &compPipe_);
        vkDestroyShaderModule(dev, fm, nullptr);
    }

    vkDestroyShaderModule(dev, fsVert, nullptr);
    return true;
}

bool VulkanRenderer::Init(VulkanContext& ctx) {
    if (!CreateProceduralMeshes(ctx)) { HPD_LOGE("CreateProceduralMeshes failed"); return false; }
    if (!CreateDescriptorsAndPipelines(ctx)) { HPD_LOGE("CreateDescriptorsAndPipelines failed"); return false; }
    if (!CreateRenderTargets(ctx)) { HPD_LOGE("CreateRenderTargets failed"); return false; }
    if (!particles_.Init(ctx, hdrRP_)) { HPD_LOGE("particles_.Init failed"); return false; }
    if (!overlay_.Init(ctx, swapRP_)) { HPD_LOGE("overlay_.Init failed"); return false; }
    HPD_LOGI("VulkanRenderer initialized OK (shadow=%p pbr=%p line=%p bright=%p blur=%p comp=%p)",
             (void*)shadowPipe_, (void*)pbrPipe_, (void*)linePipe_,
             (void*)brightPipe_, (void*)blurPipe_, (void*)compPipe_);
    return shadowPipe_ && pbrPipe_ && linePipe_ && brightPipe_ && blurPipe_ && compPipe_;
}

void VulkanRenderer::Shutdown(VulkanContext& ctx) {
    VkDevice dev = ctx.Device();
    if (!dev) return;
    vkDeviceWaitIdle(dev);
    overlay_.Shutdown(ctx);
    particles_.Shutdown(ctx);
    DestroyRenderTargets(ctx);
    auto dPipe = [&](VkPipeline& p) { if (p) { vkDestroyPipeline(dev, p, nullptr); p = VK_NULL_HANDLE; } };
    auto dPL = [&](VkPipelineLayout& l) { if (l) { vkDestroyPipelineLayout(dev, l, nullptr); l = VK_NULL_HANDLE; } };
    dPipe(shadowPipe_); dPL(shadowPL_);
    dPipe(shadowSkinPipe_); dPL(shadowSkinPL_);
    dPipe(pbrPipe_); dPL(pbrPL_);
    dPipe(pbrSkinPipe_); dPL(pbrSkinPL_);
    dPipe(linePipe_); dPL(linePL_);
    dPipe(brightPipe_); dPL(brightPL_);
    dPipe(blurPipe_); dPL(blurPL_);
    dPipe(compPipe_); dPL(compPL_);
    if (descPool_) { vkDestroyDescriptorPool(dev, descPool_, nullptr); descPool_ = VK_NULL_HANDLE; }
    if (sceneDSL_) { vkDestroyDescriptorSetLayout(dev, sceneDSL_, nullptr); sceneDSL_ = VK_NULL_HANDLE; }
    if (skinDSL_) { vkDestroyDescriptorSetLayout(dev, skinDSL_, nullptr); skinDSL_ = VK_NULL_HANDLE; }
    if (brightDSL_) { vkDestroyDescriptorSetLayout(dev, brightDSL_, nullptr); brightDSL_ = VK_NULL_HANDLE; }
    if (compDSL_) { vkDestroyDescriptorSetLayout(dev, compDSL_, nullptr); compDSL_ = VK_NULL_HANDLE; }
    if (shadowSampler_) { vkDestroySampler(dev, shadowSampler_, nullptr); shadowSampler_ = VK_NULL_HANDLE; }
    if (linearSampler_) { vkDestroySampler(dev, linearSampler_, nullptr); linearSampler_ = VK_NULL_HANDLE; }
    if (depthSampler_) { vkDestroySampler(dev, depthSampler_, nullptr); depthSampler_ = VK_NULL_HANDLE; }
    ctx.DestroyBuffer(boxVB_); ctx.DestroyBuffer(boxIB_);
    ctx.DestroyBuffer(sphereVB_); ctx.DestroyBuffer(sphereIB_);
    ctx.DestroyBuffer(floorVB_); ctx.DestroyBuffer(lineVB_);
    ctx.DestroyBuffer(skinVB_); ctx.DestroyBuffer(skinIB_);
    ctx.DestroyImage(humanAtlasImg_);
    ctx.DestroyImage(humanNormalImg_);
    ctx.DestroyImage(humanOrmImg_);
    ctx.DestroyBuffer(sceneUBO_); ctx.DestroyBuffer(muscleSSBO_); ctx.DestroyBuffer(skinSSBO_);
}

bool VulkanRenderer::OnResize(VulkanContext& ctx) {
    DestroyRenderTargets(ctx);
    return CreateRenderTargets(ctx);
}

Mat4 VulkanRenderer::BoneModelMatrix(const Mat4& boneWorld, int boneIdx) const {
    // Matches phc_humanoid.xml local geometry after right-handed basis change (Vulkan Y-up, +Z fwd, +X left)
    // Drawn with unit sphere (radius 1.0) so all body segments are smooth, organic, rounded anatomical shapes!
    Vec3 scale{0.08f, 0.08f, 0.08f};
    Vec3 offset{0.0f, 0.0f, 0.0f};
    switch (boneIdx) {
    case kBonePelvis:    scale = {0.155f, 0.095f, 0.105f}; offset = {0.0f, 0.01f, 0.0f}; break;
    case kBoneSpine:     scale = {0.130f, 0.125f, 0.098f}; offset = {0.0f, 0.085f, 0.0f}; break;
    case kBoneChest:     scale = {0.178f, 0.150f, 0.118f}; offset = {0.0f, 0.135f, 0.008f}; break;
    case kBoneHead:      scale = {0.092f, 0.112f, 0.098f}; offset = {0.0f, 0.105f, 0.006f}; break;
    case kBoneRUpperArm:
    case kBoneLUpperArm: scale = {0.052f, 0.165f, 0.052f}; offset = {0.0f, -0.145f, 0.0f}; break;
    case kBoneRForearm:
    case kBoneLForearm:  scale = {0.042f, 0.145f, 0.042f}; offset = {0.0f, -0.125f, 0.0f}; break;
    case kBoneRHand:
    case kBoneLHand:     scale = {0.036f, 0.052f, 0.028f}; offset = {0.0f, -0.045f, 0.0f}; break;
    case kBoneRThigh:
    case kBoneLThigh:    scale = {0.080f, 0.235f, 0.082f}; offset = {0.0f, -0.205f, 0.0f}; break;
    case kBoneRShin:
    case kBoneLShin:     scale = {0.058f, 0.220f, 0.062f}; offset = {0.0f, -0.200f, -0.006f}; break;
    case kBoneRFoot:
    case kBoneLFoot:     scale = {0.052f, 0.036f, 0.115f}; offset = {0.0f, -0.026f, 0.055f}; break;
    default: break;
    }
    return boneWorld * Mat4::translation(offset) * Mat4::scale(scale);
}

int VulkanRenderer::FindLockedAgent(const SimulationSnapshot& snap, const Mat4& viewProj) const {
    int bestId = -1;
    float bestDist2 = std::numeric_limits<float>::max();
    for (const auto& a : snap.agents) {
        const Vec4 clip = viewProj.transform({a.chestCenter.x, a.chestCenter.y, a.chestCenter.z, 1.0f});
        if (clip.w <= 0.1f) continue;
        const float sx = (clip.x / clip.w) * 0.5f + 0.5f;
        const float sy = (clip.y / clip.w) * 0.5f + 0.5f;
        const float d2 = (sx - 0.5f) * (sx - 0.5f) + (sy - 0.5f) * (sy - 0.5f);
        if (d2 < bestDist2) {
            bestDist2 = d2;
            bestId = a.id;
        }
    }
    return bestId;
}

bool VulkanRenderer::ScreenToGround(const Vec2& normPos, const Mat4& viewProj, Vec3& outWorld) const {
    Mat4 invVP{};
    if (!viewProj.invert(invVP)) return false;
    const float ndcX = normPos.x * 2.0f - 1.0f;
    const float ndcY = normPos.y * 2.0f - 1.0f;
    Vec4 pNear = invVP.transform({ndcX, ndcY, 0.0f, 1.0f});
    Vec4 pFar = invVP.transform({ndcX, ndcY, 1.0f, 1.0f});
    if (std::fabs(pNear.w) < 1e-5f || std::fabs(pFar.w) < 1e-5f) return false;
    const Vec3 ro{pNear.x / pNear.w, pNear.y / pNear.w, pNear.z / pNear.w};
    const Vec3 rf{pFar.x / pFar.w, pFar.y / pFar.w, pFar.z / pFar.w};
    const Vec3 rd = (rf - ro).normalized({0.0f, -1.0f, 0.0f});
    if (std::fabs(rd.y) < 1e-4f) return false;
    const float t = -ro.y / rd.y;
    if (t < 0.0f || t > 80.0f) return false;
    outWorld = ro + rd * t;
    return true;
}

void VulkanRenderer::BuildLineGeometry(const SimulationSnapshot& snap, const RenderSettings& settings) {
    lineVerts_.clear();

    // Bright, unmistakable target marker beacon (pulsing concentric rings + vertical light pillar!)
    if (snap.targetMarker.active) {
        const float p = 0.5f + 0.5f * std::sin(snap.targetMarker.pulsePhase * 1.4f);
        const Vec3 tp{snap.targetMarker.position.x, 0.03f, snap.targetMarker.position.z};
        PushCircle(lineVerts_, tp, 0.34f + 0.32f * p, 0.20f, 1.00f, 1.00f, 0.95f, 36);
        PushCircle(lineVerts_, tp, 0.18f, 1.00f, 0.92f, 0.25f, 1.00f, 24);
        lineVerts_.push_back({{tp.x, tp.y, tp.z}, {0.20f, 1.00f, 1.00f, 0.95f}});
        lineVerts_.push_back({{tp.x, 1.45f, tp.z}, {1.00f, 0.95f, 0.35f, 0.20f}});
        // Small hovering diamond at top of pillar
        const float hy = 1.05f + 0.12f * p;
        const float hr = 0.12f;
        lineVerts_.push_back({{tp.x, hy + hr, tp.z}, {1.0f, 0.95f, 0.25f, 0.95f}});
        lineVerts_.push_back({{tp.x + hr, hy, tp.z}, {0.2f, 1.0f, 1.0f, 0.95f}});
        lineVerts_.push_back({{tp.x + hr, hy, tp.z}, {0.2f, 1.0f, 1.0f, 0.95f}});
        lineVerts_.push_back({{tp.x, hy - hr, tp.z}, {1.0f, 0.95f, 0.25f, 0.95f}});
        lineVerts_.push_back({{tp.x, hy - hr, tp.z}, {1.0f, 0.95f, 0.25f, 0.95f}});
        lineVerts_.push_back({{tp.x - hr, hy, tp.z}, {0.2f, 1.0f, 1.0f, 0.95f}});
        lineVerts_.push_back({{tp.x - hr, hy, tp.z}, {0.2f, 1.0f, 1.0f, 0.95f}});
        lineVerts_.push_back({{tp.x, hy + hr, tp.z}, {1.0f, 0.95f, 0.25f, 0.95f}});
    }

    for (const auto& a : snap.agents) {
        // Unmistakable lock-on indicator: bright golden-cyan DOUBLE foot ring + overhead marker!
        if (a.id == settings.lockedAgentId) {
            const float pulse = 0.5f + 0.5f * std::sin(static_cast<float>(snap.simTimeSeconds) * 5.0f);
            PushCircle(lineVerts_, {a.rootPosition.x, 0.028f, a.rootPosition.z}, 0.52f, 1.00f, 0.85f, 0.18f, 0.98f, 36);
            PushCircle(lineVerts_, {a.rootPosition.x, 0.028f, a.rootPosition.z}, 0.64f + 0.06f * pulse, 0.20f, 0.95f, 1.00f, 0.88f, 36);
            // Overhead diamond chevron so target is obvious even in a crowd of 32 agents!
            const float hx = a.chestCenter.x;
            const float hz = a.chestCenter.z;
            const float hy = a.chestCenter.y + 0.68f + 0.06f * pulse;
            const float r = 0.10f;
            lineVerts_.push_back({{hx, hy - r, hz}, {1.00f, 0.86f, 0.16f, 1.00f}});
            lineVerts_.push_back({{hx + r, hy + r, hz}, {1.00f, 0.86f, 0.16f, 1.00f}});
            lineVerts_.push_back({{hx, hy - r, hz}, {1.00f, 0.86f, 0.16f, 1.00f}});
            lineVerts_.push_back({{hx - r, hy + r, hz}, {1.00f, 0.86f, 0.16f, 1.00f}});
            lineVerts_.push_back({{hx - r, hy + r, hz}, {0.20f, 0.95f, 1.00f, 0.95f}});
            lineVerts_.push_back({{hx + r, hy + r, hz}, {0.20f, 0.95f, 1.00f, 0.95f}});
        }
        // X-Ray COM plumb line & support polygon
        if (settings.xrayBlend > 0.05f) {
            const float alpha = settings.xrayBlend * 0.95f;
            lineVerts_.push_back({{a.centerOfMass.x, a.centerOfMass.y, a.centerOfMass.z}, {1.0f, 0.90f, 0.20f, alpha}});
            lineVerts_.push_back({{a.centerOfMass.x, 0.02f, a.centerOfMass.z}, {1.0f, 0.45f, 0.10f, alpha}});
            if (a.leftFootGrounded) {
                PushCircle(lineVerts_, {a.leftFootPos.x, 0.025f, a.leftFootPos.z}, 0.13f, 0.20f, 1.0f, 0.55f, alpha, 16);
            }
            if (a.rightFootGrounded) {
                PushCircle(lineVerts_, {a.rightFootPos.x, 0.025f, a.rightFootPos.z}, 0.13f, 0.20f, 1.0f, 0.55f, alpha, 16);
            }
            if (a.leftFootGrounded && a.rightFootGrounded) {
                lineVerts_.push_back({{a.leftFootPos.x, 0.025f, a.leftFootPos.z}, {0.15f, 1.0f, 0.65f, alpha}});
                lineVerts_.push_back({{a.rightFootPos.x, 0.025f, a.rightFootPos.z}, {0.15f, 1.0f, 0.65f, alpha}});
            }
        }
    }
    if (!lineVerts_.empty() && lineVerts_.size() <= kMaxLineVerts) {
        std::memcpy(lineVB_.mapped, lineVerts_.data(), lineVerts_.size() * sizeof(LineVertex));
    }
}

void VulkanRenderer::RenderFrame(VulkanContext& ctx,
                                 const SimulationSnapshot& snap,
                                 const InputHandler& input,
                                 const RenderSettings& settings,
                                 const Mat4& viewProj,
                                 const Vec3& camPos,
                                 float dt) {
    uint32_t imgIdx = 0;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (!ctx.BeginFrame(imgIdx, cmd)) return;

    const VkExtent2D ext = ctx.SwapchainExtent();
    const Vec3 lightDir = Vec3{0.48f, 0.78f, 0.40f}.normalized();
    const Mat4 lightVP = Mat4::orthoVulkan(-4.5f, 4.5f, -4.5f, 4.5f, 1.0f, 24.0f) *
                         Mat4::lookAt(lightDir * 12.0f, {0.0f, 0.5f, 0.0f}, {0.0f, 1.0f, 0.0f});

    // Update UBO + Muscle SSBO
    SceneUBO ubo{};
    ubo.viewProj = viewProj;
    ubo.lightVP = lightVP;
    ubo.camPos_xray = {camPos.x, camPos.y, camPos.z, settings.xrayBlend};
    ubo.lightDir_ice = {lightDir.x, lightDir.y, lightDir.z, settings.iceBlend};
    ubo.time_quake = {static_cast<float>(snap.simTimeSeconds), settings.quakeStrength, settings.focusDepth,
                      static_cast<float>(ext.width) / std::max(1.0f, static_cast<float>(ext.height))};
    std::memcpy(sceneUBO_.mapped, &ubo, sizeof(ubo));

    auto* mArr = static_cast<float*>(muscleSSBO_.mapped);
    auto* sArr = static_cast<Mat4*>(skinSSBO_.mapped);
    for (size_t ai = 0; ai < snap.agents.size() && (ai + 1) * kBoneCount <= kMaxMuscles; ++ai) {
        const auto& a = snap.agents[ai];
        const Mat4 bodyScale = Mat4::scale({a.widthScale, a.heightScale, a.widthScale});
        for (size_t bi = 0; bi < kBoneCount; ++bi) {
            mArr[ai * kBoneCount + bi] = (bi < a.muscleActivations.size()) ? a.muscleActivations[bi] : 0.1f;
            if (bi < a.boneTransforms.size()) {
                sArr[ai * kBoneCount + bi] = a.boneTransforms[bi] * bodyScale * invBind_[bi];
            } else {
                sArr[ai * kBoneCount + bi] = Mat4::identity();
            }
        }
    }

    // Update GPU particles
    particles_.EmitEvents(snap.particleEvents);
    particles_.DispatchUpdate(cmd, dt, static_cast<float>(snap.simTimeSeconds));
    BuildLineGeometry(snap, settings);

    const VkDeviceSize zeroOff = 0;

    // 1) Shadow Map Pass
    {
        VkClearValue clr{}; clr.depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rbi.renderPass = shadowRP_; rbi.framebuffer = shadowFB_;
        rbi.renderArea.extent = {kShadowSize, kShadowSize};
        rbi.clearValueCount = 1; rbi.pClearValues = &clr;
        vkCmdBeginRenderPass(cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        VkViewport vp{0, 0, static_cast<float>(kShadowSize), static_cast<float>(kShadowSize), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {kShadowSize, kShadowSize}};
        vkCmdSetViewport(cmd, 0, 1, &vp); vkCmdSetScissor(cmd, 0, 1, &sc);
        // Shadow map pass (GPU-skinned seamless human mesh!)
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowSkinPipe_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowSkinPL_, 0, 1, &skinDS_, 0, nullptr);
        vkCmdBindVertexBuffers(cmd, 0, 1, &skinVB_.buffer, &zeroOff);
        vkCmdBindIndexBuffer(cmd, skinIB_.buffer, 0, VK_INDEX_TYPE_UINT32);
        for (size_t ai = 0; ai < snap.agents.size() && (ai + 1) * kBoneCount <= kMaxMuscles; ++ai) {
            struct { Mat4 lvp; float agentIdx; float p0; float p1; float p2; } sp{lightVP, static_cast<float>(ai), 0.0f, 0.0f, 0.0f};
            vkCmdPushConstants(cmd, shadowSkinPL_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(sp), &sp);
            vkCmdDrawIndexed(cmd, skinIndexCount_, 1, 0, 0, 0);
        }
        vkCmdEndRenderPass(cmd);
    }

    // 2) HDR Main Pass (Floor + Agents + Balls + Lines + GPU Particles)
    {
        VkClearValue clr[2]{};
        clr[0].color = {{0.045f, 0.06f, 0.09f, 1.0f}};
        clr[1].depthStencil = {1.0f, 0};
        VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rbi.renderPass = hdrRP_; rbi.framebuffer = hdrFB_;
        rbi.renderArea.extent = ext;
        rbi.clearValueCount = 2; rbi.pClearValues = clr;
        vkCmdBeginRenderPass(cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);

        VkViewport vp{0, 0, static_cast<float>(ext.width), static_cast<float>(ext.height), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, ext};
        vkCmdSetViewport(cmd, 0, 1, &vp); vkCmdSetScissor(cmd, 0, 1, &sc);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pbrPipe_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pbrPL_, 0, 1, &sceneDS_, 0, nullptr);

        // Floor (reflects real elastic spring-floor displacement while camera stays fixed!)
        PbrPush fpc{Mat4::translation({0.0f, snap.earthquakeVisualOffset, 0.0f}), {0.15f, 0.17f, 0.21f, 0.6f}, {0.05f, -1.0f, 1.0f, 0.0f}};
        vkCmdPushConstants(cmd, pbrPL_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(fpc), &fpc);
        vkCmdBindVertexBuffers(cmd, 0, 1, &floorVB_.buffer, &zeroOff);
        vkCmdDraw(cmd, 6, 1, 0, 0);

        // Agents: single-draw GPU Linear Blend Skinned seamless anatomical human mesh!
        if (pbrSkinPipe_ && skinIndexCount_ > 0) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pbrSkinPipe_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pbrSkinPL_, 0, 1, &skinDS_, 0, nullptr);
            vkCmdBindVertexBuffers(cmd, 0, 1, &skinVB_.buffer, &zeroOff);
            vkCmdBindIndexBuffer(cmd, skinIB_.buffer, 0, VK_INDEX_TYPE_UINT32);
            for (size_t ai = 0; ai < snap.agents.size() && (ai + 1) * kBoneCount <= kMaxMuscles; ++ai) {
                const auto& a = snap.agents[ai];
                const bool isLocked = (a.id == settings.lockedAgentId);
                const float boost = isLocked ? 1.28f : 1.00f;
                const float tint[4] = {
                    std::min(1.25f, a.shirtColor.x * boost + (isLocked ? 0.14f : 0.0f)),
                    std::min(1.25f, a.shirtColor.y * boost + (isLocked ? 0.10f : 0.0f)),
                    std::min(1.25f, a.shirtColor.z * boost),
                    static_cast<float>(ai),
                };
                vkCmdPushConstants(cmd, pbrSkinPL_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(tint), tint);
                vkCmdDrawIndexed(cmd, skinIndexCount_, 1, 0, 0, 0);
            }
        }

        // Thrown Balls (Glowing athletic orange-gold)
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pbrPipe_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pbrPL_, 0, 1, &sceneDS_, 0, nullptr);
        vkCmdBindVertexBuffers(cmd, 0, 1, &sphereVB_.buffer, &zeroOff);
        vkCmdBindIndexBuffer(cmd, sphereIB_.buffer, 0, VK_INDEX_TYPE_UINT16);
        for (const auto& b : snap.balls) {
            if (!b.active) continue;
            PbrPush pc{};
            pc.model = Mat4::fromTRS(b.position, b.rotation, {b.radius, b.radius, b.radius});
            pc.baseColor_rough = {1.85f, 0.48f, 0.16f, 0.24f};
            pc.params = {0.35f, -1.0f, 0.0f, 0.0f};
            vkCmdPushConstants(cmd, pbrPL_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
            vkCmdDrawIndexed(cmd, sphereIndexCount_, 1, 0, 0, 0);
        }

        // Debug/X-Ray/Target lines
        if (!lineVerts_.empty()) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, linePipe_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, linePL_, 0, 1, &sceneDS_, 0, nullptr);
            vkCmdBindVertexBuffers(cmd, 0, 1, &lineVB_.buffer, &zeroOff);
            vkCmdDraw(cmd, static_cast<uint32_t>(std::min(lineVerts_.size(), static_cast<size_t>(kMaxLineVerts))), 1, 0, 0);
        }

        // GPU Particles
        particles_.Draw(cmd, viewProj);
        vkCmdEndRenderPass(cmd);
    }

    // 3) Bloom Bright Extract -> BloomA
    const VkExtent2D bExt{bloomImgA_.width, bloomImgA_.height};
    {
        VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rbi.renderPass = postRP_; rbi.framebuffer = bloomFBA_; rbi.renderArea.extent = bExt;
        vkCmdBeginRenderPass(cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        VkViewport vp{0, 0, static_cast<float>(bExt.width), static_cast<float>(bExt.height), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, bExt};
        vkCmdSetViewport(cmd, 0, 1, &vp); vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, brightPipe_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, brightPL_, 0, 1, &brightDS_, 0, nullptr);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRenderPass(cmd);
    }

    // 4) Bloom Blur H (A->B) & V (B->A)
    {
        VkViewport vp{0, 0, static_cast<float>(bExt.width), static_cast<float>(bExt.height), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, bExt};
        // H
        VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rbi.renderPass = postRP_; rbi.framebuffer = bloomFBB_; rbi.renderArea.extent = bExt;
        vkCmdBeginRenderPass(cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdSetViewport(cmd, 0, 1, &vp); vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, blurPipe_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, blurPL_, 0, 1, &blurDSA_, 0, nullptr);
        const float dirH[2] = {1.0f / bExt.width, 0.0f};
        vkCmdPushConstants(cmd, blurPL_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(dirH), dirH);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRenderPass(cmd);
        // V
        rbi.framebuffer = bloomFBA_;
        vkCmdBeginRenderPass(cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdSetViewport(cmd, 0, 1, &vp); vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, blurPipe_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, blurPL_, 0, 1, &blurDSB_, 0, nullptr);
        const float dirV[2] = {0.0f, 1.0f / bExt.height};
        vkCmdPushConstants(cmd, blurPL_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(dirV), dirV);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        vkCmdEndRenderPass(cmd);
    }

    // 5) Final Composite (ACES + DoF + Quake Radial Blur) + OverlayUI
    {
        VkClearValue swClr{};
        swClr.color = {{0.045f, 0.06f, 0.09f, 1.0f}};
        VkRenderPassBeginInfo rbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        rbi.renderPass = swapRP_; rbi.framebuffer = swapFBs_[imgIdx]; rbi.renderArea.extent = ext;
        rbi.clearValueCount = 1; rbi.pClearValues = &swClr;
        vkCmdBeginRenderPass(cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
        VkViewport vp{0, 0, static_cast<float>(ext.width), static_cast<float>(ext.height), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, ext};
        vkCmdSetViewport(cmd, 0, 1, &vp); vkCmdSetScissor(cmd, 0, 1, &sc);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, compPipe_);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, compPL_, 0, 1, &compDS_, 0, nullptr);
        const float compPC[4] = {settings.focusDepth, settings.quakeStrength, settings.slowMoBlend, 1.05f};
        vkCmdPushConstants(cmd, compPL_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(compPC), compPC);
        vkCmdDraw(cmd, 3, 1, 0, 0);

        OverlayState ost{};
        ost.agentCount = static_cast<int>(snap.agents.size());
        ost.runOn = settings.runOn;
        ost.xrayOn = settings.xrayTargetOn;
        ost.iceOn = settings.iceOn;
        ost.tiltOn = settings.tiltOn;
        ost.slowMoOn = settings.slowMoHeld;
        overlay_.BuildAndDraw(cmd, input, ost);
        vkCmdEndRenderPass(cmd);
    }

    ctx.EndFrame(imgIdx);
}

} // namespace hpd
