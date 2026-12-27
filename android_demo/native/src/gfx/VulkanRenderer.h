#pragma once

#include <cstdint>
#include <vector>

#include "bridge/SimulationBridge.h"
#include "gfx/OverlayUI.h"
#include "gfx/ParticleSystem.h"
#include "gfx/SkinnedHumanMesh.h"
#include "gfx/VulkanContext.h"
#include "platform/InputHandler.h"

namespace hpd {

struct MeshVertex {
    float pos[3];
    float normal[3];
};

struct LineVertex {
    float pos[3];
    float color[4];
};

struct alignas(16) SceneUBO {
    Mat4 viewProj;
    Mat4 lightVP;
    Vec4 camPos_xray;
    Vec4 lightDir_ice;
    Vec4 time_quake;
    Vec4 xmas_params; // x=xmasBlend [0..1], y=time, z=nwyrBlend [0..1], w=0
};

struct MeshRange {
    uint32_t firstIndex = 0;
    uint32_t indexCount = 0;
};

struct alignas(16) ShadowPush {
    Mat4 lightVP;
    Mat4 model;
};

struct alignas(16) PbrPush {
    Mat4 model;
    Vec4 baseColor_rough;
    Vec4 params; // x=metallic, y=muscleIndex, z=isFloor, w=sss
};

struct RenderSettings {
    float xrayBlend = 0.0f;
    float iceBlend = 0.0f;
    float quakeStrength = 0.0f;
    float slowMoBlend = 0.0f;
    bool xrayTargetOn = false;
    bool xmasOn = false;
    float xmasBlend = 0.0f;
    bool nwyrOn = false;
    float nwyrBlend = 0.0f;
    bool runOn = false;
    int locoMode = 0; // 0=Walk, 1=Jog, 2=Sprint
    bool iceOn = false;
    bool tiltOn = false;
    bool slowMoHeld = false;
    int lockedAgentId = -1;
    float focusDepth = 7.2f;
};

class VulkanRenderer {
public:
    static constexpr uint32_t kShadowSize = 1024; // tight [-4.5, 4.5] ortho = identical 8.79mm/texel, 4x less GPU/BW!
    static constexpr uint32_t kMaxMuscles = 512; // 32 agents x 16 bones (4x upgrade!)
    static constexpr uint32_t kMaxLineVerts = 16384;
    static constexpr uint32_t kSnowCount = 260;
    static constexpr uint32_t kSnowVerts = kSnowCount * 6;

    bool Init(VulkanContext& ctx);
    void Shutdown(VulkanContext& ctx);
    bool OnResize(VulkanContext& ctx);

    void RenderFrame(VulkanContext& ctx,
                     const SimulationSnapshot& snap,
                     const InputHandler& input,
                     const RenderSettings& settings,
                     const Mat4& viewProj,
                     const Vec3& camPos,
                     float dt);

    int FindLockedAgent(const SimulationSnapshot& snap, const Mat4& viewProj) const;
    bool ScreenToGround(const Vec2& normPos, const Mat4& viewProj, Vec3& outWorld) const;

private:
    bool CreateProceduralMeshes(VulkanContext& ctx);
    bool CreateRenderTargets(VulkanContext& ctx);
    void DestroyRenderTargets(VulkanContext& ctx);
    bool CreateDescriptorsAndPipelines(VulkanContext& ctx);
    void BuildLineGeometry(const SimulationSnapshot& snap, const RenderSettings& settings);
    Mat4 BoneModelMatrix(const Mat4& boneWorld, int boneIdx) const;

    // Procedural unit meshes (cube, sphere, floor plane)
    BufferResource boxVB_{}, boxIB_{};
    uint32_t boxIndexCount_ = 0;
    BufferResource sphereVB_{}, sphereIB_{};
    uint32_t sphereIndexCount_ = 0;
    BufferResource floorVB_{};
    BufferResource lineVB_{};
    BufferResource skinVB_{};
    BufferResource skinIB_{};
    uint32_t skinIndexCount_ = 0;
    std::array<Mat4, kBoneCount> invBind_{};
    // Procedural license-clean Christmas & archetype-colored Santa outfit meshes
    BufferResource santaVB_{}, santaIB_{};
    MeshRange santaHatCone_{};
    MeshRange santaHeadFur_{};  // merged brim + pom-pom (2 -> 1 draw/agent)
    MeshRange santaChestFur_{}; // merged collar + chest placket (2 -> 1 draw/agent)
    MeshRange santaPlacketSpine_{};
    MeshRange santaBelt_{};
    MeshRange santaBuckle_{};
    MeshRange santaHem_{};
    MeshRange santaCuffR_{};
    MeshRange santaCuffL_{};
    MeshRange santaBootCuffR_{};
    MeshRange santaBootCuffL_{};
    // Procedural license-clean New Year (NWYR): Kimono + Haori + Torii + Kadomatsu + Lanterns + Hatsuhinode!
    BufferResource nwyrVB_{}, nwyrIB_{};
    MeshRange nwyrHaneri_{};       // crisp white V-collar (右前) on Chest
    MeshRange nwyrKimonoCollarR_{}; // wearer's right lapel (-X -> +X, behind) on Chest
    MeshRange nwyrKimonoCollarL_{}; // wearer's left lapel (+X -> -X, in front) on Chest
    MeshRange nwyrKimonoChest_{};  // inner kimono body wrap on Chest
    MeshRange nwyrKimonoSpine_{};  // inner kimono waist wrap on Spine
    MeshRange nwyrKimonoPelvis_{}; // inner kimono hip/crotch wrap on Pelvis
    MeshRange nwyrHaoriChest_{};   // open-front dark haori on Chest
    MeshRange nwyrHaoriSpine_{};   // open-front dark haori on Spine
    MeshRange nwyrHaoriPelvis_{};  // flowing haori skirt tail on Pelvis
    MeshRange nwyrHaoriTrim_{};    // subtle gold lapel trim + kamon back crest (Chest/Spine/Pelvis split -> 3)
    MeshRange nwyrHaoriTrimS_{};
    MeshRange nwyrHaoriTrimP_{};
    MeshRange nwyrHaoriHimo_{};    // front braided ivory/gold tie cord + knot on Chest
    MeshRange nwyrObi_{};          // wide brocade obi sash on Spine
    MeshRange nwyrObiGold_{};      // obijime cord + back kaku-obi knot accent on Spine
    MeshRange nwyrSleeveR_{};      // kimono/haori tamoto wide sleeve on RUpperArm
    MeshRange nwyrSleeveL_{};      // kimono/haori tamoto wide sleeve on LUpperArm
    MeshRange nwyrThighR_{};       // flared kimono/hakama leg panel on RThigh
    MeshRange nwyrThighL_{};       // flared kimono/hakama leg panel on LThigh
    MeshRange nwyrShinR_{};        // lower leg drape on RShin
    MeshRange nwyrShinL_{};        // lower leg drape on LShin
    MeshRange nwyrTabiR_{};        // white tabi ankle cuff on RFoot
    MeshRange nwyrTabiL_{};        // white tabi ankle cuff on LFoot
    MeshRange nwyrZoriR_{};        // vermilion hanao strap on RFoot
    MeshRange nwyrZoriL_{};        // vermilion hanao strap on LFoot
    MeshRange nwyrToriiRed_{};     // hero vermilion Torii gate pillars + beams
    MeshRange nwyrToriiDark_{};    // stone bases + dark kasagi cap + wedge ends + plaque center
    MeshRange nwyrToriiGold_{};    // plaque frame + shimenawa rope
    MeshRange nwyrToriiWhite_{};   // zigzag shide paper streamers
    MeshRange nwyrKadoStraw_{};    // 6 kadomatsu woven straw bases
    MeshRange nwyrKadoRope_{};     // rope bands around kadomatsu bases
    MeshRange nwyrKadoBamboo_{};   // 6x3 diagonal-cut green bamboo stalks
    MeshRange nwyrKadoPine_{};     // pine tufts
    MeshRange nwyrKadoPlumRed_{};  // red plum blossoms
    MeshRange nwyrKadoPlumWht_{};  // white plum blossoms
    MeshRange nwyrLanternWood_{};  // 4 lantern posts + caps
    MeshRange nwyrLanternGlow_{};  // 4 glowing paper lanterns (HDR)
    MeshRange treeTrunk_{};
    MeshRange treeFoliage_{};
    MeshRange treeSnow_{};
    MeshRange allTreesTrunk_{};   // batched 11-tree steady-state mesh (11 -> 1 draw)
    MeshRange allTreesFoliage_{}; // batched 11-tree steady-state mesh (11 -> 1 draw)
    MeshRange allTreesSnow_{};    // batched 11-tree steady-state mesh (11 -> 1 draw)
    MeshRange bulbBatches_[8]{};  // 4 colors x 2 twinkle phases (110 -> 8 draws!)
    MeshRange starTop_{};
    struct SnowSeed { float rx, ry, rz, spd, sz, spinRate, phase; };
    std::array<SnowSeed, kSnowCount> snowSeeds_{};
    BufferResource snowVB_{};
    std::vector<MeshVertex> snowVerts_;
    std::vector<LineVertex> lineVerts_;

    // Uniform / SSBO / Textures
    BufferResource sceneUBO_{};
    BufferResource muscleSSBO_{};
    BufferResource skinSSBO_{};
    ImageResource humanAtlasImg_{};
    ImageResource humanNormalImg_{};
    ImageResource humanOrmImg_{};

    // Samplers
    VkSampler shadowSampler_ = VK_NULL_HANDLE;
    VkSampler linearSampler_ = VK_NULL_HANDLE;
    VkSampler depthSampler_ = VK_NULL_HANDLE;

    // Render targets
    ImageResource shadowImg_{};
    ImageResource hdrImg_{};
    ImageResource depthImg_{};
    ImageResource bloomImgA_{};
    ImageResource bloomImgB_{};

    // Render passes & framebuffers
    VkRenderPass shadowRP_ = VK_NULL_HANDLE;
    VkFramebuffer shadowFB_ = VK_NULL_HANDLE;
    VkRenderPass hdrRP_ = VK_NULL_HANDLE;
    VkFramebuffer hdrFB_ = VK_NULL_HANDLE;
    VkRenderPass postRP_ = VK_NULL_HANDLE;
    VkFramebuffer bloomFBA_ = VK_NULL_HANDLE;
    VkFramebuffer bloomFBB_ = VK_NULL_HANDLE;
    VkRenderPass swapRP_ = VK_NULL_HANDLE;
    std::vector<VkFramebuffer> swapFBs_;

    // Descriptor sets & layouts
    VkDescriptorPool descPool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout sceneDSL_ = VK_NULL_HANDLE;
    VkDescriptorSet sceneDS_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout brightDSL_ = VK_NULL_HANDLE;
    VkDescriptorSet brightDS_ = VK_NULL_HANDLE;
    VkDescriptorSet blurDSA_ = VK_NULL_HANDLE;
    VkDescriptorSet blurDSB_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout compDSL_ = VK_NULL_HANDLE;
    VkDescriptorSet compDS_ = VK_NULL_HANDLE;

    // Pipelines
    VkPipelineLayout shadowPL_ = VK_NULL_HANDLE;
    VkPipeline shadowPipe_ = VK_NULL_HANDLE;
    VkPipelineLayout pbrPL_ = VK_NULL_HANDLE;
    VkPipeline pbrPipe_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout skinDSL_ = VK_NULL_HANDLE;
    VkDescriptorSet skinDS_ = VK_NULL_HANDLE;
    VkPipelineLayout shadowSkinPL_ = VK_NULL_HANDLE;
    VkPipeline shadowSkinPipe_ = VK_NULL_HANDLE;
    VkPipelineLayout pbrSkinPL_ = VK_NULL_HANDLE;
    VkPipeline pbrSkinPipe_ = VK_NULL_HANDLE;
    VkPipelineLayout linePL_ = VK_NULL_HANDLE;
    VkPipeline linePipe_ = VK_NULL_HANDLE;
    VkPipelineLayout brightPL_ = VK_NULL_HANDLE;
    VkPipeline brightPipe_ = VK_NULL_HANDLE;
    VkPipelineLayout blurPL_ = VK_NULL_HANDLE;
    VkPipeline blurPipe_ = VK_NULL_HANDLE;
    VkPipelineLayout compPL_ = VK_NULL_HANDLE;
    VkPipeline compPipe_ = VK_NULL_HANDLE;

    ParticleSystem particles_;
    OverlayUI overlay_;
};

} // namespace hpd
