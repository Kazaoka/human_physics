#pragma once

#include <android/asset_manager.h>
#include <array>
#include <cstdint>
#include <vector>

#include "bridge/SimulationBridge.h"
#include "math/MathTypes.h"

namespace hpd {

struct SkinnedVertex {
    float pos[3];
    float normal[3];
    float colorRough[4]; // rgb = base albedo (or tint multiplier when textured), a = roughness
    uint32_t joints[4];
    float weights[4];
    float sss;           // >0: warm SSS skin; -1.0: shirt tinted by agent
    float uv[2];         // atlas UV (top-left origin)
};

struct SkinnedHumanMeshData {
    std::vector<SkinnedVertex> vertices;
    std::vector<uint32_t> indices;
    std::array<Mat4, kBoneCount> invBind{};
};

struct TextureDataRGBA {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> pixels;
};

// Loads an exported HPM1 MPFB/MakeHuman skinned mesh from APK assets (returns false if absent).
bool LoadSkinnedHumanMeshFromAsset(AAssetManager* assets, const char* path, SkinnedHumanMeshData& outMesh);

// Loads an exported HPT1 raw RGBA8 texture atlas from APK assets (returns false if absent).
bool LoadTextureRGBAFromAsset(AAssetManager* assets, const char* path, TextureDataRGBA& outTex);

// Fallback procedural 16-bone skinned human mesh (pure C++20).
SkinnedHumanMeshData BuildSkinnedHumanMesh();

} // namespace hpd
