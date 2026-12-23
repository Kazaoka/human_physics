#include "gfx/SkinnedHumanMesh.h"

#include <android/log.h>
#include <algorithm>
#include <cmath>
#include <cstring>

#define HPD_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "HPD", __VA_ARGS__)
#define HPD_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "HPD", __VA_ARGS__)

namespace hpd {

namespace {

struct LoftRing {
    Vec3 center{};
    float rx = 0.1f;
    float rz = 0.1f;
    float zBias = 0.0f;      // anterior/posterior anatomical offset
    uint32_t j0 = 0, j1 = 0;
    float w0 = 1.0f, w1 = 0.0f;
    Vec4 colorRough{0.8f, 0.8f, 0.8f, 0.5f};
    float sss = 0.0f;
};

void NormalizeWeights(SkinnedVertex& v) {
    const float sum = v.weights[0] + v.weights[1] + v.weights[2] + v.weights[3];
    if (sum > 1e-6f) {
        const float inv = 1.0f / sum;
        for (int i = 0; i < 4; ++i) v.weights[i] *= inv;
    } else {
        v.joints[0] = 0; v.weights[0] = 1.0f;
        v.joints[1] = 0; v.weights[1] = 0.0f;
        v.joints[2] = 0; v.weights[2] = 0.0f;
        v.joints[3] = 0; v.weights[3] = 0.0f;
    }
}

void RecomputeNormals(SkinnedHumanMeshData& mesh, size_t vStart, size_t iStart) {
    for (size_t i = vStart; i < mesh.vertices.size(); ++i) {
        mesh.vertices[i].normal[0] = 0.0f;
        mesh.vertices[i].normal[1] = 0.0f;
        mesh.vertices[i].normal[2] = 0.0f;
    }
    for (size_t i = iStart; i + 2 < mesh.indices.size(); i += 3) {
        auto& a = mesh.vertices[mesh.indices[i + 0]];
        auto& b = mesh.vertices[mesh.indices[i + 1]];
        auto& c = mesh.vertices[mesh.indices[i + 2]];
        const Vec3 pa{a.pos[0], a.pos[1], a.pos[2]};
        const Vec3 pb{b.pos[0], b.pos[1], b.pos[2]};
        const Vec3 pc{c.pos[0], c.pos[1], c.pos[2]};
        const Vec3 fn = (pb - pa).cross(pc - pa);
        for (auto* v : {&a, &b, &c}) {
            v->normal[0] += fn.x;
            v->normal[1] += fn.y;
            v->normal[2] += fn.z;
        }
    }
    for (size_t i = vStart; i < mesh.vertices.size(); ++i) {
        auto& v = mesh.vertices[i];
        const Vec3 n = Vec3{v.normal[0], v.normal[1], v.normal[2]}.normalized({0.0f, 1.0f, 0.0f});
        v.normal[0] = n.x; v.normal[1] = n.y; v.normal[2] = n.z;
    }
}

void AppendLoft(SkinnedHumanMeshData& mesh, const std::vector<LoftRing>& rings, int segs, bool capBottom, bool capTop) {
    if (rings.size() < 2) return;
    const size_t vStart = mesh.vertices.size();
    const size_t iStart = mesh.indices.size();

    for (const auto& r : rings) {
        for (int s = 0; s < segs; ++s) {
            const float ang = (2.0f * kPi * static_cast<float>(s)) / static_cast<float>(segs);
            const float ca = std::cos(ang);
            const float sa = std::sin(ang);
            SkinnedVertex v{};
            v.pos[0] = r.center.x + ca * r.rx;
            v.pos[1] = r.center.y;
            v.pos[2] = r.center.z + sa * r.rz + r.zBias;
            v.colorRough[0] = r.colorRough.x;
            v.colorRough[1] = r.colorRough.y;
            v.colorRough[2] = r.colorRough.z;
            v.colorRough[3] = r.colorRough.w;
            v.joints[0] = r.j0; v.weights[0] = r.w0;
            v.joints[1] = r.j1; v.weights[1] = r.w1;
            v.joints[2] = 0;    v.weights[2] = 0.0f;
            v.joints[3] = 0;    v.weights[3] = 0.0f;
            v.sss = r.sss;
            NormalizeWeights(v);
            mesh.vertices.push_back(v);
        }
    }

    for (size_t ri = 0; ri + 1 < rings.size(); ++ri) {
        const uint32_t row0 = static_cast<uint32_t>(vStart + ri * segs);
        const uint32_t row1 = row0 + static_cast<uint32_t>(segs);
        for (int s = 0; s < segs; ++s) {
            const int sn = (s + 1) % segs;
            // Outward-facing CCW winding (right-handed Y-up)
            mesh.indices.push_back(row0 + s);
            mesh.indices.push_back(row1 + s);
            mesh.indices.push_back(row1 + sn);
            mesh.indices.push_back(row0 + s);
            mesh.indices.push_back(row1 + sn);
            mesh.indices.push_back(row0 + sn);
        }
    }

    if (capBottom) {
        const auto& r = rings.front();
        const uint32_t ci = static_cast<uint32_t>(mesh.vertices.size());
        SkinnedVertex cv{};
        cv.pos[0] = r.center.x; cv.pos[1] = r.center.y; cv.pos[2] = r.center.z + r.zBias;
        cv.colorRough[0] = r.colorRough.x; cv.colorRough[1] = r.colorRough.y; cv.colorRough[2] = r.colorRough.z; cv.colorRough[3] = r.colorRough.w;
        cv.joints[0] = r.j0; cv.weights[0] = r.w0; cv.joints[1] = r.j1; cv.weights[1] = r.w1;
        cv.sss = r.sss;
        NormalizeWeights(cv);
        mesh.vertices.push_back(cv);
        const uint32_t row0 = static_cast<uint32_t>(vStart);
        for (int s = 0; s < segs; ++s) {
            const int sn = (s + 1) % segs;
            mesh.indices.push_back(ci);
            mesh.indices.push_back(row0 + s);
            mesh.indices.push_back(row0 + sn);
        }
    }
    if (capTop) {
        const auto& r = rings.back();
        const uint32_t ci = static_cast<uint32_t>(mesh.vertices.size());
        SkinnedVertex cv{};
        cv.pos[0] = r.center.x; cv.pos[1] = r.center.y; cv.pos[2] = r.center.z + r.zBias;
        cv.colorRough[0] = r.colorRough.x; cv.colorRough[1] = r.colorRough.y; cv.colorRough[2] = r.colorRough.z; cv.colorRough[3] = r.colorRough.w;
        cv.joints[0] = r.j0; cv.weights[0] = r.w0; cv.joints[1] = r.j1; cv.weights[1] = r.w1;
        cv.sss = r.sss;
        NormalizeWeights(cv);
        mesh.vertices.push_back(cv);
        const uint32_t rowLast = static_cast<uint32_t>(vStart + (rings.size() - 1) * segs);
        for (int s = 0; s < segs; ++s) {
            const int sn = (s + 1) % segs;
            mesh.indices.push_back(ci);
            mesh.indices.push_back(rowLast + sn);
            mesh.indices.push_back(rowLast + s);
        }
    }

    RecomputeNormals(mesh, vStart, iStart);
}

void AppendSphere(SkinnedHumanMeshData& mesh, const Vec3& center, const Vec3& radii, uint32_t j0,
                  const Vec4& colorRough, float sss, int stacks = 10, int slices = 16) {
    const size_t vStart = mesh.vertices.size();
    for (int st = 0; st <= stacks; ++st) {
        const float v = static_cast<float>(st) / static_cast<float>(stacks);
        const float phi = v * kPi;
        for (int sl = 0; sl <= slices; ++sl) {
            const float u = static_cast<float>(sl) / static_cast<float>(slices);
            const float th = u * 2.0f * kPi;
            const float nx = std::sin(phi) * std::cos(th);
            const float ny = std::cos(phi);
            const float nz = std::sin(phi) * std::sin(th);
            SkinnedVertex sv{};
            sv.pos[0] = center.x + nx * radii.x;
            sv.pos[1] = center.y + ny * radii.y;
            sv.pos[2] = center.z + nz * radii.z;
            const Vec3 n = Vec3{nx / radii.x, ny / radii.y, nz / radii.z}.normalized({0.0f, 1.0f, 0.0f});
            sv.normal[0] = n.x; sv.normal[1] = n.y; sv.normal[2] = n.z;
            sv.colorRough[0] = colorRough.x; sv.colorRough[1] = colorRough.y;
            sv.colorRough[2] = colorRough.z; sv.colorRough[3] = colorRough.w;
            sv.joints[0] = j0; sv.weights[0] = 1.0f;
            sv.sss = sss;
            mesh.vertices.push_back(sv);
        }
    }
    for (int st = 0; st < stacks; ++st) {
        for (int sl = 0; sl < slices; ++sl) {
            const uint32_t a = static_cast<uint32_t>(vStart + st * (slices + 1) + sl);
            const uint32_t b = a + static_cast<uint32_t>(slices + 1);
            mesh.indices.push_back(a); mesh.indices.push_back(b); mesh.indices.push_back(a + 1);
            mesh.indices.push_back(b); mesh.indices.push_back(b + 1); mesh.indices.push_back(a + 1);
        }
    }
}

} // namespace

SkinnedHumanMeshData BuildSkinnedHumanMesh() {
    SkinnedHumanMeshData mesh;
    mesh.vertices.reserve(4096);
    mesh.indices.reserve(16384);

    // Exact neutral bind-pose joint origins (matches PhysicsSimulationCore.cpp!)
    const Vec3 bindPos[kBoneCount] = {
        { 0.000f, 0.935f, 0.000f}, // 0 Pelvis
        { 0.000f, 1.035f, 0.000f}, // 1 Spine
        { 0.000f, 1.205f, 0.000f}, // 2 Chest
        { 0.000f, 1.475f, 0.000f}, // 3 Head
        {-0.195f, 1.395f, 0.000f}, // 4 RUpperArm
        {-0.195f, 1.095f, 0.000f}, // 5 RForearm
        {-0.195f, 0.835f, 0.000f}, // 6 RHand
        { 0.195f, 1.395f, 0.000f}, // 7 LUpperArm
        { 0.195f, 1.095f, 0.000f}, // 8 LForearm
        { 0.195f, 0.835f, 0.000f}, // 9 LHand
        {-0.105f, 0.895f, 0.000f}, // 10 RThigh
        {-0.105f, 0.475f, 0.000f}, // 11 RShin
        {-0.105f, 0.065f, 0.000f}, // 12 RFoot
        { 0.105f, 0.895f, 0.000f}, // 13 LThigh
        { 0.105f, 0.475f, 0.000f}, // 14 LShin
        { 0.105f, 0.065f, 0.000f}, // 15 LFoot
    };
    for (int i = 0; i < kBoneCount; ++i) {
        mesh.invBind[i] = Mat4::translation(-bindPos[i]);
    }

    const Vec4 kShirt{0.85f, 0.90f, 0.96f, 0.62f}; // multiplied by per-agent shirt tint!
    const Vec4 kPants{0.19f, 0.22f, 0.28f, 0.72f};
    const Vec4 kSkin {0.89f, 0.71f, 0.58f, 0.48f};
    const Vec4 kHair {0.11f, 0.09f, 0.08f, 0.76f};
    const Vec4 kEye  {0.06f, 0.06f, 0.08f, 0.18f};
    const Vec4 kShoeR{0.84f, 0.24f, 0.22f, 0.40f};
    const Vec4 kShoeL{0.20f, 0.68f, 0.42f, 0.40f};

    // 1) Continuous sculpted torso -> neck -> head (seamless LBS across Pelvis/Spine/Chest/Head!)
    const std::vector<LoftRing> torso = {
        {{0.0f, 0.82f, 0.0f}, 0.125f, 0.092f, -0.010f, kBonePelvis, kBonePelvis, 1.0f, 0.0f, kPants, 0.0f},
        {{0.0f, 0.89f, 0.0f}, 0.168f, 0.118f, -0.012f, kBonePelvis, kBonePelvis, 1.0f, 0.0f, kPants, 0.0f},
        {{0.0f, 0.97f, 0.0f}, 0.162f, 0.112f, -0.004f, kBonePelvis, kBoneSpine,  0.65f, 0.35f, kPants, 0.0f},
        {{0.0f, 1.04f, 0.0f}, 0.146f, 0.104f,  0.004f, kBoneSpine,  kBonePelvis, 0.75f, 0.25f, kShirt, -1.0f},
        {{0.0f, 1.13f, 0.0f}, 0.155f, 0.112f,  0.008f, kBoneSpine,  kBoneChest,  0.60f, 0.40f, kShirt, -1.0f},
        {{0.0f, 1.24f, 0.0f}, 0.178f, 0.126f,  0.014f, kBoneChest,  kBoneSpine,  0.80f, 0.20f, kShirt, -1.0f},
        {{0.0f, 1.36f, 0.0f}, 0.198f, 0.122f,  0.008f, kBoneChest,  kBoneChest,  1.00f, 0.00f, kShirt, -1.0f},
        {{0.0f, 1.44f, 0.0f}, 0.132f, 0.088f,  0.002f, kBoneChest,  kBoneHead,   0.70f, 0.30f, kShirt, -1.0f},
        {{0.0f, 1.47f, 0.0f}, 0.058f, 0.058f,  0.004f, kBoneHead,   kBoneChest,  0.65f, 0.35f, kSkin,  0.55f},
        {{0.0f, 1.53f, 0.0f}, 0.054f, 0.056f,  0.008f, kBoneHead,   kBoneHead,   1.00f, 0.00f, kSkin,  0.55f},
        {{0.0f, 1.56f, 0.0f}, 0.072f, 0.082f,  0.016f, kBoneHead,   kBoneHead,   1.00f, 0.00f, kSkin,  0.58f},
        {{0.0f, 1.62f, 0.0f}, 0.088f, 0.098f,  0.012f, kBoneHead,   kBoneHead,   1.00f, 0.00f, kSkin,  0.58f},
        {{0.0f, 1.69f, 0.0f}, 0.086f, 0.096f,  0.002f, kBoneHead,   kBoneHead,   1.00f, 0.00f, kHair,  0.0f},
        {{0.0f, 1.74f, 0.0f}, 0.056f, 0.068f, -0.006f, kBoneHead,   kBoneHead,   1.00f, 0.00f, kHair,  0.0f},
    };
    AppendLoft(mesh, torso, 24, true, true);

    // Facial direction cues (nose bridge + eyes)
    AppendSphere(mesh, {-0.032f, 1.615f, 0.098f}, {0.012f, 0.012f, 0.010f}, kBoneHead, kEye, 0.0f, 6, 10);
    AppendSphere(mesh, {+0.032f, 1.615f, 0.098f}, {0.012f, 0.012f, 0.010f}, kBoneHead, kEye, 0.0f, 6, 10);
    AppendSphere(mesh, { 0.000f, 1.592f, 0.106f}, {0.011f, 0.018f, 0.016f}, kBoneHead, kSkin, 0.65f, 6, 8);
    // Hair back cap
    AppendSphere(mesh, { 0.000f, 1.655f, -0.012f}, {0.092f, 0.082f, 0.098f}, kBoneHead, kHair, 0.0f, 10, 16);

    // 2) Seamless Arms (deltoid -> upper arm -> elbow -> forearm -> wrist -> hand)
    auto buildArm = [&](float signX, uint32_t jUA, uint32_t jFA, uint32_t jHD) {
        const float ax = signX * 0.195f;
        const std::vector<LoftRing> arm = {
            {{ax, 1.43f, 0.0f}, 0.062f, 0.064f, 0.0f, kBoneChest, jUA, 0.55f, 0.45f, kShirt, -1.0f},
            {{ax, 1.38f, 0.0f}, 0.060f, 0.060f, 0.0f, jUA, kBoneChest, 0.80f, 0.20f, kShirt, -1.0f},
            {{ax, 1.28f, 0.0f}, 0.052f, 0.054f, 0.0f, jUA, jUA,        1.00f, 0.00f, kShirt, -1.0f},
            {{ax, 1.18f, 0.0f}, 0.044f, 0.046f, 0.0f, jUA, jFA,        0.85f, 0.15f, kSkin,   0.52f},
            {{ax, 1.10f, 0.0f}, 0.040f, 0.042f, 0.0f, jUA, jFA,        0.48f, 0.52f, kSkin,   0.52f},
            {{ax, 1.02f, 0.0f}, 0.042f, 0.044f, 0.0f, jFA, jUA,        0.88f, 0.12f, kSkin,   0.52f},
            {{ax, 0.92f, 0.0f}, 0.032f, 0.034f, 0.0f, jFA, jFA,        1.00f, 0.00f, kSkin,   0.52f},
            {{ax, 0.84f, 0.0f}, 0.026f, 0.028f, 0.0f, jFA, jHD,        0.45f, 0.55f, kSkin,   0.55f},
        };
        AppendLoft(mesh, arm, 16, true, true);
        AppendSphere(mesh, {ax, 1.395f, 0.0f}, {0.068f, 0.066f, 0.066f}, jUA, kShirt, -1.0f, 8, 12); // rounded deltoid
        AppendSphere(mesh, {ax, 0.79f, 0.004f}, {0.028f, 0.054f, 0.038f}, jHD, kSkin, 0.55f, 8, 12);
    };
    buildArm(-1.0f, kBoneRUpperArm, kBoneRForearm, kBoneRHand);
    buildArm(+1.0f, kBoneLUpperArm, kBoneLForearm, kBoneLHand);

    // 3) Seamless Legs (glute/hip -> quad -> knee -> gastrocnemius calf -> ankle -> sneaker)
    auto buildLeg = [&](float signX, uint32_t jTH, uint32_t jSH, uint32_t jFT, const Vec4& shoeCol) {
        const float lx = signX * 0.105f;
        const std::vector<LoftRing> leg = {
            {{lx, 0.94f, 0.0f}, 0.088f, 0.092f, -0.008f, kBonePelvis, jTH, 0.60f, 0.40f, kPants, 0.0f},
            {{lx, 0.86f, 0.0f}, 0.088f, 0.094f, -0.004f, jTH, kBonePelvis, 0.85f, 0.15f, kPants, 0.0f},
            {{lx, 0.72f, 0.0f}, 0.078f, 0.082f,  0.004f, jTH, jTH,         1.00f, 0.00f, kPants, 0.0f},
            {{lx, 0.58f, 0.0f}, 0.064f, 0.068f,  0.006f, jTH, jSH,         0.86f, 0.14f, kPants, 0.0f},
            {{lx, 0.48f, 0.0f}, 0.056f, 0.060f,  0.008f, jTH, jSH,         0.48f, 0.52f, kPants, 0.0f},
            {{lx, 0.36f, 0.0f}, 0.058f, 0.066f, -0.010f, jSH, jTH,         0.90f, 0.10f, kPants, 0.0f},
            {{lx, 0.22f, 0.0f}, 0.044f, 0.048f, -0.004f, jSH, jSH,         1.00f, 0.00f, kPants, 0.0f},
            {{lx, 0.09f, 0.0f}, 0.038f, 0.042f,  0.000f, jSH, jFT,         0.50f, 0.50f, kPants, 0.0f},
        };
        AppendLoft(mesh, leg, 18, true, true);
        AppendSphere(mesh, {lx, 0.895f, -0.006f}, {0.092f, 0.094f, 0.096f}, jTH, kPants, 0.0f, 8, 12); // rounded hip/glute
        // Sculpted athletic sneaker (sole + toe box)
        AppendSphere(mesh, {lx, 0.040f, 0.058f}, {0.052f, 0.038f, 0.122f}, jFT, shoeCol, 0.0f, 8, 14);
        AppendSphere(mesh, {lx, 0.018f, 0.062f}, {0.054f, 0.018f, 0.126f}, jFT, {0.92f, 0.93f, 0.95f, 0.55f}, 0.0f, 6, 12);
    };
    buildLeg(-1.0f, kBoneRThigh, kBoneRShin, kBoneRFoot, kShoeR);
    buildLeg(+1.0f, kBoneLThigh, kBoneLShin, kBoneLFoot, kShoeL);

    return mesh;
}

bool LoadSkinnedHumanMeshFromAsset(AAssetManager* assets, const char* path, SkinnedHumanMeshData& outMesh) {
    if (!assets || !path) return false;
    AAsset* a = AAssetManager_open(assets, path, AASSET_MODE_BUFFER);
    if (!a) return false;
    const size_t totalSize = static_cast<size_t>(AAsset_getLength(a));
    if (totalSize < 12 + sizeof(float) * 16 * kBoneCount) {
        AAsset_close(a);
        return false;
    }
    std::vector<uint8_t> buf(totalSize);
    const int nread = AAsset_read(a, buf.data(), totalSize);
    AAsset_close(a);
    if (nread != static_cast<int>(totalSize)) return false;

    if (std::memcmp(buf.data(), "HPM1", 4) != 0) {
        HPD_LOGE("Invalid HPM1 magic in %s", path);
        return false;
    }
    uint32_t vertCount = 0, idxCount = 0;
    std::memcpy(&vertCount, buf.data() + 4, 4);
    std::memcpy(&idxCount, buf.data() + 8, 4);
    const size_t invBindBytes = sizeof(float) * 16 * kBoneCount;
    const size_t vertBytes = static_cast<size_t>(vertCount) * sizeof(SkinnedVertex);
    const size_t idxBytes = static_cast<size_t>(idxCount) * sizeof(uint32_t);
    const size_t expect = 12 + invBindBytes + vertBytes + idxBytes;
    if (totalSize < expect || vertCount == 0 || idxCount == 0 || vertCount > 200000 || idxCount > 600000) {
        HPD_LOGE("Invalid HPM1 size in %s: got=%zu expect=%zu (v=%u i=%u)",
                 path, totalSize, expect, vertCount, idxCount);
        return false;
    }
    size_t off = 12;
    for (int bi = 0; bi < kBoneCount; ++bi) {
        std::memcpy(outMesh.invBind[bi].m, buf.data() + off + bi * 64, 64);
    }
    off += invBindBytes;
    outMesh.vertices.resize(vertCount);
    std::memcpy(outMesh.vertices.data(), buf.data() + off, vertBytes);
    off += vertBytes;
    outMesh.indices.resize(idxCount);
    std::memcpy(outMesh.indices.data(), buf.data() + off, idxBytes);
    HPD_LOGI("Loaded HPM1 mesh %s: %u verts, %u tris", path, vertCount, idxCount / 3);
    return true;
}

bool LoadTextureRGBAFromAsset(AAssetManager* assets, const char* path, TextureDataRGBA& outTex) {
    if (!assets || !path) return false;
    AAsset* a = AAssetManager_open(assets, path, AASSET_MODE_BUFFER);
    if (!a) return false;
    const size_t totalSize = static_cast<size_t>(AAsset_getLength(a));
    if (totalSize < 12) {
        AAsset_close(a);
        return false;
    }
    std::vector<uint8_t> buf(totalSize);
    const int nread = AAsset_read(a, buf.data(), totalSize);
    AAsset_close(a);
    if (nread != static_cast<int>(totalSize)) return false;

    if (std::memcmp(buf.data(), "HPT1", 4) != 0) {
        HPD_LOGE("Invalid HPT1 magic in %s", path);
        return false;
    }
    uint32_t w = 0, h = 0;
    std::memcpy(&w, buf.data() + 4, 4);
    std::memcpy(&h, buf.data() + 8, 4);
    const size_t pixBytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 4u;
    if (w == 0 || h == 0 || w > 4096 || h > 4096 || totalSize < 12 + pixBytes) {
        HPD_LOGE("Invalid HPT1 size in %s: %ux%u total=%zu", path, w, h, totalSize);
        return false;
    }
    outTex.width = w;
    outTex.height = h;
    outTex.pixels.resize(pixBytes);
    std::memcpy(outTex.pixels.data(), buf.data() + 12, pixBytes);
    HPD_LOGI("Loaded HPT1 atlas %s: %ux%u", path, w, h);
    return true;
}

} // namespace hpd
