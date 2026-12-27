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

void AppendTri(std::vector<MeshVertex>& v, std::vector<uint32_t>& idx, const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& n) {
    const uint32_t base = static_cast<uint32_t>(v.size());
    v.push_back({{a.x, a.y, a.z}, {n.x, n.y, n.z}});
    v.push_back({{b.x, b.y, b.z}, {n.x, n.y, n.z}});
    v.push_back({{c.x, c.y, c.z}, {n.x, n.y, n.z}});
    idx.push_back(base); idx.push_back(base + 1); idx.push_back(base + 2);
}

void AppendBox(std::vector<MeshVertex>& v, std::vector<uint32_t>& idx, const Vec3& c, const Vec3& half, float tiltX = 0.0f) {
    const float cs = std::cos(tiltX), sn = std::sin(tiltX);
    auto xf = [&](float x, float y, float z) -> Vec3 {
        return {c.x + x, c.y + y * cs - z * sn, c.z + y * sn + z * cs};
    };
    auto xn = [&](float x, float y, float z) -> Vec3 {
        return {x, y * cs - z * sn, y * sn + z * cs};
    };
    const Vec3 p[8] = {
        xf(-half.x, -half.y,  half.z), xf( half.x, -half.y,  half.z),
        xf( half.x,  half.y,  half.z), xf(-half.x,  half.y,  half.z),
        xf(-half.x, -half.y, -half.z), xf( half.x, -half.y, -half.z),
        xf( half.x,  half.y, -half.z), xf(-half.x,  half.y, -half.z),
    };
    const int faces[6][4] = {
        {0,1,2,3}, {5,4,7,6}, {1,5,6,2}, {4,0,3,7}, {3,2,6,7}, {4,5,1,0}
    };
    const Vec3 norms[6] = {
        xn(0,0,1), xn(0,0,-1), xn(1,0,0), xn(-1,0,0), xn(0,1,0), xn(0,-1,0)
    };
    for (int f = 0; f < 6; ++f) {
        const uint32_t b = static_cast<uint32_t>(v.size());
        for (int k = 0; k < 4; ++k) {
            const Vec3& q = p[faces[f][k]];
            v.push_back({{q.x, q.y, q.z}, {norms[f].x, norms[f].y, norms[f].z}});
        }
        idx.push_back(b); idx.push_back(b + 1); idx.push_back(b + 2);
        idx.push_back(b); idx.push_back(b + 2); idx.push_back(b + 3);
    }
}

void AppendEllipTorus(std::vector<MeshVertex>& v, std::vector<uint32_t>& idx,
                      const Vec3& center, float rx, float rz, float tubeR,
                      float tiltX = 0.0f, int majSegs = 28, int minSegs = 12,
                      float fluffAmp = 0.0f) {
    const float cs = std::cos(tiltX), sn = std::sin(tiltX);
    auto xf = [&](const Vec3& p) -> Vec3 {
        return {center.x + p.x, center.y + p.y * cs - p.z * sn, center.z + p.y * sn + p.z * cs};
    };
    auto xn = [&](const Vec3& n) -> Vec3 {
        return Vec3{n.x, n.y * cs - n.z * sn, n.y * sn + n.z * cs}.normalized();
    };
    const uint32_t base = static_cast<uint32_t>(v.size());
    for (int i = 0; i <= majSegs; ++i) {
        const float u = (2.0f * kPi * i) / majSegs;
        const float cu = std::cos(u), su = std::sin(u);
        const Vec3 spine{rx * cu, 0.0f, rz * su};
        Vec3 outDir{cu / std::max(rx, 1e-4f), 0.0f, su / std::max(rz, 1e-4f)};
        outDir = outDir.normalized({cu, 0.0f, su});
        const float wave = 1.0f + fluffAmp * std::sin(u * 9.0f);
        for (int j = 0; j <= minSegs; ++j) {
            const float w = (2.0f * kPi * j) / minSegs;
            const float cw = std::cos(w), sw = std::sin(w);
            const Vec3 locN = (outDir * cw + Vec3{0.0f, sw, 0.0f}).normalized();
            const Vec3 p = xf(spine + locN * (tubeR * wave));
            const Vec3 n = xn(locN);
            v.push_back({{p.x, p.y, p.z}, {n.x, n.y, n.z}});
        }
    }
    const int stride = minSegs + 1;
    for (int i = 0; i < majSegs; ++i) {
        for (int j = 0; j < minSegs; ++j) {
            const uint32_t a = base + i * stride + j;
            const uint32_t b = a + stride;
            idx.push_back(a); idx.push_back(b); idx.push_back(a + 1);
            idx.push_back(b); idx.push_back(b + 1); idx.push_back(a + 1);
        }
    }
}

void AppendEllipBeltBand(std::vector<MeshVertex>& v, std::vector<uint32_t>& idx,
                         const Vec3& center, float rxIn, float rzIn, float thick, float halfH, int segs = 32) {
    const float rxOut = rxIn + thick, rzOut = rzIn + thick;
    auto pushRing = [&](float rx, float rz, float y, const Vec3& ny, bool useRadial) {
        const uint32_t b = static_cast<uint32_t>(v.size());
        for (int i = 0; i <= segs; ++i) {
            const float u = (2.0f * kPi * i) / segs;
            const float cu = std::cos(u), su = std::sin(u);
            const Vec3 p{center.x + rx * cu, center.y + y, center.z + rz * su};
            Vec3 n = useRadial ? Vec3{cu / std::max(rx, 1e-4f), 0.0f, su / std::max(rz, 1e-4f)}.normalized() : ny;
            v.push_back({{p.x, p.y, p.z}, {n.x, n.y, n.z}});
        }
        return b;
    };
    const uint32_t o0 = pushRing(rxOut, rzOut, -halfH, {0,0,0}, true);
    const uint32_t o1 = pushRing(rxOut, rzOut,  halfH, {0,0,0}, true);
    const uint32_t t0 = pushRing(rxIn,  rzIn,   halfH, {0,1,0}, false);
    const uint32_t t1 = pushRing(rxOut, rzOut,  halfH, {0,1,0}, false);
    const uint32_t b0 = pushRing(rxOut, rzOut, -halfH, {0,-1,0}, false);
    const uint32_t b1 = pushRing(rxIn,  rzIn,  -halfH, {0,-1,0}, false);
    for (int i = 0; i < segs; ++i) {
        idx.push_back(o0 + i); idx.push_back(o0 + i + 1); idx.push_back(o1 + i + 1);
        idx.push_back(o0 + i); idx.push_back(o1 + i + 1); idx.push_back(o1 + i);
        idx.push_back(t0 + i); idx.push_back(t0 + i + 1); idx.push_back(t1 + i + 1);
        idx.push_back(t0 + i); idx.push_back(t1 + i + 1); idx.push_back(t1 + i);
        idx.push_back(b0 + i); idx.push_back(b0 + i + 1); idx.push_back(b1 + i + 1);
        idx.push_back(b0 + i); idx.push_back(b1 + i + 1); idx.push_back(b1 + i);
    }
}

void AppendSphere(std::vector<MeshVertex>& v, std::vector<uint32_t>& idx, const Vec3& c, float r, int stacks = 10, int slices = 14) {
    const uint32_t base = static_cast<uint32_t>(v.size());
    for (int st = 0; st <= stacks; ++st) {
        const float phi = (static_cast<float>(st) / stacks) * kPi;
        for (int sl = 0; sl <= slices; ++sl) {
            const float th = (static_cast<float>(sl) / slices) * 2.0f * kPi;
            const Vec3 n{std::sin(phi) * std::cos(th), std::cos(phi), std::sin(phi) * std::sin(th)};
            const Vec3 p = c + n * r;
            v.push_back({{p.x, p.y, p.z}, {n.x, n.y, n.z}});
        }
    }
    const int stride = slices + 1;
    for (int st = 0; st < stacks; ++st) {
        for (int sl = 0; sl < slices; ++sl) {
            const uint32_t a = base + st * stride + sl;
            const uint32_t b = a + stride;
            idx.push_back(a); idx.push_back(b); idx.push_back(a + 1);
            idx.push_back(b); idx.push_back(b + 1); idx.push_back(a + 1);
        }
    }
}

void AppendSantaHatCone(std::vector<MeshVertex>& v, std::vector<uint32_t>& idx) {
    // Smooth plush cubic-Bezier Santa cap fitted strictly to v2.14.5 Head+Hair bounds:
    // y=0.18..0.22 -> rx=0.091, rz=0.111, cz=+0.035; verified 1120/1120 (100%) outward CCW!
    constexpr int kRings = 20;
    constexpr int kSegs = 28;
    const float tiltX = -0.10f;
    const float cs = std::cos(tiltX), sn = std::sin(tiltX);
    Vec3 centers[kRings + 1];
    float rxs[kRings + 1], rzs[kRings + 1];
    const Vec3 p0{0.000f, 0.194f,  0.035f};
    const Vec3 p1{0.000f, 0.310f,  0.022f};
    const Vec3 p2{0.055f, 0.400f, -0.020f};
    const Vec3 p3{0.165f, 0.235f, -0.075f};
    for (int r = 0; r <= kRings; ++r) {
        const float t = static_cast<float>(r) / kRings;
        const float u = 1.0f - t;
        centers[r] = p0 * (u * u * u) + p1 * (3.0f * u * u * t) + p2 * (3.0f * u * t * t) + p3 * (t * t * t);
        float taper = std::pow(1.0f - t, 1.15f);
        if (t < 0.35f) taper *= (1.0f + 0.08f * std::sin((t / 0.35f) * kPi));
        rxs[r] = 0.012f + (0.095f - 0.012f) * taper;
        rzs[r] = 0.012f + (0.118f - 0.012f) * taper;
    }
    const uint32_t base = static_cast<uint32_t>(v.size());
    Vec3 side{1.0f, 0.0f, 0.0f};
    Vec3 fwd{0.0f, -sn, cs};
    for (int r = 0; r <= kRings; ++r) {
        Vec3 tang{};
        if (r == 0) tang = (centers[1] - centers[0]).normalized({0, 1, 0});
        else if (r == kRings) tang = (centers[r] - centers[r - 1]).normalized({0, -1, 0});
        else tang = (centers[r + 1] - centers[r - 1]).normalized({0, 1, 0});
        if (r > 0) {
            const float proj = side.x * tang.x + side.y * tang.y + side.z * tang.z;
            side = (side - tang * proj).normalized({1, 0, 0});
            fwd = side.cross(tang).normalized({0, 0, 1});
        }
        for (int s = 0; s <= kSegs; ++s) {
            const float u = (2.0f * kPi * s) / kSegs;
            const float cu = std::cos(u), su = std::sin(u);
            const Vec3 p = centers[r] + side * (rxs[r] * cu) + fwd * (rzs[r] * su);
            const Vec3 n = (side * cu + fwd * su + tang * 0.22f).normalized();
            v.push_back({{p.x, p.y, p.z}, {n.x, n.y, n.z}});
        }
    }
    const int stride = kSegs + 1;
    for (int r = 0; r < kRings; ++r) {
        for (int s = 0; s < kSegs; ++s) {
            const uint32_t a = base + r * stride + s;
            const uint32_t b = a + stride;
            idx.push_back(a); idx.push_back(b + 1); idx.push_back(a + 1);
            idx.push_back(a); idx.push_back(b); idx.push_back(b + 1);
        }
    }
    // Closed base cap & closed tip cap seated cleanly inside pom-pom
    const uint32_t bc = static_cast<uint32_t>(v.size());
    v.push_back({{p0.x, p0.y, p0.z}, {0.0f, -cs, -sn}});
    for (int s = 0; s <= kSegs; ++s) {
        const float u = (2.0f * kPi * s) / kSegs;
        const Vec3 p = p0 + Vec3{rxs[0] * std::cos(u), 0.0f, 0.0f} + Vec3{0.0f, -sn, cs} * (rzs[0] * std::sin(u));
        v.push_back({{p.x, p.y, p.z}, {0.0f, -cs, -sn}});
    }
    for (int s = 0; s < kSegs; ++s) {
        idx.push_back(bc); idx.push_back(bc + 1 + s); idx.push_back(bc + 1 + s + 1);
    }
    const uint32_t tc = static_cast<uint32_t>(v.size());
    const Vec3 tipN = (centers[kRings] - centers[kRings - 1]).normalized({1, 0, 0});
    v.push_back({{p3.x, p3.y, p3.z}, {tipN.x, tipN.y, tipN.z}});
    for (int s = 0; s <= kSegs; ++s) {
        const MeshVertex& mv = v[base + kRings * stride + s];
        v.push_back({{mv.pos[0], mv.pos[1], mv.pos[2]}, {tipN.x, tipN.y, tipN.z}});
    }
    for (int s = 0; s < kSegs; ++s) {
        idx.push_back(tc); idx.push_back(tc + 1 + s + 1); idx.push_back(tc + 1 + s);
    }
}

void AppendKimonoSleeve(std::vector<MeshVertex>& v, std::vector<uint32_t>& idx, float sideSign) {
    // Sleek tailored draped wafuku sleeve (tucked shoulder, flat hanging tamoto, closed top cap!)
    constexpr int kRings = 10;
    constexpr int kSegs = 20;
    const uint32_t base = static_cast<uint32_t>(v.size());
    for (int r = 0; r <= kRings; ++r) {
        const float t = static_cast<float>(r) / kRings;
        const float y = 0.028f - 0.295f * t;
        const float cap = (t < 0.16f) ? std::sin((t / 0.16f) * kPi * 0.5f) : 1.0f;
        const float rx = 0.022f + (0.054f + 0.012f * t) * cap;
        const float rzF = 0.022f + (0.058f + 0.008f * t) * cap;
        const float rzB = 0.022f + (0.064f + 0.036f * std::sin(t * kPi * 0.90f)) * cap;
        const float cx = sideSign * (0.010f + 0.004f * t);
        const float cz = -0.004f - 0.024f * std::sin(t * kPi * 0.85f);
        for (int s = 0; s <= kSegs; ++s) {
            const float u = (2.0f * kPi * s) / kSegs;
            const float su = std::sin(u), cu = std::cos(u);
            const float rz = (cu >= 0.0f) ? rzF : rzB;
            const Vec3 p{cx + rx * su, y, cz + rz * cu};
            const Vec3 n = Vec3{su / rx, (t < 0.16f) ? (1.0f - t / 0.16f) * 1.6f : 0.0f, cu / rz}.normalized({su, 0, cu});
            v.push_back({{p.x, p.y, p.z}, {n.x, n.y, n.z}});
        }
    }
    const int stride = kSegs + 1;
    for (int r = 0; r < kRings; ++r) {
        for (int s = 0; s < kSegs; ++s) {
            const uint32_t a = base + r * stride + s, b = a + stride;
            idx.push_back(a); idx.push_back(b + 1); idx.push_back(a + 1);
            idx.push_back(a); idx.push_back(b); idx.push_back(b + 1);
        }
    }
    // Close top shoulder cap cleanly
    const uint32_t tc = static_cast<uint32_t>(v.size());
    v.push_back({{sideSign * 0.010f, 0.030f, -0.004f}, {0.0f, 1.0f, 0.0f}});
    for (int s = 0; s <= kSegs; ++s) {
        const MeshVertex& mv = v[base + s];
        v.push_back({{mv.pos[0], mv.pos[1], mv.pos[2]}, {0.0f, 1.0f, 0.0f}});
    }
    for (int s = 0; s < kSegs; ++s) {
        idx.push_back(tc); idx.push_back(tc + 1 + s + 1); idx.push_back(tc + 1 + s);
    }
}

void ShoulderGarmentRadii(float t, float rxB, float rzB, float rxM, float rzM, float neckRx, float neckRz, float& outRx, float& outRz) {
    if (t <= 0.72f) {
        const float k = t / 0.72f;
        outRx = rxB + (rxM - rxB) * k;
        outRz = rzB + (rzM - rzB) * k;
    } else {
        const float k = (t - 0.72f) / 0.28f;
        const float w = k * k * k;
        outRx = rxM + (neckRx - rxM) * w;
        outRz = rzM + (neckRz - rzM) * w;
    }
}

void AppendShoulderHaoriShell(std::vector<MeshVertex>& v, std::vector<uint32_t>& idx,
                              float cz, float yBot, float yTopCenter, float shoulderDrop,
                              float rxB, float rzB, float rxM, float rzM, float neckRx, float neckRz,
                              float angStart, float angEnd, float thick, int segs = 30, int rings = 8) {
    // Rounded anatomical shoulder-dome garment tapering smoothly inward to hug neck (zero pipe rim!)
    const int stride = segs + 1;
    const uint32_t oBase = static_cast<uint32_t>(v.size());
    for (int r = 0; r <= rings; ++r) {
        const float t = static_cast<float>(r) / rings;
        float rx = 0.0f, rz = 0.0f;
        ShoulderGarmentRadii(t, rxB, rzB, rxM, rzM, neckRx, neckRz, rx, rz);
        const float upSlope = (t > 0.72f) ? 1.35f * std::sin(((t - 0.72f) / 0.28f) * kPi * 0.5f) : 0.0f;
        for (int s = 0; s <= segs; ++s) {
            const float u = angStart + (angEnd - angStart) * (static_cast<float>(s) / segs);
            const float su = std::sin(u), cu = std::cos(u);
            const float yTop = yTopCenter - shoulderDrop * (su * su);
            const float y = yBot + (yTop - yBot) * t;
            const Vec3 n = Vec3{su / std::max(rx, 1e-4f), upSlope * 5.0f, cu / std::max(rz, 1e-4f)}.normalized({su, 0, cu});
            v.push_back({{rx * su, y, cz + rz * cu}, {n.x, n.y, n.z}});
        }
    }
    const uint32_t iBase = static_cast<uint32_t>(v.size());
    for (int r = 0; r <= rings; ++r) {
        const float t = static_cast<float>(r) / rings;
        float rx = 0.0f, rz = 0.0f;
        ShoulderGarmentRadii(t, rxB, rzB, rxM, rzM, neckRx, neckRz, rx, rz);
        rx = std::max(0.01f, rx - thick);
        rz = std::max(0.01f, rz - thick);
        for (int s = 0; s <= segs; ++s) {
            const float u = angStart + (angEnd - angStart) * (static_cast<float>(s) / segs);
            const float su = std::sin(u), cu = std::cos(u);
            const float yTop = yTopCenter - shoulderDrop * (su * su);
            const float y = yBot + (yTop - yBot) * t;
            const Vec3 n = Vec3{-su / std::max(rx, 1e-4f), 0.0f, -cu / std::max(rz, 1e-4f)}.normalized({-su, 0, -cu});
            v.push_back({{rx * su, y, cz + rz * cu}, {n.x, n.y, n.z}});
        }
    }
    for (int r = 0; r < rings; ++r) {
        for (int s = 0; s < segs; ++s) {
            const uint32_t a = oBase + r * stride + s, b = a + stride;
            idx.push_back(a); idx.push_back(a + 1); idx.push_back(b + 1);
            idx.push_back(a); idx.push_back(b + 1); idx.push_back(b);
            const uint32_t c = iBase + r * stride + s, d = c + stride;
            idx.push_back(c); idx.push_back(d + 1); idx.push_back(c + 1);
            idx.push_back(c); idx.push_back(d); idx.push_back(d + 1);
        }
    }
    for (int s = 0; s < segs; ++s) {
        const Vec3 bo0{v[oBase+s].pos[0], v[oBase+s].pos[1], v[oBase+s].pos[2]};
        const Vec3 bo1{v[oBase+s+1].pos[0], v[oBase+s+1].pos[1], v[oBase+s+1].pos[2]};
        const Vec3 bi0{v[iBase+s].pos[0], v[iBase+s].pos[1], v[iBase+s].pos[2]};
        const Vec3 bi1{v[iBase+s+1].pos[0], v[iBase+s+1].pos[1], v[iBase+s+1].pos[2]};
        AppendTri(v, idx, bi0, bi1, bo1, {0, -1, 0}); AppendTri(v, idx, bi0, bo1, bo0, {0, -1, 0});
        const uint32_t tr = rings * stride;
        const Vec3 to0{v[oBase+tr+s].pos[0], v[oBase+tr+s].pos[1], v[oBase+tr+s].pos[2]};
        const Vec3 to1{v[oBase+tr+s+1].pos[0], v[oBase+tr+s+1].pos[1], v[oBase+tr+s+1].pos[2]};
        const Vec3 ti0{v[iBase+tr+s].pos[0], v[iBase+tr+s].pos[1], v[iBase+tr+s].pos[2]};
        const Vec3 ti1{v[iBase+tr+s+1].pos[0], v[iBase+tr+s+1].pos[1], v[iBase+tr+s+1].pos[2]};
        AppendTri(v, idx, to0, to1, ti1, {0, 1, 0}); AppendTri(v, idx, to0, ti1, ti0, {0, 1, 0});
    }
    if (std::fabs((angEnd - angStart) - 2.0f * kPi) > 0.02f) {
        for (int sideI = 0; sideI < 2; ++sideI) {
            const int s = (sideI == 0) ? 0 : segs;
            const float u = (sideI == 0) ? angStart : angEnd;
            const Vec3 capN = (sideI == 0) ? Vec3{-std::cos(u), 0, std::sin(u)} : Vec3{std::cos(u), 0, -std::sin(u)};
            for (int r = 0; r < rings; ++r) {
                const uint32_t o0 = oBase + r * stride + s, o1 = o0 + stride;
                const uint32_t i0 = iBase + r * stride + s, i1 = i0 + stride;
                const Vec3 pO0{v[o0].pos[0], v[o0].pos[1], v[o0].pos[2]};
                const Vec3 pO1{v[o1].pos[0], v[o1].pos[1], v[o1].pos[2]};
                const Vec3 pI0{v[i0].pos[0], v[i0].pos[1], v[i0].pos[2]};
                const Vec3 pI1{v[i1].pos[0], v[i1].pos[1], v[i1].pos[2]};
                if (sideI == 0) { AppendTri(v, idx, pI0, pO0, pO1, capN); AppendTri(v, idx, pI0, pO1, pI1, capN); }
                else { AppendTri(v, idx, pO0, pI0, pI1, capN); AppendTri(v, idx, pO0, pI1, pO1, capN); }
            }
        }
    }
}

void AppendEllipArcShell(std::vector<MeshVertex>& v, std::vector<uint32_t>& idx,
                         float cx, float cz, float yBot, float yTop,
                         float rxB, float rzB, float rxT, float rzT,
                         float angStart, float angEnd, float thick, int segs = 28, int rings = 4) {
    // Solid thick open-or-closed curved shell (x = rx*sin(u), z = rz*cos(u); u=0 is +Z front!)
    const int stride = segs + 1;
    const uint32_t oBase = static_cast<uint32_t>(v.size());
    for (int r = 0; r <= rings; ++r) {
        const float t = static_cast<float>(r) / rings;
        const float y = yBot + (yTop - yBot) * t;
        const float rx = rxB + (rxT - rxB) * t;
        const float rz = rzB + (rzT - rzB) * t;
        for (int s = 0; s <= segs; ++s) {
            const float u = angStart + (angEnd - angStart) * (static_cast<float>(s) / segs);
            const float su = std::sin(u), cu = std::cos(u);
            const Vec3 n = Vec3{su / std::max(rx, 1e-4f), 0.0f, cu / std::max(rz, 1e-4f)}.normalized({su, 0, cu});
            v.push_back({{cx + rx * su, y, cz + rz * cu}, {n.x, n.y, n.z}});
        }
    }
    const uint32_t iBase = static_cast<uint32_t>(v.size());
    for (int r = 0; r <= rings; ++r) {
        const float t = static_cast<float>(r) / rings;
        const float y = yBot + (yTop - yBot) * t;
        const float rx = std::max(0.01f, rxB + (rxT - rxB) * t - thick);
        const float rz = std::max(0.01f, rzB + (rzT - rzB) * t - thick);
        for (int s = 0; s <= segs; ++s) {
            const float u = angStart + (angEnd - angStart) * (static_cast<float>(s) / segs);
            const float su = std::sin(u), cu = std::cos(u);
            const Vec3 n = Vec3{-su / std::max(rx, 1e-4f), 0.0f, -cu / std::max(rz, 1e-4f)}.normalized({-su, 0, -cu});
            v.push_back({{cx + rx * su, y, cz + rz * cu}, {n.x, n.y, n.z}});
        }
    }
    for (int r = 0; r < rings; ++r) {
        for (int s = 0; s < segs; ++s) {
            const uint32_t a = oBase + r * stride + s, b = a + stride;
            idx.push_back(a); idx.push_back(a + 1); idx.push_back(b + 1);
            idx.push_back(a); idx.push_back(b + 1); idx.push_back(b);
            const uint32_t c = iBase + r * stride + s, d = c + stride;
            idx.push_back(c); idx.push_back(d + 1); idx.push_back(c + 1);
            idx.push_back(c); idx.push_back(d); idx.push_back(d + 1);
        }
    }
    for (int s = 0; s < segs; ++s) {
        const Vec3 bo0 = {v[oBase + s].pos[0], v[oBase + s].pos[1], v[oBase + s].pos[2]};
        const Vec3 bo1 = {v[oBase + s + 1].pos[0], v[oBase + s + 1].pos[1], v[oBase + s + 1].pos[2]};
        const Vec3 bi0 = {v[iBase + s].pos[0], v[iBase + s].pos[1], v[iBase + s].pos[2]};
        const Vec3 bi1 = {v[iBase + s + 1].pos[0], v[iBase + s + 1].pos[1], v[iBase + s + 1].pos[2]};
        AppendTri(v, idx, bi0, bi1, bo1, {0, -1, 0});
        AppendTri(v, idx, bi0, bo1, bo0, {0, -1, 0});
        const uint32_t tr = rings * stride;
        const Vec3 to0 = {v[oBase + tr + s].pos[0], v[oBase + tr + s].pos[1], v[oBase + tr + s].pos[2]};
        const Vec3 to1 = {v[oBase + tr + s + 1].pos[0], v[oBase + tr + s + 1].pos[1], v[oBase + tr + s + 1].pos[2]};
        const Vec3 ti0 = {v[iBase + tr + s].pos[0], v[iBase + tr + s].pos[1], v[iBase + tr + s].pos[2]};
        const Vec3 ti1 = {v[iBase + tr + s + 1].pos[0], v[iBase + tr + s + 1].pos[1], v[iBase + tr + s + 1].pos[2]};
        AppendTri(v, idx, to0, to1, ti1, {0, 1, 0});
        AppendTri(v, idx, to0, ti1, ti0, {0, 1, 0});
    }
    if (std::fabs((angEnd - angStart) - 2.0f * kPi) > 0.02f) {
        for (int sideI = 0; sideI < 2; ++sideI) {
            const int s = (sideI == 0) ? 0 : segs;
            const float u = (sideI == 0) ? angStart : angEnd;
            const Vec3 capN = (sideI == 0) ? Vec3{-std::cos(u), 0, std::sin(u)} : Vec3{std::cos(u), 0, -std::sin(u)};
            for (int r = 0; r < rings; ++r) {
                const uint32_t o0 = oBase + r * stride + s, o1 = o0 + stride;
                const uint32_t i0 = iBase + r * stride + s, i1 = i0 + stride;
                const Vec3 pO0{v[o0].pos[0], v[o0].pos[1], v[o0].pos[2]};
                const Vec3 pO1{v[o1].pos[0], v[o1].pos[1], v[o1].pos[2]};
                const Vec3 pI0{v[i0].pos[0], v[i0].pos[1], v[i0].pos[2]};
                const Vec3 pI1{v[i1].pos[0], v[i1].pos[1], v[i1].pos[2]};
                if (sideI == 0) {
                    AppendTri(v, idx, pI0, pO0, pO1, capN);
                    AppendTri(v, idx, pI0, pO1, pI1, capN);
                } else {
                    AppendTri(v, idx, pO0, pI0, pI1, capN);
                    AppendTri(v, idx, pO0, pI1, pO1, capN);
                }
            }
        }
    }
}

void AppendDiagBamboo(std::vector<MeshVertex>& v, std::vector<uint32_t>& idx,
                      float cx, float cz, float yBot, float yTop, float r, float slopeX, float slopeZ, int segs = 12) {
    const uint32_t base = static_cast<uint32_t>(v.size());
    for (int s = 0; s <= segs; ++s) {
        const float u = (2.0f * kPi * s) / segs;
        const float cu = std::cos(u), su = std::sin(u);
        const float yt = yTop + (slopeX * cu + slopeZ * su) * r;
        v.push_back({{cx + r * cu, yBot, cz + r * su}, {cu, 0, su}});
        v.push_back({{cx + r * cu, yt,   cz + r * su}, {cu, 0, su}});
    }
    for (int s = 0; s < segs; ++s) {
        const uint32_t a = base + s * 2;
        idx.push_back(a); idx.push_back(a + 2); idx.push_back(a + 3);
        idx.push_back(a); idx.push_back(a + 3); idx.push_back(a + 1);
    }
    const Vec3 topN = Vec3{-slopeX, 1.0f, -slopeZ}.normalized({0, 1, 0});
    const uint32_t tc = static_cast<uint32_t>(v.size());
    v.push_back({{cx, yTop, cz}, {topN.x, topN.y, topN.z}});
    for (int s = 0; s <= segs; ++s) {
        const float u = (2.0f * kPi * s) / segs;
        const float cu = std::cos(u), su = std::sin(u);
        const float yt = yTop + (slopeX * cu + slopeZ * su) * r;
        v.push_back({{cx + r * cu, yt, cz + r * su}, {topN.x, topN.y, topN.z}});
    }
    for (int s = 0; s < segs; ++s) {
        idx.push_back(tc); idx.push_back(tc + 1 + s + 1); idx.push_back(tc + 1 + s);
    }
}

void AppendDiagStrip(std::vector<MeshVertex>& v, std::vector<uint32_t>& idx,
                     const Vec3& a, const Vec3& b, float halfW, float halfD) {
    const Vec3 dir = (b - a).normalized({0, -1, 0});
    const Vec3 side = dir.cross({0, 0, 1}).normalized({1, 0, 0}) * halfW;
    const Vec3 fwd{0, 0, halfD};
    const Vec3 p0 = a - side + fwd, p1 = a + side + fwd, p2 = b + side + fwd, p3 = b - side + fwd;
    const Vec3 q0 = a - side - fwd, q1 = a + side - fwd, q2 = b + side - fwd, q3 = b - side - fwd;
    const Vec3 sN = side.normalized({1, 0, 0});
    AppendTri(v, idx, p0, p1, p2, {0, 0, 1}); AppendTri(v, idx, p0, p2, p3, {0, 0, 1});
    AppendTri(v, idx, q1, q0, q3, {0, 0, -1}); AppendTri(v, idx, q1, q3, q2, {0, 0, -1});
    AppendTri(v, idx, p1, q1, q2, sN); AppendTri(v, idx, p1, q2, p2, sN);
    AppendTri(v, idx, q0, p0, p3, -sN); AppendTri(v, idx, q0, p3, q3, -sN);
}

void AppendOffsetCylinder(std::vector<MeshVertex>& v, std::vector<uint32_t>& idx,
                          float cx, float cz, float yBot, float yTop, float rBot, float rTop, int segs = 16) {
    const float dy = yTop - yBot;
    const float slope = (rBot - rTop) / std::max(dy, 1e-4f);
    const uint32_t base = static_cast<uint32_t>(v.size());
    for (int s = 0; s <= segs; ++s) {
        const float u = (2.0f * kPi * s) / segs;
        const float cu = std::cos(u), su = std::sin(u);
        const Vec3 n = Vec3{cu, slope, su}.normalized();
        v.push_back({{cx + rBot * cu, yBot, cz + rBot * su}, {n.x, n.y, n.z}});
        v.push_back({{cx + rTop * cu, yTop, cz + rTop * su}, {n.x, n.y, n.z}});
    }
    for (int s = 0; s < segs; ++s) {
        const uint32_t a = base + s * 2;
        idx.push_back(a); idx.push_back(a + 2); idx.push_back(a + 3);
        idx.push_back(a); idx.push_back(a + 3); idx.push_back(a + 1);
    }
}

void AppendShide(std::vector<MeshVertex>& v, std::vector<uint32_t>& idx, float cx, float topY, float cz) {
    AppendBox(v, idx, {cx, topY - 0.08f, cz}, {0.045f, 0.08f, 0.006f});
    AppendBox(v, idx, {cx + 0.03f, topY - 0.21f, cz}, {0.055f, 0.075f, 0.006f});
    AppendBox(v, idx, {cx - 0.02f, topY - 0.34f, cz}, {0.048f, 0.08f, 0.006f});
}

void AppendChestPlacket(std::vector<MeshVertex>& v, std::vector<uint32_t>& idx) {
    // Flush white fur center strip hugging measured Chest front surface (y=0.00..0.24: z=+0.129..+0.034)
    const float ys[4] = {0.000f, 0.080f, 0.160f, 0.232f};
    const float zf[4] = {0.140f, 0.134f, 0.102f, 0.066f};
    const float zb[4] = {0.116f, 0.106f, 0.072f, 0.038f};
    const float hw = 0.024f;
    for (int i = 0; i < 3; ++i) {
        const float y0 = ys[i], y1 = ys[i + 1];
        const Vec3 p00{-hw, y0, zf[i]}, p10{hw, y0, zf[i]}, p11{hw, y1, zf[i+1]}, p01{-hw, y1, zf[i+1]};
        const Vec3 q00{-hw, y0, zb[i]}, q10{hw, y0, zb[i]}, q11{hw, y1, zb[i+1]}, q01{-hw, y1, zb[i+1]};
        const Vec3 nF = (p10 - p00).cross(p01 - p00).normalized({0, 0, 1});
        AppendTri(v, idx, p00, p10, p11, nF); AppendTri(v, idx, p00, p11, p01, nF);
        AppendTri(v, idx, p10, q10, q11, {1,0,0}); AppendTri(v, idx, p10, q11, p11, {1,0,0});
        AppendTri(v, idx, q00, p00, p01, {-1,0,0}); AppendTri(v, idx, q00, p01, q01, {-1,0,0});
    }
}

void AppendBuckleFrame(std::vector<MeshVertex>& v, std::vector<uint32_t>& idx,
                       float cy, float cz, float hw, float hh, float bar, float depth) {
    // Hollow 4-bar gold belt buckle frame + center prong (lets black leather belt show inside)
    const float zOff = depth * 0.5f;
    AppendBox(v, idx, {0.0f, cy + hh - bar * 0.5f, cz}, {hw, bar * 0.5f, zOff});
    AppendBox(v, idx, {0.0f, cy - hh + bar * 0.5f, cz}, {hw, bar * 0.5f, zOff});
    AppendBox(v, idx, {-hw + bar * 0.5f, cy, cz}, {bar * 0.5f, hh - bar, zOff});
    AppendBox(v, idx, { hw - bar * 0.5f, cy, cz}, {bar * 0.5f, hh - bar, zOff});
    AppendBox(v, idx, {0.0f, cy, cz}, {bar * 0.35f, hh - bar * 0.8f, zOff * 0.8f});
}

void AppendCone(std::vector<MeshVertex>& v, std::vector<uint32_t>& idx,
                float yBot, float yTop, float rBot, float rTop, int segs = 16, float scallop = 0.0f) {
    const float dy = yTop - yBot;
    const float slope = (rBot - rTop) / std::max(dy, 1e-4f);
    const uint32_t base = static_cast<uint32_t>(v.size());
    for (int s = 0; s <= segs; ++s) {
        const float u = (2.0f * kPi * s) / segs;
        const float sc = 1.0f + scallop * std::sin(u * 8.0f);
        const float cu = std::cos(u), su = std::sin(u);
        const Vec3 n = Vec3{cu, slope, su}.normalized();
        v.push_back({{rBot * sc * cu, yBot, rBot * sc * su}, {n.x, n.y, n.z}});
        v.push_back({{rTop * cu, yTop, rTop * su}, {n.x, n.y, n.z}});
    }
    for (int s = 0; s < segs; ++s) {
        const uint32_t a = base + s * 2;
        idx.push_back(a); idx.push_back(a + 2); idx.push_back(a + 3);
        idx.push_back(a); idx.push_back(a + 3); idx.push_back(a + 1);
    }
    // Bottom cap
    const uint32_t cb = static_cast<uint32_t>(v.size());
    v.push_back({{0.0f, yBot, 0.0f}, {0.0f, -1.0f, 0.0f}});
    for (int s = 0; s <= segs; ++s) {
        const float u = (2.0f * kPi * s) / segs;
        const float sc = 1.0f + scallop * std::sin(u * 8.0f);
        v.push_back({{rBot * sc * std::cos(u), yBot, rBot * sc * std::sin(u)}, {0.0f, -1.0f, 0.0f}});
    }
    for (int s = 0; s < segs; ++s) {
        idx.push_back(cb); idx.push_back(cb + 1 + s + 1); idx.push_back(cb + 1 + s);
    }
}

void AppendStarTop(std::vector<MeshVertex>& v, std::vector<uint32_t>& idx, float outerR = 0.22f, float innerR = 0.09f, float depth = 0.065f) {
    const Vec3 front{0, 0, depth}, back{0, 0, -depth};
    for (int i = 0; i < 10; ++i) {
        const float a0 = kPi * 0.5f + (2.0f * kPi * i) / 10.0f;
        const float a1 = kPi * 0.5f + (2.0f * kPi * (i + 1)) / 10.0f;
        const float r0 = (i % 2 == 0) ? outerR : innerR;
        const float r1 = ((i + 1) % 2 == 0) ? outerR : innerR;
        const Vec3 p0{std::cos(a0) * r0, std::sin(a0) * r0, 0.0f};
        const Vec3 p1{std::cos(a1) * r1, std::sin(a1) * r1, 0.0f};
        const Vec3 nF = (p0 - front).cross(p1 - front).normalized({0, 0, 1});
        const Vec3 nB = (p1 - back).cross(p0 - back).normalized({0, 0, -1});
        AppendTri(v, idx, front, p0, p1, nF);
        AppendTri(v, idx, back, p1, p0, nB);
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

    // Build 100% original license-clean Christmas & bespoke Santa outfit meshes tailored to human_mesh.bin bounds
    std::vector<MeshVertex> xV;
    std::vector<uint32_t> xI;
    auto beginPart = [&]() -> uint32_t { return static_cast<uint32_t>(xI.size()); };
    auto endPart = [&](uint32_t start) -> MeshRange {
        return {start, static_cast<uint32_t>(xI.size()) - start};
    };

    uint32_t st = beginPart(); AppendSantaHatCone(xV, xI); santaHatCone_ = endPart(st);
    // Re-fitted strictly to v2.14.5 Head+Hair bounds (cz=+0.035, rx=0.091, rz=0.111 -> zero rear gap!)
    st = beginPart();
    AppendEllipTorus(xV, xI, {0.0f, 0.192f, 0.035f}, 0.096f, 0.119f, 0.022f, -0.10f, 28, 12, 0.055f);
    AppendSphere(xV, xI, {0.165f, 0.235f, -0.075f}, 0.031f, 10, 14);
    santaHeadFur_ = endPart(st);
    st = beginPart();
    AppendEllipTorus(xV, xI, {0.0f, 0.236f, -0.006f}, 0.108f, 0.076f, 0.020f, 0.14f, 28, 12, 0.045f);
    AppendChestPlacket(xV, xI);
    santaChestFur_ = endPart(st);
    // Continuous overlap from belt top (Spine y=0.042) to Chest bottom (Spine y=0.170, +8mm overlap!)
    st = beginPart(); AppendBox(xV, xI, {0.0f, 0.110f, 0.130f}, {0.024f, 0.068f, 0.012f}); santaPlacketSpine_ = endPart(st);
    st = beginPart(); AppendEllipBeltBand(xV, xI, {0.0f, 0.048f, 0.015f}, 0.167f, 0.119f, 0.014f, 0.025f, 32); santaBelt_ = endPart(st);
    st = beginPart(); AppendBuckleFrame(xV, xI, 0.048f, 0.150f, 0.034f, 0.028f, 0.006f, 0.010f); santaBuckle_ = endPart(st);
    st = beginPart(); AppendEllipTorus(xV, xI, {0.0f, 0.008f, 0.004f}, 0.170f, 0.127f, 0.021f, 0.0f, 30, 12, 0.055f); santaHem_ = endPart(st);
    st = beginPart(); AppendEllipTorus(xV, xI, {-0.014f, -0.218f, 0.010f}, 0.034f, 0.038f, 0.013f, 0.0f, 20, 10, 0.05f); santaCuffR_ = endPart(st);
    st = beginPart(); AppendEllipTorus(xV, xI, { 0.014f, -0.218f, 0.010f}, 0.034f, 0.038f, 0.013f, 0.0f, 20, 10, 0.05f); santaCuffL_ = endPart(st);
    st = beginPart(); AppendEllipTorus(xV, xI, {-0.007f, -0.368f, -0.022f}, 0.047f, 0.056f, 0.015f, 0.0f, 22, 10, 0.05f); santaBootCuffR_ = endPart(st);
    st = beginPart(); AppendEllipTorus(xV, xI, { 0.007f, -0.368f, -0.022f}, 0.047f, 0.056f, 0.015f, 0.0f, 22, 10, 0.05f); santaBootCuffL_ = endPart(st);

    // Scenic pine tree: sturdy trunk + 3 scalloped evergreen cone tiers + frosted snow caps near upper tips
    st = beginPart(); AppendCone(xV, xI, 0.0f, 0.85f, 0.16f, 0.11f, 12); treeTrunk_ = endPart(st);
    st = beginPart();
    AppendCone(xV, xI, 0.65f, 1.95f, 1.18f, 0.36f, 18, 0.08f);
    AppendCone(xV, xI, 1.48f, 2.75f, 0.90f, 0.25f, 18, 0.08f);
    AppendCone(xV, xI, 2.25f, 3.48f, 0.60f, 0.03f, 16, 0.08f);
    treeFoliage_ = endPart(st);
    st = beginPart();
    AppendCone(xV, xI, 1.52f, 1.97f, 0.640f, 0.372f, 18, 0.06f);
    AppendCone(xV, xI, 2.30f, 2.77f, 0.495f, 0.262f, 18, 0.06f);
    AppendCone(xV, xI, 2.96f, 3.51f, 0.285f, 0.030f, 16, 0.05f);
    treeSnow_ = endPart(st);
    st = beginPart(); AppendStarTop(xV, xI, 0.24f, 0.095f, 0.07f); starTop_ = endPart(st);

    // Pre-bake static batched world-space Christmas trees (33 -> 3 draws!) & 8 twinkling bulb batches (110 -> 8 draws!)
    struct TreeDefInit { float x, z, s, yaw; };
    static constexpr TreeDefInit kTreesInit[] = {
        { 0.0f, -7.2f, 1.38f, 0.00f},
        {-3.8f, -6.4f, 1.05f, 0.70f},
        { 3.9f, -6.2f, 1.00f, 1.30f},
        {-6.8f, -3.5f, 0.94f, 2.10f},
        { 6.9f, -3.2f, 1.12f, 0.45f},
        {-7.9f,  1.2f, 0.88f, 1.80f},
        { 8.0f,  1.4f, 0.92f, 2.65f},
        {-6.4f,  5.6f, 0.86f, 0.95f},
        { 6.6f,  5.8f, 0.95f, 1.55f},
        {-2.8f,  8.6f, 0.84f, 2.30f},
        { 3.2f,  8.8f, 0.88f, 0.25f},
    };
    auto appendTransformedRange = [&](const MeshRange& src, const Mat4& xf) {
        const uint32_t vBase = static_cast<uint32_t>(xV.size());
        const size_t nIdx = src.indexCount;
        uint32_t minV = std::numeric_limits<uint32_t>::max(), maxV = 0;
        for (size_t k = 0; k < nIdx; ++k) {
            const uint32_t vi = xI[src.firstIndex + k];
            if (vi < minV) minV = vi;
            if (vi > maxV) maxV = vi;
        }
        xV.reserve(xV.size() + static_cast<size_t>(maxV - minV + 1u));
        const float sc = std::sqrt(xf.m[0]*xf.m[0] + xf.m[1]*xf.m[1] + xf.m[2]*xf.m[2]);
        const float invS = (sc > 1e-5f) ? (1.0f / sc) : 1.0f;
        for (uint32_t vi = minV; vi <= maxV; ++vi) {
            const MeshVertex mv = xV[vi]; // copy by value (safe even if vector reallocates!)
            const Vec3 tp = xf.transformPoint({mv.pos[0], mv.pos[1], mv.pos[2]});
            const Vec3 tn{
                (xf.m[0]*mv.normal[0] + xf.m[4]*mv.normal[1] + xf.m[8]*mv.normal[2]) * invS,
                (xf.m[1]*mv.normal[0] + xf.m[5]*mv.normal[1] + xf.m[9]*mv.normal[2]) * invS,
                (xf.m[2]*mv.normal[0] + xf.m[6]*mv.normal[1] + xf.m[10]*mv.normal[2]) * invS
            };
            const Vec3 nrm = tn.normalized({0, 1, 0});
            xV.push_back({{tp.x, tp.y, tp.z}, {nrm.x, nrm.y, nrm.z}});
        }
        for (size_t k = 0; k < nIdx; ++k) {
            xI.push_back(vBase + (xI[src.firstIndex + k] - minV));
        }
    };
    st = beginPart();
    for (const auto& tr : kTreesInit) appendTransformedRange(treeTrunk_, Mat4::fromTRS({tr.x, 0.0f, tr.z}, Quat::fromAxisAngle({0,1,0}, tr.yaw), {tr.s, tr.s, tr.s}));
    allTreesTrunk_ = endPart(st);
    st = beginPart();
    for (const auto& tr : kTreesInit) appendTransformedRange(treeFoliage_, Mat4::fromTRS({tr.x, 0.0f, tr.z}, Quat::fromAxisAngle({0,1,0}, tr.yaw), {tr.s, tr.s, tr.s}));
    allTreesFoliage_ = endPart(st);
    st = beginPart();
    for (const auto& tr : kTreesInit) appendTransformedRange(treeSnow_, Mat4::fromTRS({tr.x, 0.0f, tr.z}, Quat::fromAxisAngle({0,1,0}, tr.yaw), {tr.s, tr.s, tr.s}));
    allTreesSnow_ = endPart(st);

    for (int bi = 0; bi < 8; ++bi) {
        st = beginPart();
        const int wantCol = bi & 3;
        const int wantPhase = (bi >> 2) & 1;
        for (size_t ti = 0; ti < sizeof(kTreesInit) / sizeof(kTreesInit[0]); ++ti) {
            const auto& tr = kTreesInit[ti];
            for (int k = 0; k < 10; ++k) {
                if (((static_cast<int>(ti) + k) & 3) != wantCol) continue;
                if (((static_cast<int>(ti) * 3 + k) & 1) != wantPhase) continue;
                const float h = 0.85f + k * 0.245f;
                const float r = (1.10f - 0.29f * h) * tr.s;
                const float ang = tr.yaw + k * 2.39996f + ti * 0.6f;
                AppendSphere(xV, xI, {tr.x + std::cos(ang) * r, h * tr.s, tr.z + std::sin(ang) * r}, 0.075f * tr.s, 7, 10);
            }
        }
        bulbBatches_[bi] = endPart(st);
    }

    // Precompute constant per-flake seeds once (eliminates 780 sin() + 780 floor() calls per frame!)
    for (uint32_t i = 0; i < kSnowCount; ++i) {
        const float fi = static_cast<float>(i);
        const float h1 = std::sin(fi * 12.9898f) * 43758.5453f;
        const float h2 = std::sin(fi * 78.2330f) * 24634.6345f;
        const float h3 = std::sin(fi * 39.4250f) * 31987.1234f;
        const float f1 = h1 - std::floor(h1);
        const float f2 = h2 - std::floor(h2);
        const float f3 = h3 - std::floor(h3);
        snowSeeds_[i] = {f1 * 14.0f, f2 * 7.0f, f3 * 14.0f, 0.55f + 0.55f * f1, 0.018f + 0.022f * f3, 0.9f + f2, fi};
    }

    ctx.CreateBuffer(xV.size() * sizeof(MeshVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, santaVB_, true);
    std::memcpy(santaVB_.mapped, xV.data(), xV.size() * sizeof(MeshVertex));
    ctx.CreateBuffer(xI.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, santaIB_, true);
    std::memcpy(santaIB_.mapped, xI.data(), xI.size() * sizeof(uint32_t));
    ctx.CreateBuffer(sizeof(MeshVertex) * kSnowVerts, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, snowVB_, true);
    snowVerts_.resize(kSnowVerts);
    HPD_LOGI("Christmas/Santa procedural meshes ready: %zu verts, %zu indices", xV.size(), xI.size());

    // Build 100% original license-clean New Year (NWYR) Kimono + Haori + Torii + Kadomatsu + Lanterns!
    {
        std::vector<MeshVertex> nV;
        std::vector<uint32_t> nI;
        auto nb = [&]() -> uint32_t { return static_cast<uint32_t>(nI.size()); };
        auto ne = [&](uint32_t s) -> MeshRange { return {s, static_cast<uint32_t>(nI.size()) - s}; };

        // Parametric chest & haori shell dimensions (shared by collars, lapel piping, himo & kamon for 0mm gaps!)
        constexpr float kKimCz = 0.010f, kKimBot = -0.025f, kKimTop = 0.250f, kKimDrop = 0.020f;
        constexpr float kKimRxB = 0.190f, kKimRzB = 0.148f, kKimRxM = 0.212f, kKimRzM = 0.156f, kKimNRx = 0.088f, kKimNRz = 0.086f;
        constexpr float kHaoCz = 0.010f, kHaoBot = -0.024f, kHaoTop = 0.258f, kHaoDrop = 0.022f;
        constexpr float kHaoRxB = 0.204f, kHaoRzB = 0.160f, kHaoRxM = 0.224f, kHaoRzM = 0.168f, kHaoNRx = 0.100f, kHaoNRz = 0.096f;
        constexpr float kHaoGap = 0.44f;

        auto kimSurfPt = [&](float t, float xFrac, float zPush) -> Vec3 {
            float rx = 0.0f, rz = 0.0f;
            ShoulderGarmentRadii(t, kKimRxB, kKimRzB, kKimRxM, kKimRzM, kKimNRx, kKimNRz, rx, rz);
            const float x = xFrac * rx;
            const float nx = std::max(-0.98f, std::min(0.98f, x / std::max(rx, 1e-4f)));
            const float z = kKimCz + rz * std::sqrt(std::max(0.02f, 1.0f - nx * nx)) + zPush;
            const float yTop = kKimTop - kKimDrop * nx * nx;
            return {x, kKimBot + (yTop - kKimBot) * t, z};
        };
        auto haoEdgePt = [&](float t, float side, float push) -> Vec3 {
            float rx = 0.0f, rz = 0.0f;
            ShoulderGarmentRadii(t, kHaoRxB, kHaoRzB, kHaoRxM, kHaoRzM, kHaoNRx, kHaoNRz, rx, rz);
            const float u = side * kHaoGap;
            const float su = std::sin(u), cu = std::cos(u);
            const float yTop = kHaoTop - kHaoDrop * su * su;
            return {(rx + push) * su, kHaoBot + (yTop - kHaoBot) * t, kHaoCz + (rz + push) * cu};
        };

        // Surface-hugging Kimono 右前 white han'eri + colored V-lapels (wearer's right = -X tucked under left = +X)
        uint32_t ns = nb();
        for (int k = 0; k < 5; ++k) {
            const float t0 = 0.96f - 0.16f * k, t1 = 0.96f - 0.16f * (k + 1);
            const float xf0 = 0.62f * (1.0f - k * 0.24f), xf1 = 0.62f * (1.0f - (k + 1) * 0.24f);
            AppendDiagStrip(nV, nI, kimSurfPt(t0, -xf0, 0.010f), kimSurfPt(t1, -xf1, 0.010f), 0.011f, 0.006f);
            AppendDiagStrip(nV, nI, kimSurfPt(t0,  xf0, 0.014f), kimSurfPt(t1,  xf1, 0.014f), 0.011f, 0.006f);
        }
        AppendEllipTorus(nV, nI, {0.0f, 0.248f, 0.004f}, 0.090f, 0.084f, 0.010f, 0.08f, 24, 8, 0.0f);
        nwyrHaneri_ = ne(ns);

        ns = nb();
        for (int k = 0; k < 5; ++k) {
            const float t0 = 0.94f - 0.17f * k, t1 = 0.94f - 0.17f * (k + 1);
            const float xf0 = 0.72f - k * 0.16f, xf1 = 0.72f - (k + 1) * 0.16f;
            AppendDiagStrip(nV, nI, kimSurfPt(t0, -xf0, 0.007f), kimSurfPt(t1, -xf1, 0.007f), 0.018f, 0.007f);
        }
        nwyrKimonoCollarR_ = ne(ns);

        ns = nb();
        for (int k = 0; k < 5; ++k) {
            const float t0 = 0.94f - 0.17f * k, t1 = 0.94f - 0.17f * (k + 1);
            const float xf0 = 0.72f - k * 0.16f, xf1 = 0.72f - (k + 1) * 0.16f;
            AppendDiagStrip(nV, nI, kimSurfPt(t0,  xf0, 0.011f), kimSurfPt(t1,  xf1, 0.011f), 0.018f, 0.007f);
        }
        nwyrKimonoCollarL_ = ne(ns);

        ns = nb();
        AppendShoulderHaoriShell(nV, nI, kKimCz, kKimBot, kKimTop, kKimDrop, kKimRxB, kKimRzB, kKimRxM, kKimRzM, kKimNRx, kKimNRz, 0.0f, 2.0f * kPi, 0.010f, 30, 8);
        nwyrKimonoChest_ = ne(ns);
        ns = nb();
        AppendEllipArcShell(nV, nI, 0.0f, 0.004f, -0.105f, 0.175f, 0.190f, 0.150f, 0.188f, 0.148f, 0.0f, 2.0f * kPi, 0.010f, 28, 3);
        nwyrKimonoSpine_ = ne(ns);
        ns = nb();
        // Dedicated Pelvis kimono wrap covering crotch/hips cleanly between open haori tails!
        AppendEllipArcShell(nV, nI, 0.0f, 0.000f, -0.155f, 0.075f, 0.204f, 0.160f, 0.196f, 0.154f, 0.0f, 2.0f * kPi, 0.010f, 28, 3);
        nwyrKimonoPelvis_ = ne(ns);

        // Rounded shoulder-hugging open-front Haori jacket (zero barrel collar & zero poke-through!)
        ns = nb();
        AppendShoulderHaoriShell(nV, nI, kHaoCz, kHaoBot, kHaoTop, kHaoDrop, kHaoRxB, kHaoRzB, kHaoRxM, kHaoRzM, kHaoNRx, kHaoNRz, kHaoGap, 2.0f * kPi - kHaoGap, 0.010f, 30, 8);
        nwyrHaoriChest_ = ne(ns);
        ns = nb();
        AppendEllipArcShell(nV, nI, 0.0f, 0.004f, -0.032f, 0.180f, 0.204f, 0.162f, 0.204f, 0.160f, kHaoGap, 2.0f * kPi - kHaoGap, 0.010f, 28, 2);
        nwyrHaoriSpine_ = ne(ns);
        ns = nb();
        AppendEllipArcShell(nV, nI, 0.0f, 0.004f, -0.180f, 0.070f, 0.218f, 0.172f, 0.208f, 0.164f, kHaoGap + 0.02f, 2.0f * kPi - (kHaoGap + 0.02f), 0.010f, 28, 3);
        nwyrHaoriPelvis_ = ne(ns);

        // Surface-locked slim gold lapel piping + flush circular back kamon crest
        ns = nb();
        for (int k = 0; k < 6; ++k) {
            const float t0 = 0.0f + 0.16f * k, t1 = 0.0f + 0.16f * (k + 1);
            AppendDiagStrip(nV, nI, haoEdgePt(t0,  1.0f, 0.003f), haoEdgePt(t1,  1.0f, 0.003f), 0.0045f, 0.0055f);
            AppendDiagStrip(nV, nI, haoEdgePt(t0, -1.0f, 0.003f), haoEdgePt(t1, -1.0f, 0.003f), 0.0045f, 0.0055f);
        }
        {
            const float kt = 0.68f;
            float krx = 0.0f, krz = 0.0f;
            ShoulderGarmentRadii(kt, kHaoRxB, kHaoRzB, kHaoRxM, kHaoRzM, kHaoNRx, kHaoNRz, krx, krz);
            const float ky = kHaoBot + (kHaoTop - kHaoBot) * kt;
            const float kz = kHaoCz - krz - 0.001f;
            AppendSphere(nV, nI, {0.0f, ky, kz}, 0.021f, 8, 12);
        }
        nwyrHaoriTrim_ = ne(ns);
        ns = nb();
        const float xs = 0.206f * std::sin(kHaoGap), zs = 0.004f + 0.164f * std::cos(kHaoGap);
        AppendBox(nV, nI, { xs, 0.074f, zs}, {0.0045f, 0.106f, 0.006f});
        AppendBox(nV, nI, {-xs, 0.074f, zs}, {0.0045f, 0.106f, 0.006f});
        nwyrHaoriTrimS_ = ne(ns);
        ns = nb();
        const float xp = 0.215f * std::sin(kHaoGap + 0.02f), zp = 0.004f + 0.170f * std::cos(kHaoGap + 0.02f);
        AppendBox(nV, nI, { xp, -0.056f, zp}, {0.0045f, 0.122f, 0.006f});
        AppendBox(nV, nI, {-xp, -0.056f, zp}, {0.0045f, 0.122f, 0.006f});
        nwyrHaoriTrimP_ = ne(ns);

        // Soft curved haori-himo tie cord connecting left/right haori lapels directly!
        ns = nb();
        {
            const Vec3 hpL = haoEdgePt(0.41f, -1.0f, 0.004f);
            const Vec3 hpR = haoEdgePt(0.41f,  1.0f, 0.004f);
            const Vec3 hpM{0.0f, hpL.y - 0.009f, std::max(hpL.z + 0.008f, kHaoCz + kHaoRzM + 0.002f)};
            AppendDiagStrip(nV, nI, hpL, hpM, 0.004f, 0.004f);
            AppendDiagStrip(nV, nI, hpM, hpR, 0.004f, 0.004f);
            AppendSphere(nV, nI, {hpM.x, hpM.y, hpM.z + 0.003f}, 0.009f, 6, 10);
        }
        nwyrHaoriHimo_ = ne(ns);

        // Wide brocade Obi sash + gold obijime cord + snug flat back kaku-obi knot
        ns = nb();
        AppendEllipBeltBand(nV, nI, {0.0f, 0.050f, 0.004f}, 0.196f, 0.154f, 0.013f, 0.044f, 30);
        AppendBox(nV, nI, {0.0f, 0.050f, -0.156f}, {0.052f, 0.036f, 0.012f});
        nwyrObi_ = ne(ns);
        ns = nb();
        AppendEllipBeltBand(nV, nI, {0.0f, 0.050f, 0.004f}, 0.209f, 0.167f, 0.005f, 0.007f, 30);
        AppendBox(nV, nI, {0.0f, 0.050f, -0.169f}, {0.016f, 0.037f, 0.005f});
        nwyrObiGold_ = ne(ns);

        // Soft tailored rounded wafuku sleeves with sleek hanging tamoto
        ns = nb(); AppendKimonoSleeve(nV, nI,  1.0f); nwyrSleeveR_ = ne(ns);
        ns = nb(); AppendKimonoSleeve(nV, nI, -1.0f); nwyrSleeveL_ = ne(ns);

        // Smoothly overlapping flared hakama/kimono leg drapes (continuous knee overlap!)
        ns = nb(); AppendOffsetCylinder(nV, nI,  0.014f, 0.000f, -0.440f, 0.068f, 0.106f, 0.114f, 22); nwyrThighR_ = ne(ns);
        ns = nb(); AppendOffsetCylinder(nV, nI, -0.014f, 0.000f, -0.440f, 0.068f, 0.106f, 0.114f, 22); nwyrThighL_ = ne(ns);
        ns = nb(); AppendOffsetCylinder(nV, nI, -0.006f, -0.018f, -0.415f, 0.072f, 0.092f, 0.106f, 22); nwyrShinR_ = ne(ns);
        ns = nb(); AppendOffsetCylinder(nV, nI,  0.006f, -0.018f, -0.415f, 0.072f, 0.092f, 0.106f, 22); nwyrShinL_ = ne(ns);

        ns = nb(); AppendEllipTorus(nV, nI, {-0.004f, 0.028f, -0.012f}, 0.046f, 0.056f, 0.012f, 0.0f, 20, 8, 0.0f); nwyrTabiR_ = ne(ns);
        ns = nb(); AppendEllipTorus(nV, nI, { 0.004f, 0.028f, -0.012f}, 0.046f, 0.056f, 0.012f, 0.0f, 20, 8, 0.0f); nwyrTabiL_ = ne(ns);
        ns = nb();
        AppendDiagStrip(nV, nI, {-0.004f, 0.026f, 0.125f}, {-0.046f, 0.006f, 0.028f}, 0.008f, 0.006f);
        AppendDiagStrip(nV, nI, {-0.004f, 0.026f, 0.125f}, { 0.038f, 0.006f, 0.028f}, 0.008f, 0.006f);
        nwyrZoriR_ = ne(ns);
        ns = nb();
        AppendDiagStrip(nV, nI, { 0.004f, 0.026f, 0.125f}, {-0.038f, 0.006f, 0.028f}, 0.008f, 0.006f);
        AppendDiagStrip(nV, nI, { 0.004f, 0.026f, 0.125f}, { 0.046f, 0.006f, 0.028f}, 0.008f, 0.006f);
        nwyrZoriL_ = ne(ns);

        // Hero Vermilion Torii Gate (at z = -6.8m, framing Hatsuhinode sunrise!)
        const float tz = -6.8f;
        ns = nb();
        AppendOffsetCylinder(nV, nI, -1.52f, tz, 0.36f, 3.56f, 0.20f, 0.158f, 16);
        AppendOffsetCylinder(nV, nI,  1.52f, tz, 0.36f, 3.56f, 0.20f, 0.158f, 16);
        AppendBox(nV, nI, {0.0f, 2.86f, tz}, {2.24f, 0.125f, 0.095f});
        AppendBox(nV, nI, {0.0f, 3.60f, tz}, {2.58f, 0.13f,  0.145f});
        AppendBox(nV, nI, {0.0f, 3.24f, tz}, {0.13f, 0.36f,  0.095f});
        nwyrToriiRed_ = ne(ns);

        ns = nb();
        AppendOffsetCylinder(nV, nI, -1.52f, tz, 0.00f, 0.42f, 0.29f, 0.22f, 16);
        AppendOffsetCylinder(nV, nI,  1.52f, tz, 0.00f, 0.42f, 0.29f, 0.22f, 16);
        AppendBox(nV, nI, {0.0f, 3.78f, tz}, {2.42f, 0.10f, 0.20f});
        AppendDiagStrip(nV, nI, {-2.38f, 3.78f, tz}, {-2.98f, 3.92f, tz}, 0.20f, 0.10f);
        AppendDiagStrip(nV, nI, { 2.38f, 3.78f, tz}, { 2.98f, 3.92f, tz}, 0.20f, 0.10f);
        AppendBox(nV, nI, {0.0f, 3.26f, tz + 0.11f}, {0.26f, 0.34f, 0.04f});
        nwyrToriiDark_ = ne(ns);

        ns = nb();
        AppendBox(nV, nI, {0.0f, 3.26f, tz + 0.10f}, {0.30f, 0.38f, 0.03f});
        for (int i = 0; i < 10; ++i) {
            const float t0 = -1.0f + 0.2f * i, t1 = -1.0f + 0.2f * (i + 1);
            const float x0 = t0 * 1.44f, x1 = t1 * 1.44f;
            const float y0 = 2.66f + 0.14f * t0 * t0, y1 = 2.66f + 0.14f * t1 * t1;
            const float xm = 0.5f * (x0 + x1), ym = 0.5f * (y0 + y1);
            const float r = 0.068f - 0.025f * std::fabs(0.5f * (t0 + t1));
            AppendSphere(nV, nI, {xm, ym, tz + 0.12f}, r, 7, 10);
        }
        nwyrToriiGold_ = ne(ns);

        ns = nb();
        AppendShide(nV, nI, -0.78f, 2.62f, tz + 0.14f);
        AppendShide(nV, nI,  0.00f, 2.58f, tz + 0.14f);
        AppendShide(nV, nI,  0.78f, 2.62f, tz + 0.14f);
        nwyrToriiWhite_ = ne(ns);

        // 6 Kadomatsu (pair framing Torii + 4 perimeter!)
        struct KadoDef { float x, z, yaw; };
        static constexpr KadoDef kKados[] = {
            {-2.70f, -5.75f,  0.25f},
            { 2.70f, -5.75f, -0.25f},
            {-5.90f, -3.50f,  0.75f},
            { 5.90f, -3.50f, -0.75f},
            {-6.40f,  2.80f,  1.25f},
            { 6.40f,  2.80f, -1.25f},
        };
        ns = nb();
        for (const auto& kd : kKados) AppendOffsetCylinder(nV, nI, kd.x, kd.z, 0.0f, 0.56f, 0.30f, 0.28f, 16);
        nwyrKadoStraw_ = ne(ns);
        ns = nb();
        for (const auto& kd : kKados) {
            AppendEllipTorus(nV, nI, {kd.x, 0.14f, kd.z}, 0.30f, 0.30f, 0.020f, 0.0f, 16, 6, 0.0f);
            AppendEllipTorus(nV, nI, {kd.x, 0.30f, kd.z}, 0.295f, 0.295f, 0.020f, 0.0f, 16, 6, 0.0f);
            AppendEllipTorus(nV, nI, {kd.x, 0.46f, kd.z}, 0.29f, 0.29f, 0.022f, 0.0f, 16, 6, 0.0f);
        }
        nwyrKadoRope_ = ne(ns);
        ns = nb();
        for (const auto& kd : kKados) {
            AppendDiagBamboo(nV, nI, kd.x,         kd.z - 0.05f, 0.48f, 1.38f, 0.068f,  0.0f, -0.95f, 12);
            AppendDiagBamboo(nV, nI, kd.x - 0.10f, kd.z + 0.04f, 0.48f, 1.16f, 0.062f,  0.55f, -0.70f, 12);
            AppendDiagBamboo(nV, nI, kd.x + 0.10f, kd.z + 0.04f, 0.48f, 1.04f, 0.062f, -0.55f, -0.70f, 12);
        }
        nwyrKadoBamboo_ = ne(ns);
        ns = nb();
        for (const auto& kd : kKados) {
            for (int k = 0; k < 6; ++k) {
                const float a = kd.yaw + k * (kPi / 3.0f);
                AppendSphere(nV, nI, {kd.x + std::cos(a) * 0.21f, 0.62f, kd.z + std::sin(a) * 0.21f}, 0.13f, 6, 9);
            }
        }
        nwyrKadoPine_ = ne(ns);
        ns = nb();
        for (const auto& kd : kKados) {
            AppendSphere(nV, nI, {kd.x - 0.16f, 0.72f, kd.z + 0.22f}, 0.042f, 6, 8);
            AppendSphere(nV, nI, {kd.x + 0.18f, 0.68f, kd.z + 0.20f}, 0.038f, 6, 8);
        }
        nwyrKadoPlumRed_ = ne(ns);
        ns = nb();
        for (const auto& kd : kKados) {
            AppendSphere(nV, nI, {kd.x + 0.02f, 0.76f, kd.z + 0.24f}, 0.040f, 6, 8);
            AppendSphere(nV, nI, {kd.x - 0.08f, 0.66f, kd.z + 0.28f}, 0.034f, 6, 8);
        }
        nwyrKadoPlumWht_ = ne(ns);

        // 4 Warm HDR Glowing Paper Lanterns on Dark Timber Posts
        struct LantDef { float x, z; };
        static constexpr LantDef kLants[] = {
            {-3.95f, -4.45f}, { 3.95f, -4.45f},
            {-4.95f,  0.50f}, { 4.95f,  0.50f},
        };
        ns = nb();
        for (const auto& lt : kLants) {
            AppendOffsetCylinder(nV, nI, lt.x, lt.z, 0.0f, 2.38f, 0.075f, 0.055f, 10);
            const float sx = (lt.x < 0.0f) ? 1.0f : -1.0f;
            AppendBox(nV, nI, {lt.x + sx * 0.16f, 2.28f, lt.z}, {0.22f, 0.045f, 0.045f});
            AppendOffsetCylinder(nV, nI, lt.x + sx * 0.30f, lt.z, 2.15f, 2.24f, 0.10f, 0.08f, 12);
            AppendOffsetCylinder(nV, nI, lt.x + sx * 0.30f, lt.z, 1.72f, 1.80f, 0.08f, 0.10f, 12);
        }
        nwyrLanternWood_ = ne(ns);
        ns = nb();
        for (const auto& lt : kLants) {
            const float sx = (lt.x < 0.0f) ? 1.0f : -1.0f;
            AppendOffsetCylinder(nV, nI, lt.x + sx * 0.30f, lt.z, 1.80f, 2.15f, 0.165f, 0.165f, 14);
        }
        nwyrLanternGlow_ = ne(ns);

        ctx.CreateBuffer(nV.size() * sizeof(MeshVertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, nwyrVB_, true);
        std::memcpy(nwyrVB_.mapped, nV.data(), nV.size() * sizeof(MeshVertex));
        ctx.CreateBuffer(nI.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, nwyrIB_, true);
        std::memcpy(nwyrIB_.mapped, nI.data(), nI.size() * sizeof(uint32_t));
        HPD_LOGI("New Year (NWYR) procedural meshes ready: %zu verts, %zu indices", nV.size(), nI.size());
    }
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
    ctx.DestroyBuffer(santaVB_); ctx.DestroyBuffer(santaIB_);
    ctx.DestroyBuffer(nwyrVB_); ctx.DestroyBuffer(nwyrIB_);
    ctx.DestroyBuffer(snowVB_);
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
    const Vec3 shCenter = (settings.locoMode == 2)
        ? Vec3{input.State().cameraTarget.x, 0.5f, input.State().cameraTarget.z}
        : Vec3{0.0f, 0.5f, 0.0f};
    const float shHalf = (settings.locoMode == 2) ? 5.5f : 4.5f;
    const Mat4 lightVP = Mat4::orthoVulkan(-shHalf, shHalf, -shHalf, shHalf, 1.0f, 26.0f) *
                         Mat4::lookAt(shCenter + lightDir * 12.0f, shCenter, {0.0f, 1.0f, 0.0f});

    // Update UBO + Muscle SSBO
    SceneUBO ubo{};
    ubo.viewProj = viewProj;
    ubo.lightVP = lightVP;
    ubo.camPos_xray = {camPos.x, camPos.y, camPos.z, settings.xrayBlend};
    ubo.lightDir_ice = {lightDir.x, lightDir.y, lightDir.z, settings.iceBlend};
    ubo.time_quake = {static_cast<float>(snap.simTimeSeconds), settings.quakeStrength, settings.focusDepth,
                      static_cast<float>(ext.width) / std::max(1.0f, static_cast<float>(ext.height))};
    ubo.xmas_params = {settings.xmasBlend, static_cast<float>(snap.simTimeSeconds), settings.nwyrBlend, 0.0f};
    std::memcpy(sceneUBO_.mapped, &ubo, sizeof(ubo));

    // Per-bone AIST anthropometric scaling per body archetype (0..5):
    //   - Isotropic head scale (0.94..1.04) eliminates melon-head Stocky & egg-head TallLean!
    //   - Regional chest/waist/pelvis/limb X/Z ratios give genuine V-taper (Athletic), lean model (TallLean),
    //     compact balanced (Petite), and sturdy natural build (Stocky/TallBroad) while locking axial Y = hS
    //     on torso/limbs so every joint & shoe sole stays 100% connected with ZERO detachment!
    auto computeBoneScale = [](const AgentRenderData& a, size_t bi) -> Vec3 {
        struct ArchShape {
            float headIso;
            float chestX, chestZ;
            float waistX, waistZ;
            float pelvisX, pelvisZ;
            float armXZ, legXZ, extXZ;
        };
        static constexpr ArchShape kShapes[6] = {
            // 0 Standard (172cm, ~7.5 heads)
            {1.00f, 1.00f, 1.00f, 0.98f, 0.98f, 1.00f, 1.00f, 0.99f, 1.00f, 1.00f},
            // 1 Tall & Lean (189cm, ~8.0 heads, sleek athletic fashion-model silhouette)
            {1.01f, 0.92f, 0.89f, 0.84f, 0.85f, 0.88f, 0.87f, 0.86f, 0.87f, 0.93f},
            // 2 Petite (152cm, ~7.0 heads, soft narrow shoulders, balanced hip ratio)
            {0.94f, 0.85f, 0.86f, 0.82f, 0.83f, 0.91f, 0.90f, 0.84f, 0.88f, 0.88f},
            // 3 Athletic (179cm, ~7.7 heads, crisp V-taper chest/shoulders -> trim waist!)
            {1.01f, 1.10f, 1.08f, 0.96f, 0.96f, 1.02f, 1.01f, 1.08f, 1.06f, 1.03f},
            // 4 Stocky (158cm, ~7.1 heads, isotropic natural head — ZERO 1.28x melon-head distortion!)
            {0.98f, 1.16f, 1.16f, 1.14f, 1.16f, 1.15f, 1.15f, 1.14f, 1.15f, 1.02f},
            // 5 Tall & Broad (189cm, ~7.9 heads, powerful V-taper heavy athletic frame)
            {1.04f, 1.16f, 1.15f, 1.07f, 1.08f, 1.11f, 1.10f, 1.14f, 1.13f, 1.08f},
        };
        const int idx = (a.archetypeIndex >= 0 && a.archetypeIndex < 6) ? a.archetypeIndex : 0;
        const ArchShape& s = kShapes[idx];
        const float hS = a.heightScale;
        switch (bi) {
        case kBoneHead:      return {s.headIso, s.headIso, s.headIso};
        case kBoneChest:     return {s.chestX,  hS, s.chestZ};
        case kBoneSpine:     return {s.waistX,  hS, s.waistZ};
        case kBonePelvis:    return {s.pelvisX, hS, s.pelvisZ};
        case kBoneRUpperArm:
        case kBoneLUpperArm:
        case kBoneRForearm:
        case kBoneLForearm:  return {s.armXZ,   hS, s.armXZ};
        case kBoneRHand:
        case kBoneLHand:     return {s.extXZ,   hS, s.extXZ};
        case kBoneRThigh:
        case kBoneLThigh:
        case kBoneRShin:
        case kBoneLShin:     return {s.legXZ,   hS, s.legXZ};
        case kBoneRFoot:
        case kBoneLFoot:     return {s.extXZ,   hS, s.extXZ};
        default:             return {a.widthScale, hS, a.widthScale};
        }
    };

    auto* mArr = static_cast<float*>(muscleSSBO_.mapped);
    auto* sArr = static_cast<Mat4*>(skinSSBO_.mapped);
    for (size_t ai = 0; ai < snap.agents.size() && (ai + 1) * kBoneCount <= kMaxMuscles; ++ai) {
        const auto& a = snap.agents[ai];
        for (size_t bi = 0; bi < kBoneCount; ++bi) {
            mArr[ai * kBoneCount + bi] = (bi < a.muscleActivations.size()) ? a.muscleActivations[bi] : 0.1f;
            if (bi < a.boneTransforms.size()) {
                sArr[ai * kBoneCount + bi] = a.boneTransforms[bi] * Mat4::scale(computeBoneScale(a, bi)) * invBind_[bi];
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
        const float xb = clampf(settings.xmasBlend, 0.0f, 1.0f);
        const float nb = clampf(settings.nwyrBlend, 0.0f, 1.0f);
        float cr = lerpf(0.045f, 0.024f, xb), cg = lerpf(0.06f, 0.044f, xb), cb = lerpf(0.09f, 0.105f, xb);
        cr = lerpf(cr, 0.34f, nb); cg = lerpf(cg, 0.19f, nb); cb = lerpf(cb, 0.16f, nb);
        clr[0].color = {{cr, cg, cb, 1.0f}};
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
                const float boost = (isLocked ? 1.28f : 1.00f) * lerpf(1.0f, 1.18f, xb);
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

        // Christmas Mode: Bespoke archetype-colored Santa outfit + perimeter pine trees + HDR ornaments + snow!
        const bool drawXmas = (xb > 0.02f);
        if (drawXmas && santaVB_.buffer && santaIB_.buffer) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pbrPipe_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pbrPL_, 0, 1, &sceneDS_, 0, nullptr);
            vkCmdBindVertexBuffers(cmd, 0, 1, &santaVB_.buffer, &zeroOff);
            vkCmdBindIndexBuffer(cmd, santaIB_.buffer, 0, VK_INDEX_TYPE_UINT32);
            auto drawRange = [&](const MeshRange& r, const Mat4& model, const Vec3& col, float rough, float metal, float sss) {
                PbrPush pc{model, {col.x, col.y, col.z, rough}, {metal, -1.0f, 0.0f, sss}};
                vkCmdPushConstants(cmd, pbrPL_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
                vkCmdDrawIndexed(cmd, r.indexCount, 1, r.firstIndex, 0, 0);
            };
            const Vec3 furCol{0.94f, 0.93f, 0.91f};
            const Vec3 beltCol{0.06f, 0.055f, 0.06f};
            const Vec3 goldCol{1.35f, 1.00f, 0.24f};
            // Keep X-Ray silhouette uncluttered when X-Ray is heavily blended in
            if (xb > 0.15f && settings.xrayBlend < 0.55f) {
                for (size_t ai = 0; ai < snap.agents.size() && (ai + 1) * kBoneCount <= kMaxMuscles; ++ai) {
                    const auto& a = snap.agents[ai];
                    if (a.boneTransforms.size() < kBoneCount) continue;
                    const auto boneMat = [&](int bi) -> Mat4 {
                        return a.boneTransforms[bi] * Mat4::scale(computeBoneScale(a, static_cast<size_t>(bi)));
                    };
                    const bool isLocked = (a.id == settings.lockedAgentId);
                    const float hBoost = isLocked ? 1.24f : 1.06f;
                    const Vec3 hatCol{
                        std::min(1.22f, a.shirtColor.x * hBoost),
                        std::min(1.22f, a.shirtColor.y * hBoost),
                        std::min(1.22f, a.shirtColor.z * hBoost)
                    };
                    const Mat4 mHead = boneMat(kBoneHead);
                    const Mat4 mChest = boneMat(kBoneChest);
                    const Mat4 mSpine = boneMat(kBoneSpine);
                    const Mat4 mPelvis = boneMat(kBonePelvis);
                    drawRange(santaHatCone_, mHead, hatCol, 0.85f, 0.0f, 0.07f);
                    drawRange(santaHeadFur_, mHead, furCol, 0.92f, 0.0f, 0.14f);
                    drawRange(santaChestFur_, mChest, furCol, 0.92f, 0.0f, 0.14f);
                    drawRange(santaPlacketSpine_, mSpine, furCol, 0.92f, 0.0f, 0.12f);
                    drawRange(santaBelt_, mSpine, beltCol, 0.28f, 0.15f, 0.0f);
                    drawRange(santaBuckle_, mSpine, goldCol, 0.16f, 0.92f, 0.0f);
                    drawRange(santaHem_, mPelvis, furCol, 0.92f, 0.0f, 0.14f);
                    drawRange(santaCuffR_, boneMat(kBoneRForearm), furCol, 0.92f, 0.0f, 0.14f);
                    drawRange(santaCuffL_, boneMat(kBoneLForearm), furCol, 0.92f, 0.0f, 0.14f);
                    drawRange(santaBootCuffR_, boneMat(kBoneRShin), furCol, 0.92f, 0.0f, 0.14f);
                    drawRange(santaBootCuffL_, boneMat(kBoneLShin), furCol, 0.92f, 0.0f, 0.14f);
                }
            }

            // 11 perimeter evergreen pine trees (batched to 3 static draws at steady state, 33 -> 3!)
            struct TreeDef { float x, z, s, yaw; };
            static constexpr TreeDef kTrees[] = {
                { 0.0f, -7.2f, 1.38f, 0.00f}, // Tall hero centerpiece tree!
                {-3.8f, -6.4f, 1.05f, 0.70f},
                { 3.9f, -6.2f, 1.00f, 1.30f},
                {-6.8f, -3.5f, 0.94f, 2.10f},
                { 6.9f, -3.2f, 1.12f, 0.45f},
                {-7.9f,  1.2f, 0.88f, 1.80f},
                { 8.0f,  1.4f, 0.92f, 2.65f},
                {-6.4f,  5.6f, 0.86f, 0.95f},
                { 6.6f,  5.8f, 0.95f, 1.55f},
                {-2.8f,  8.6f, 0.84f, 2.30f},
                { 3.2f,  8.8f, 0.88f, 0.25f},
            };
            const float floorY = snap.earthquakeVisualOffset;
            const float simT = static_cast<float>(snap.simTimeSeconds);
            static constexpr Vec3 kBulbCols[4] = {
                {1.00f, 0.18f, 0.20f}, // Ruby
                {1.00f, 0.78f, 0.18f}, // Warm gold
                {0.22f, 0.82f, 1.00f}, // Icy cyan
                {0.28f, 1.00f, 0.46f}, // Emerald
            };
            if (xb >= 0.99f) {
                const Mat4 floorMat = Mat4::translation({0.0f, floorY, 0.0f});
                drawRange(allTreesTrunk_,   floorMat, {0.16f, 0.09f, 0.05f},  0.92f, 0.0f, 0.0f);
                drawRange(allTreesFoliage_, floorMat, {0.055f, 0.21f, 0.095f}, 0.82f, 0.0f, 0.08f);
                drawRange(allTreesSnow_,    floorMat, {0.84f, 0.89f, 0.96f},  0.86f, 0.0f, 0.12f);
                for (int bi = 0; bi < 8; ++bi) {
                    const Vec3& bc = kBulbCols[bi & 3];
                    const float phase = static_cast<float>((bi & 3) * 1.57f + ((bi >> 2) ? 3.14f : 0.0f));
                    const float tw = 0.65f + 0.35f * std::sin(simT * 3.1f + phase);
                    drawRange(bulbBatches_[bi], floorMat, {bc.x * tw, bc.y * tw, bc.z * tw}, 0.2f, 0.0f, -2.5f);
                }
            } else {
                for (const auto& tr : kTrees) {
                    const float sc = tr.s * xb;
                    const Mat4 tMat = Mat4::fromTRS({tr.x, floorY, tr.z}, Quat::fromAxisAngle({0, 1, 0}, tr.yaw), {sc, sc, sc});
                    drawRange(treeTrunk_, tMat, {0.16f, 0.09f, 0.05f}, 0.92f, 0.0f, 0.0f);
                    drawRange(treeFoliage_, tMat, {0.055f, 0.21f, 0.095f}, 0.82f, 0.0f, 0.08f);
                    drawRange(treeSnow_, tMat, {0.84f, 0.89f, 0.96f}, 0.86f, 0.0f, 0.12f);
                }
            }
            for (const auto& tr : kTrees) {
                const float sc = tr.s * xb;
                const Mat4 sMat = Mat4::fromTRS({tr.x, floorY + 3.60f * sc, tr.z},
                                                Quat::fromAxisAngle({0, 1, 0}, tr.yaw + simT * 0.45f), {sc, sc, sc});
                const float starGlow = (0.85f + 0.17f * std::sin(simT * 2.5f + tr.x)) * xb;
                drawRange(starTop_, sMat, {1.0f * starGlow, 0.82f * starGlow, 0.26f * starGlow}, 0.20f, 0.8f, -3.2f);
            }

            // Falling tumbling bokeh snowflakes (precomputed seeds, 1 single draw call wrapped around cameraTarget!)
            const Vec3 tgt = input.State().cameraTarget;
            const Vec3 fwd = (tgt - camPos).normalized({0, 0, -1});
            const Vec3 right = fwd.cross({0, 1, 0}).normalized({1, 0, 0});
            const Vec3 up = right.cross(fwd).normalized({0, 1, 0});
            auto wrapPos = [](float v, float center, float span) -> float {
                float d = std::fmod(v - center + span * 0.5f, span);
                if (d < 0.0f) d += span;
                return center - span * 0.5f + d;
            };
            for (uint32_t i = 0; i < kSnowCount; ++i) {
                const SnowSeed& sd = snowSeeds_[i];
                const float sx = wrapPos(sd.rx + std::sin(simT * 0.7f + sd.phase) * 0.45f, tgt.x, 14.0f);
                const float sz = wrapPos(sd.rz + std::cos(simT * 0.6f + sd.phase * 1.3f) * 0.45f, tgt.z, 14.0f);
                double wy = std::fmod(static_cast<double>(sd.ry) - snap.simTimeSeconds * static_cast<double>(sd.spd), 7.0);
                if (wy < 0.0) wy += 7.0;
                const float sy = 0.15f + static_cast<float>(wy);
                const float szFlake = sd.sz * xb;
                const float spin = simT * sd.spinRate + sd.phase;
                const float cs = std::cos(spin), sn = std::sin(spin);
                const Vec3 u = right * (cs * szFlake) + up * (sn * szFlake);
                const Vec3 v = -right * (sn * szFlake) + up * (cs * szFlake);
                const Vec3 c{sx, sy, sz};
                const Vec3 p0 = c - u - v, p1 = c + u - v, p2 = c + u + v, p3 = c - u + v;
                const uint32_t o = i * 6;
                snowVerts_[o+0] = {{p0.x,p0.y,p0.z}, {0,1,0}};
                snowVerts_[o+1] = {{p1.x,p1.y,p1.z}, {0,1,0}};
                snowVerts_[o+2] = {{p2.x,p2.y,p2.z}, {0,1,0}};
                snowVerts_[o+3] = {{p0.x,p0.y,p0.z}, {0,1,0}};
                snowVerts_[o+4] = {{p2.x,p2.y,p2.z}, {0,1,0}};
                snowVerts_[o+5] = {{p3.x,p3.y,p3.z}, {0,1,0}};
            }
            std::memcpy(snowVB_.mapped, snowVerts_.data(), kSnowVerts * sizeof(MeshVertex));
            PbrPush spc{Mat4::identity(), {0.90f * xb, 0.94f * xb, 1.0f * xb, 0.2f}, {0.0f, -1.0f, 0.0f, -1.45f}};
            vkCmdPushConstants(cmd, pbrPL_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(spc), &spc);
            vkCmdBindVertexBuffers(cmd, 0, 1, &snowVB_.buffer, &zeroOff);
            vkCmdDraw(cmd, kSnowVerts, 1, 0, 0);
        }

        // New Year (NWYR) Mode: Kimono + Haori + Torii + Kadomatsu + Glowing Lanterns + Hatsuhinode + Gold/Sakura Petals!
        if (nb > 0.02f && nwyrVB_.buffer && nwyrIB_.buffer) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pbrPipe_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pbrPL_, 0, 1, &sceneDS_, 0, nullptr);
            vkCmdBindVertexBuffers(cmd, 0, 1, &nwyrVB_.buffer, &zeroOff);
            vkCmdBindIndexBuffer(cmd, nwyrIB_.buffer, 0, VK_INDEX_TYPE_UINT32);
            auto drawN = [&](const MeshRange& r, const Mat4& model, const Vec3& col, float rough, float metal, float sss) {
                PbrPush pc{model, {col.x, col.y, col.z, rough}, {metal, -1.0f, 0.0f, sss}};
                vkCmdPushConstants(cmd, pbrPL_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
                vkCmdDrawIndexed(cmd, r.indexCount, 1, r.firstIndex, 0, 0);
            };
            const Vec3 haoriCol{0.085f, 0.105f, 0.165f};
            const Vec3 whiteCol{0.94f, 0.93f, 0.90f};
            const Vec3 goldCol{0.92f, 0.70f, 0.24f};
            const Vec3 obiCol{0.58f, 0.15f, 0.12f};
            const Vec3 vermCol{0.82f, 0.18f, 0.11f};
            if (nb > 0.15f && settings.xrayBlend < 0.55f) {
                for (size_t ai = 0; ai < snap.agents.size() && (ai + 1) * kBoneCount <= kMaxMuscles; ++ai) {
                    const auto& a = snap.agents[ai];
                    if (a.boneTransforms.size() < kBoneCount) continue;
                    const auto boneMat = [&](int bi) -> Mat4 {
                        return a.boneTransforms[bi] * Mat4::scale(computeBoneScale(a, static_cast<size_t>(bi)));
                    };
                    const Vec3 kimCol{a.shirtColor.x * 0.72f, a.shirtColor.y * 0.72f, a.shirtColor.z * 0.72f};
                    const Vec3 kimLo{a.shirtColor.x * 0.58f, a.shirtColor.y * 0.58f, a.shirtColor.z * 0.58f};
                    const Mat4 mPel = boneMat(kBonePelvis);
                    const Mat4 mSpi = boneMat(kBoneSpine);
                    const Mat4 mCh = boneMat(kBoneChest);
                    drawN(nwyrHaneri_, mCh, whiteCol, 0.72f, 0.0f, 0.05f);
                    drawN(nwyrKimonoCollarR_, mCh, kimCol, 0.68f, 0.0f, 0.04f);
                    drawN(nwyrKimonoCollarL_, mCh, kimCol, 0.68f, 0.0f, 0.04f);
                    drawN(nwyrKimonoChest_, mCh, kimCol, 0.68f, 0.0f, 0.04f);
                    drawN(nwyrKimonoSpine_, mSpi, kimCol, 0.68f, 0.0f, 0.04f);
                    drawN(nwyrKimonoPelvis_, mPel, kimCol, 0.68f, 0.0f, 0.04f);
                    drawN(nwyrHaoriChest_, mCh, haoriCol, 0.60f, 0.08f, 0.03f);
                    drawN(nwyrHaoriSpine_, mSpi, haoriCol, 0.60f, 0.08f, 0.03f);
                    drawN(nwyrHaoriPelvis_, mPel, haoriCol, 0.60f, 0.08f, 0.03f);
                    drawN(nwyrHaoriTrim_, mCh, goldCol, 0.28f, 0.85f, 0.0f);
                    drawN(nwyrHaoriTrimS_, mSpi, goldCol, 0.28f, 0.85f, 0.0f);
                    drawN(nwyrHaoriTrimP_, mPel, goldCol, 0.28f, 0.85f, 0.0f);
                    drawN(nwyrHaoriHimo_, mCh, {0.95f, 0.86f, 0.56f}, 0.42f, 0.25f, 0.0f);
                    drawN(nwyrObi_, mSpi, obiCol, 0.55f, 0.12f, 0.02f);
                    drawN(nwyrObiGold_, mSpi, goldCol, 0.25f, 0.85f, 0.0f);
                    drawN(nwyrSleeveR_, boneMat(kBoneRUpperArm), haoriCol, 0.62f, 0.06f, 0.02f);
                    drawN(nwyrSleeveL_, boneMat(kBoneLUpperArm), haoriCol, 0.62f, 0.06f, 0.02f);
                    drawN(nwyrThighR_, boneMat(kBoneRThigh), kimLo, 0.68f, 0.04f, 0.02f);
                    drawN(nwyrThighL_, boneMat(kBoneLThigh), kimLo, 0.68f, 0.04f, 0.02f);
                    drawN(nwyrShinR_, boneMat(kBoneRShin), kimLo, 0.68f, 0.04f, 0.02f);
                    drawN(nwyrShinL_, boneMat(kBoneLShin), kimLo, 0.68f, 0.04f, 0.02f);
                    drawN(nwyrTabiR_, boneMat(kBoneRFoot), whiteCol, 0.80f, 0.0f, 0.04f);
                    drawN(nwyrTabiL_, boneMat(kBoneLFoot), whiteCol, 0.80f, 0.0f, 0.04f);
                    drawN(nwyrZoriR_, boneMat(kBoneRFoot), vermCol, 0.55f, 0.0f, 0.02f);
                    drawN(nwyrZoriL_, boneMat(kBoneLFoot), vermCol, 0.55f, 0.0f, 0.02f);
                }
            }
            const float floorY = snap.earthquakeVisualOffset;
            const float simT = static_cast<float>(snap.simTimeSeconds);
            const Mat4 sMat = Mat4::fromTRS({0.0f, floorY, 0.0f}, Quat::identity(), {1.0f, nb, 1.0f});
            drawN(nwyrToriiRed_, sMat, vermCol, 0.34f, 0.12f, 0.0f);
            drawN(nwyrToriiDark_, sMat, {0.14f, 0.14f, 0.16f}, 0.58f, 0.18f, 0.0f);
            drawN(nwyrToriiGold_, sMat, goldCol, 0.24f, 0.88f, 0.0f);
            drawN(nwyrToriiWhite_, sMat, whiteCol, 0.88f, 0.0f, 0.06f);
            drawN(nwyrKadoStraw_, sMat, {0.68f, 0.54f, 0.30f}, 0.90f, 0.0f, 0.0f);
            drawN(nwyrKadoRope_, sMat, {0.20f, 0.14f, 0.09f}, 0.92f, 0.0f, 0.0f);
            drawN(nwyrKadoBamboo_, sMat, {0.16f, 0.52f, 0.20f}, 0.42f, 0.0f, 0.08f);
            drawN(nwyrKadoPine_, sMat, {0.06f, 0.24f, 0.10f}, 0.82f, 0.0f, 0.06f);
            drawN(nwyrKadoPlumRed_, sMat, {0.92f, 0.26f, 0.30f}, 0.45f, 0.0f, 0.12f);
            drawN(nwyrKadoPlumWht_, sMat, {0.96f, 0.90f, 0.88f}, 0.45f, 0.0f, 0.12f);
            drawN(nwyrLanternWood_, sMat, {0.14f, 0.10f, 0.08f}, 0.84f, 0.0f, 0.0f);
            const float lGlow = (0.90f + 0.10f * std::sin(simT * 2.3f)) * nb;
            drawN(nwyrLanternGlow_, sMat, {1.15f * lGlow, 0.56f * lGlow, 0.22f * lGlow}, 0.2f, 0.0f, -2.5f);

            // Distant glowing Hatsuhinode (First Sunrise) disk right behind Torii gate!
            vkCmdBindVertexBuffers(cmd, 0, 1, &sphereVB_.buffer, &zeroOff);
            vkCmdBindIndexBuffer(cmd, sphereIB_.buffer, 0, VK_INDEX_TYPE_UINT16);
            const Mat4 sunMat = Mat4::fromTRS({0.0f, floorY + 2.15f * nb, -18.5f}, Quat::identity(), {1.80f * nb, 1.80f * nb, 0.5f * nb});
            PbrPush sunPC{sunMat, {1.45f * nb, 0.68f * nb, 0.26f * nb, 0.2f}, {0.0f, -1.0f, 0.0f, -2.8f}};
            vkCmdPushConstants(cmd, pbrPL_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(sunPC), &sunPC);
            vkCmdDrawIndexed(cmd, sphereIndexCount_, 1, 0, 0, 0);

            // Drifting gold-leaf, sakura/plum petals, vermilion & white confetti (4 color slices from single VB!)
            const Vec3 tgt = input.State().cameraTarget;
            const Vec3 fwd = (tgt - camPos).normalized({0, 0, -1});
            const Vec3 right = fwd.cross({0, 1, 0}).normalized({1, 0, 0});
            const Vec3 up = right.cross(fwd).normalized({0, 1, 0});
            auto wrapPos = [](float v, float center, float span) -> float {
                float d = std::fmod(v - center + span * 0.5f, span);
                if (d < 0.0f) d += span;
                return center - span * 0.5f + d;
            };
            for (uint32_t i = 0; i < kSnowCount; ++i) {
                const SnowSeed& sd = snowSeeds_[i];
                const float sx = wrapPos(sd.rx + std::sin(simT * 0.85f + sd.phase) * 0.65f, tgt.x, 14.0f);
                const float sz = wrapPos(sd.rz + std::cos(simT * 0.72f + sd.phase * 1.4f) * 0.55f, tgt.z, 14.0f);
                double wy = std::fmod(static_cast<double>(sd.ry) - snap.simTimeSeconds * static_cast<double>(sd.spd * 0.82f), 7.0);
                if (wy < 0.0) wy += 7.0;
                const float sy = 0.15f + static_cast<float>(wy);
                const float szFlake = sd.sz * 1.25f * nb;
                const float spin = simT * sd.spinRate * 1.4f + sd.phase;
                const float cs = std::cos(spin), sn = std::sin(spin);
                const Vec3 u = right * (cs * szFlake) + up * (sn * szFlake);
                const Vec3 v = -right * (sn * szFlake * 0.65f) + up * (cs * szFlake * 0.65f);
                const Vec3 c{sx, sy, sz};
                const Vec3 p0 = c - u - v, p1 = c + u - v, p2 = c + u + v, p3 = c - u + v;
                const uint32_t o = i * 6;
                snowVerts_[o+0] = {{p0.x,p0.y,p0.z}, {0,1,0}};
                snowVerts_[o+1] = {{p1.x,p1.y,p1.z}, {0,1,0}};
                snowVerts_[o+2] = {{p2.x,p2.y,p2.z}, {0,1,0}};
                snowVerts_[o+3] = {{p0.x,p0.y,p0.z}, {0,1,0}};
                snowVerts_[o+4] = {{p2.x,p2.y,p2.z}, {0,1,0}};
                snowVerts_[o+5] = {{p3.x,p3.y,p3.z}, {0,1,0}};
            }
            std::memcpy(snowVB_.mapped, snowVerts_.data(), kSnowVerts * sizeof(MeshVertex));
            vkCmdBindVertexBuffers(cmd, 0, 1, &snowVB_.buffer, &zeroOff);
            static constexpr Vec3 kNwyrCols[4] = {
                {1.55f, 1.20f, 0.34f},
                {1.10f, 0.60f, 0.72f},
                {1.20f, 0.25f, 0.20f},
                {1.00f, 0.96f, 0.90f},
            };
            const uint32_t qVerts = (kSnowCount / 4) * 6;
            for (uint32_t bi = 0; bi < 4; ++bi) {
                const Vec3& kc = kNwyrCols[bi];
                PbrPush ppc{Mat4::identity(), {kc.x * nb, kc.y * nb, kc.z * nb, 0.2f}, {0.0f, -1.0f, 0.0f, -1.55f}};
                vkCmdPushConstants(cmd, pbrPL_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(ppc), &ppc);
                vkCmdDraw(cmd, qVerts, 1, bi * qVerts, 0);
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
        const float sxb = clampf(settings.xmasBlend, 0.0f, 1.0f);
        const float snb = clampf(settings.nwyrBlend, 0.0f, 1.0f);
        float sr = lerpf(0.045f, 0.024f, sxb), sg = lerpf(0.06f, 0.044f, sxb), sb = lerpf(0.09f, 0.105f, sxb);
        sr = lerpf(sr, 0.34f, snb); sg = lerpf(sg, 0.19f, snb); sb = lerpf(sb, 0.16f, snb);
        swClr.color = {{sr, sg, sb, 1.0f}};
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
        ost.locoMode = settings.locoMode;
        ost.xrayOn = settings.xrayTargetOn;
        ost.xmasOn = settings.xmasOn;
        ost.nwyrOn = settings.nwyrOn;
        ost.iceOn = settings.iceOn;
        ost.tiltOn = settings.tiltOn;
        ost.slowMoOn = settings.slowMoHeld;
        overlay_.BuildAndDraw(cmd, input, ost);
        vkCmdEndRenderPass(cmd);
    }

    ctx.EndFrame(imgIdx);
}

} // namespace hpd
