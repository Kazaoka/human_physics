// Pure zero-dependency WebGL2 (GLSL ES 3.00) renderer porting PHYSHUMAN v2.14.5 VulkanRenderer.cpp.
// Supports GPU LBS skinning, MPFB2+FaceCapture#3+Hirano-hair PBR/Normal/ORM/SSS, 6-archetype AIST scaling,
// 2048x2048 4-tap PCF shadows, X-Ray muscle torque glow + COM/support lines, ICE, XMAS Santa outfit/trees/
// bulbs/stars/260 snowflakes, thrown balls, particles, 1/4-res Bloom + DoF + ACES Filmic. ZERO camera shake.

import {
    clamp, lerp, v3Add, v3Sub, v3Scale, v3Cross, v3Normalize,
    m4Identity, m4Translation, m4Scale, m4Mul, m4FromTRS, quatFromAxisAngle, mat4ToQuat,
    m4Ortho, m4LookAt, m4TransformPoint, m4TransformVec4, m4Invert,
} from './math.js';

const PI = Math.PI;
const kBoneCount = 16;
const kShadowSize = 2048;
const kMaxParticles = 2048;
const kMaxLineVerts = 8192;
const kSnowCount = 260;
const kSnowVerts = kSnowCount * 6;

// Bone indices matching SimulationBridge.h
const kBonePelvis    = 0;
const kBoneSpine     = 1;
const kBoneChest     = 2;
const kBoneHead      = 3;
const kBoneRUpperArm = 4;
const kBoneRForearm  = 5;
const kBoneRHand     = 6;
const kBoneLUpperArm = 7;
const kBoneLForearm  = 8;
const kBoneLHand     = 9;
const kBoneRThigh    = 10;
const kBoneRShin     = 11;
const kBoneRFoot     = 12;
const kBoneLThigh    = 13;
const kBoneLShin     = 14;
const kBoneLFoot     = 15;

// Exact 6-archetype per-bone AIST anthropometric shapes from VulkanRenderer.cpp:1373-1386
const kShapes = [
    { headIso: 1.00, chestX: 1.00, chestZ: 1.00, waistX: 0.98, waistZ: 0.98, pelvisX: 1.00, pelvisZ: 1.00, armXZ: 0.99, legXZ: 1.00, extXZ: 1.00 }, // Standard
    { headIso: 1.01, chestX: 0.92, chestZ: 0.89, waistX: 0.84, waistZ: 0.85, pelvisX: 0.88, pelvisZ: 0.87, armXZ: 0.86, legXZ: 0.87, extXZ: 0.93 }, // TallLean
    { headIso: 0.94, chestX: 0.85, chestZ: 0.86, waistX: 0.82, waistZ: 0.83, pelvisX: 0.91, pelvisZ: 0.90, armXZ: 0.84, legXZ: 0.88, extXZ: 0.88 }, // Petite
    { headIso: 1.01, chestX: 1.10, chestZ: 1.08, waistX: 0.96, waistZ: 0.96, pelvisX: 1.02, pelvisZ: 1.01, armXZ: 1.08, legXZ: 1.06, extXZ: 1.03 }, // Athletic
    { headIso: 0.98, chestX: 1.16, chestZ: 1.16, waistX: 1.14, waistZ: 1.16, pelvisX: 1.15, pelvisZ: 1.15, armXZ: 1.14, legXZ: 1.15, extXZ: 1.02 }, // Stocky
    { headIso: 1.04, chestX: 1.16, chestZ: 1.15, waistX: 1.07, waistZ: 1.08, pelvisX: 1.11, pelvisZ: 1.10, armXZ: 1.14, legXZ: 1.13, extXZ: 1.08 }, // TallBroad
];

const kTreesInit = [
    { x:  0.0, z: -7.2, s: 1.38, yaw: 0.00 },
    { x: -3.8, z: -6.4, s: 1.05, yaw: 0.70 },
    { x:  3.9, z: -6.2, s: 1.00, yaw: 1.30 },
    { x: -6.8, z: -3.5, s: 0.94, yaw: 2.10 },
    { x:  6.9, z: -3.2, s: 1.12, yaw: 0.45 },
    { x: -7.9, z:  1.2, s: 0.88, yaw: 1.80 },
    { x:  8.0, z:  1.4, s: 0.92, yaw: 2.65 },
    { x: -6.4, z:  5.6, s: 0.86, yaw: 0.95 },
    { x:  6.6, z:  5.8, s: 0.95, yaw: 1.55 },
    { x: -2.8, z:  8.6, s: 0.84, yaw: 2.30 },
    { x:  3.2, z:  8.8, s: 0.88, yaw: 0.25 },
];

const kBulbCols = [
    [1.00, 0.18, 0.20], // Ruby
    [1.00, 0.78, 0.18], // Warm gold
    [0.22, 0.82, 1.00], // Icy cyan
    [0.28, 1.00, 0.46], // Emerald
];

// -----------------------------------------------------------------------------
// GLSL ES 3.00 Shaders
// -----------------------------------------------------------------------------

const SHADOW_SKIN_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 inPos;
layout(location = 3) in uvec4 inJoints;
layout(location = 4) in vec4 inWeights;
uniform mat4 uLightVP;
uniform vec4 uBoneQR[16];
uniform vec4 uBoneQD[16];
uniform vec3 uBoneScale[16];
uniform vec3 uBindPos[16];
vec3 quatRot(vec4 q, vec3 v) {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}
void main() {
    vec4 q0 = uBoneQR[inJoints.x];
    vec4 qr = q0 * inWeights.x;
    vec4 qd = uBoneQD[inJoints.x] * inWeights.x;
    float s1 = (dot(q0, uBoneQR[inJoints.y]) < 0.0) ? -1.0 : 1.0;
    float s2 = (dot(q0, uBoneQR[inJoints.z]) < 0.0) ? -1.0 : 1.0;
    float s3 = (dot(q0, uBoneQR[inJoints.w]) < 0.0) ? -1.0 : 1.0;
    qr += uBoneQR[inJoints.y] * (inWeights.y * s1) + uBoneQR[inJoints.z] * (inWeights.z * s2) + uBoneQR[inJoints.w] * (inWeights.w * s3);
    qd += uBoneQD[inJoints.y] * (inWeights.y * s1) + uBoneQD[inJoints.z] * (inWeights.z * s2) + uBoneQD[inJoints.w] * (inWeights.w * s3);
    float invL = inversesqrt(max(dot(qr, qr), 1e-10));
    qr *= invL; qd *= invL;
    vec3 t = 2.0 * (qr.w * qd.xyz - qd.w * qr.xyz + cross(qr.xyz, qd.xyz));
    vec3 pScaled =
        (uBindPos[inJoints.x] + uBoneScale[inJoints.x] * (inPos - uBindPos[inJoints.x])) * inWeights.x +
        (uBindPos[inJoints.y] + uBoneScale[inJoints.y] * (inPos - uBindPos[inJoints.y])) * inWeights.y +
        (uBindPos[inJoints.z] + uBoneScale[inJoints.z] * (inPos - uBindPos[inJoints.z])) * inWeights.z +
        (uBindPos[inJoints.w] + uBoneScale[inJoints.w] * (inPos - uBindPos[inJoints.w])) * inWeights.w;
    vec3 worldPos = quatRot(qr, pScaled) + t;
    gl_Position = uLightVP * vec4(worldPos, 1.0);
}`;

const SHADOW_STATIC_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 inPos;
uniform mat4 uLightVP;
uniform mat4 uModel;
void main() {
    gl_Position = uLightVP * (uModel * vec4(inPos, 1.0));
}`;

const SHADOW_FS = `#version 300 es
precision highp float;
void main() {}`;

const PBR_SKIN_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inColorRough;
layout(location = 3) in uvec4 inJoints;
layout(location = 4) in vec4 inWeights;
layout(location = 5) in float inSSS;
layout(location = 6) in vec2 inUV;

uniform mat4 uViewProj;
uniform mat4 uLightVP;
uniform vec4 uBoneQR[16];
uniform vec4 uBoneQD[16];
uniform vec3 uBoneScale[16];
uniform vec3 uBindPos[16];
uniform float uMuscles[16];
uniform vec3 uShirtTint;

out vec3 vWorldPos;
out vec3 vNormal;
out vec4 vShadowCoord;
out float vMuscleAct;
out vec4 vColorRough;
out float vSSS;
out vec2 vUV;

vec3 quatRot(vec4 q, vec3 v) {
    return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

void main() {
    // Dual-Quaternion Skinning (zero elbow/shoulder/wrist candy-wrapper collapse!)
    // + exact non-uniform inverse-scale normal transform for all 6 AIST archetypes!
    vec4 q0 = uBoneQR[inJoints.x];
    vec4 qr = q0 * inWeights.x;
    vec4 qd = uBoneQD[inJoints.x] * inWeights.x;
    float s1 = (dot(q0, uBoneQR[inJoints.y]) < 0.0) ? -1.0 : 1.0;
    float s2 = (dot(q0, uBoneQR[inJoints.z]) < 0.0) ? -1.0 : 1.0;
    float s3 = (dot(q0, uBoneQR[inJoints.w]) < 0.0) ? -1.0 : 1.0;
    qr += uBoneQR[inJoints.y] * (inWeights.y * s1) + uBoneQR[inJoints.z] * (inWeights.z * s2) + uBoneQR[inJoints.w] * (inWeights.w * s3);
    qd += uBoneQD[inJoints.y] * (inWeights.y * s1) + uBoneQD[inJoints.z] * (inWeights.z * s2) + uBoneQD[inJoints.w] * (inWeights.w * s3);
    float invL = inversesqrt(max(dot(qr, qr), 1e-10));
    qr *= invL; qd *= invL;
    vec3 t = 2.0 * (qr.w * qd.xyz - qd.w * qr.xyz + cross(qr.xyz, qd.xyz));

    vec3 pScaled =
        (uBindPos[inJoints.x] + uBoneScale[inJoints.x] * (inPos - uBindPos[inJoints.x])) * inWeights.x +
        (uBindPos[inJoints.y] + uBoneScale[inJoints.y] * (inPos - uBindPos[inJoints.y])) * inWeights.y +
        (uBindPos[inJoints.z] + uBoneScale[inJoints.z] * (inPos - uBindPos[inJoints.z])) * inWeights.z +
        (uBindPos[inJoints.w] + uBoneScale[inJoints.w] * (inPos - uBindPos[inJoints.w])) * inWeights.w;
    vec3 nScaled =
        (inNormal / max(uBoneScale[inJoints.x], vec3(0.05))) * inWeights.x +
        (inNormal / max(uBoneScale[inJoints.y], vec3(0.05))) * inWeights.y +
        (inNormal / max(uBoneScale[inJoints.z], vec3(0.05))) * inWeights.z +
        (inNormal / max(uBoneScale[inJoints.w], vec3(0.05))) * inWeights.w;

    vec3 worldPos = quatRot(qr, pScaled) + t;
    vec3 worldN = normalize(quatRot(qr, normalize(nScaled)));
    vWorldPos = worldPos;
    vNormal = worldN;
    vShadowCoord = uLightVP * vec4(worldPos + worldN * 0.008, 1.0);
    vMuscleAct =
        uMuscles[inJoints.x] * inWeights.x +
        uMuscles[inJoints.y] * inWeights.y +
        uMuscles[inJoints.z] * inWeights.z +
        uMuscles[inJoints.w] * inWeights.w;
    float isShirt = (inSSS < -0.5) ? 1.0 : 0.0;
    vec3 col = mix(inColorRough.rgb, inColorRough.rgb * uShirtTint, isShirt);
    vColorRough = vec4(col, inColorRough.a);
    vSSS = max(inSSS, 0.0);
    vUV = inUV;
    gl_Position = uViewProj * vec4(worldPos, 1.0);
}`;

const PBR_SKIN_FS = `#version 300 es
precision highp float;
in vec3 vWorldPos;
in vec3 vNormal;
in vec4 vShadowCoord;
in float vMuscleAct;
in vec4 vColorRough;
in float vSSS;
in vec2 vUV;

uniform vec4 uCamPosXray;
uniform vec4 uLightDirIce;
uniform vec4 uXmasParams;
uniform sampler2D uShadowMap;
uniform sampler2D uAlbedoAtlas;
uniform sampler2D uNormalAtlas;
uniform sampler2D uOrmAtlas;

out vec4 outColor;

const float PI = 3.14159265359;

vec3 muscleGradient(float a) {
    float t = clamp(a, 0.0, 1.0);
    vec3 lo = vec3(0.08, 0.45, 1.0);
    vec3 mid = vec3(0.10, 0.98, 0.45);
    vec3 hi = vec3(1.0, 0.22, 0.08);
    return (t < 0.5) ? mix(lo, mid, t * 2.0) : mix(mid, hi, (t - 0.5) * 2.0);
}

float distributionGGX(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float denom = (NdotH * NdotH * (a2 - 1.0) + 1.0);
    return a2 / max(PI * denom * denom, 1e-4);
}

float geometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-4);
}

// 9-tap rotated Vogel-disk PCF soft shadow (silky edges, zero acne!)
float calcShadow(vec4 sc, float ndl) {
    vec3 proj = sc.xyz / max(sc.w, 1e-5);
    vec3 uvd = proj * 0.5 + 0.5;
    if (uvd.x < 0.0 || uvd.x > 1.0 || uvd.y < 0.0 || uvd.y > 1.0 || uvd.z < 0.0 || uvd.z > 1.0) {
        return 1.0;
    }
    float bias = max(0.0018 * (1.0 - ndl), 0.0005);
    float d = uvd.z - bias;
    float ang = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) * 6.2831853;
    float ca = cos(ang), sa = sin(ang);
    mat2 rot = mat2(ca, -sa, sa, ca);
    float rad = 1.65 / ${kShadowSize}.0;
    const vec2 disk[9] = vec2[9](
        vec2( 0.000,  0.000),
        vec2( 0.354,  0.000),
        vec2(-0.369,  0.340),
        vec2( 0.056, -0.574),
        vec2( 0.562,  0.409),
        vec2(-0.752, -0.172),
        vec2( 0.440, -0.715),
        vec2(-0.285,  0.846),
        vec2( 0.892,  0.360)
    );
    float s = 0.0;
    for (int i = 0; i < 9; ++i) {
        s += (d <= texture(uShadowMap, uvd.xy + (rot * disk[i]) * rad).r) ? 1.0 : 0.0;
    }
    return s * (1.0 / 9.0);
}

// Procedural HDR studio softbox dome reflection (warm key box + cool skylight + ground bounce)
vec3 sampleStudioEnv(vec3 R, float rough, float xmas, float nwyr) {
    float horizon = smoothstep(-0.25, 0.55, R.y);
    vec3 ground = mix(vec3(0.075, 0.082, 0.105), vec3(0.11, 0.13, 0.19), xmas);
    vec3 sky = mix(vec3(0.32, 0.40, 0.54), vec3(0.16, 0.24, 0.46), xmas);
    ground = mix(ground, vec3(0.18, 0.12, 0.10), nwyr);
    sky = mix(sky, vec3(0.46, 0.34, 0.38), nwyr);
    vec3 env = mix(ground, sky, horizon);
    // Warm overhead softbox key reflection
    vec3 keyBoxDir = normalize(vec3(0.45, 0.72, 0.42));
    float boxExp = mix(22.0, 2.5, rough * rough);
    float keyLobe = pow(max(dot(R, keyBoxDir), 0.0), boxExp);
    vec3 keyTint = mix(vec3(1.15, 1.06, 0.94), vec3(1.25, 0.95, 0.65), xmas);
    keyTint = mix(keyTint, vec3(1.42, 0.96, 0.56), nwyr);
    env += keyTint * keyLobe * (1.0 - 0.55 * rough);
    // Cool side fill softbox
    vec3 fillDir = normalize(vec3(-0.72, 0.42, 0.52));
    env += vec3(0.35, 0.48, 0.72) * pow(max(dot(R, fillDir), 0.0), mix(8.0, 2.0, rough)) * (1.0 - 0.4 * rough);
    return env;
}

vec3 perturbNormalAndTangent(vec3 N, vec3 worldPos, vec2 uv, vec3 mapN, out vec3 outB) {
    vec3 dp1 = dFdx(worldPos);
    vec3 dp2 = dFdy(worldPos);
    vec2 duv1 = dFdx(uv);
    vec2 duv2 = dFdy(uv);
    vec3 dp2perp = cross(dp2, N);
    vec3 dp1perp = cross(N, dp1);
    vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
    vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
    float max2 = max(dot(T, T), dot(B, B));
    if (max2 < 1e-10) {
        outB = normalize(cross(N, vec3(1.0, 0.0, 0.0)) + vec3(0.0, 1e-4, 0.0));
        return N;
    }
    float invmax = inversesqrt(max2);
    vec3 Tn = T * invmax;
    vec3 Bn = B * invmax;
    outB = normalize(Bn - N * dot(N, Bn));
    return normalize(mat3(Tn, Bn, N) * mapN);
}

// Kajiya-Kay anisotropic specular term
float kajiyaSpec(vec3 T, vec3 H, float power) {
    float tdoth = dot(T, H);
    float sinTH = sqrt(max(1.0 - tdoth * tdoth, 0.0));
    return pow(sinTH, power);
}

void main() {
    vec4 texSample = texture(uAlbedoAtlas, vUV);
    if (texSample.a < 0.35) discard;

    // Identify atlas material region (invariant to 1024 vs 2048!)
    bool isHair = (vUV.x >= 0.245 && vUV.x <= 0.505 && vUV.y >= 0.495);
    bool isSuit = (vUV.x >= 0.495 && vUV.y <= 0.505);

    vec3 Ng = normalize(vNormal);
    if (!gl_FrontFacing) Ng = -Ng;
    vec3 mapN = texture(uNormalAtlas, vUV).xyz * 2.0 - 1.0;
    mapN.y = -mapN.y;
    vec3 hairBitang;
    vec3 N = perturbNormalAndTangent(Ng, vWorldPos, vUV, mapN, hairBitang);

    vec3 V = normalize(uCamPosXray.xyz - vWorldPos);
    vec3 L = normalize(uLightDirIce.xyz);
    vec3 H = normalize(V + L);

    vec3 albedo = vColorRough.rgb * texSample.rgb;
    vec3 orm = texture(uOrmAtlas, vUV).rgb;
    float ao = clamp(orm.r, 0.18, 1.0);
    float roughness = clamp(orm.g, 0.05, 1.0);
    float metallic = clamp(orm.b, 0.0, 1.0);

    float NdotL = max(dot(N, L), 0.0);
    float NdotV = max(dot(N, V), 0.0);
    float shadow = calcShadow(vShadowCoord, max(dot(Ng, L), 0.0));
    float xmas = clamp(uXmasParams.x, 0.0, 1.0);
    float nwyr = clamp(uXmasParams.z, 0.0, 1.0);

    // 3-Point Studio Lights: warm key + cool fill + crisp separation back-rim!
    vec3 keyCol  = mix(vec3(2.82, 2.66, 2.42), vec3(2.95, 2.46, 1.98), xmas);
    keyCol = mix(keyCol, vec3(3.15, 2.55, 1.92), nwyr);
    vec3 fillDir = normalize(vec3(-0.72, 0.36, 0.58));
    vec3 fillCol = mix(vec3(0.46, 0.58, 0.80), vec3(0.36, 0.46, 0.78), xmas);
    fillCol = mix(fillCol, vec3(0.48, 0.46, 0.72), nwyr);
    vec3 rimDir  = normalize(vec3(-0.22, 0.56, -0.80));
    vec3 rimCol  = mix(vec3(0.75, 0.84, 1.02), vec3(0.65, 0.78, 1.12), xmas);
    rimCol = mix(rimCol, vec3(1.18, 0.78, 0.52), nwyr);

    vec3 color;
    if (isHair) {
        // Silky Kajiya-Kay dual-lobe anisotropic hair shading (ZERO plastic dome glare!)
        vec3 T = normalize(hairBitang);
        float shiftTex = (orm.g - 0.54) * 0.45;
        vec3 T1 = normalize(T + Ng * (-0.08 + shiftTex));
        vec3 T2 = normalize(T + Ng * ( 0.12 + shiftTex));
        float wrapL = max((dot(Ng, L) + 0.35) / 1.35, 0.0);
        float wrapFill = max((dot(Ng, fillDir) + 0.45) / 1.45, 0.0);
        vec3 diff = albedo * (keyCol * wrapL * (0.35 + 0.65 * shadow) + fillCol * wrapFill) / PI;
        float sp1 = kajiyaSpec(T1, H, 68.0) * 0.10;
        float sp2 = kajiyaSpec(T2, H, 26.0) * 0.14;
        vec3 specHair = (vec3(0.86, 0.80, 0.72) * sp1 + albedo * 1.8 * sp2) * keyCol * (0.25 + 0.75 * shadow) * max(dot(Ng, L) + 0.25, 0.0);
        // Subtle backlit hair halo rim
        vec3 Hrim = normalize(V + rimDir);
        float rimHair = pow(1.0 - NdotV, 2.8) * max(dot(Ng, rimDir) + 0.3, 0.0);
        vec3 envAmb = albedo * sampleStudioEnv(Ng, 0.78, xmas, nwyr) * 0.62 * ao;
        color = diff + specHair + envAmb + rimHair * rimCol * (0.12 + 0.16 * kajiyaSpec(T, Hrim, 28.0));
    } else {
        vec3 F0 = mix(vec3(0.04), albedo, metallic);
        float fh = 1.0 - max(dot(H, V), 0.0);
        float fh2 = fh * fh;
        vec3 F = F0 + (1.0 - F0) * (fh2 * fh2 * fh);
        float D = distributionGGX(N, H, roughness);
        float G = geometrySchlickGGX(NdotV, roughness) * geometrySchlickGGX(NdotL, roughness);
        vec3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-4);
        vec3 kD = (1.0 - F) * (1.0 - metallic);
        vec3 direct = (kD * albedo / PI + spec) * keyCol * NdotL * shadow;

        // Soft cool fill light
        float NdotFill = max(dot(N, fillDir), 0.0);
        vec3 fill = (kD * albedo / PI) * fillCol * NdotFill;

        // Warm subsurface scattering wrap for organic skin (ears/cheeks/nose glow naturally!)
        float wrap = max((dot(Ng, L) + 0.45) / 1.45, 0.0);
        vec3 sssCol = albedo * vec3(1.18, 0.44, 0.30) * wrap * vSSS * (0.35 + 0.65 * shadow);

        // Procedural HDR studio IBL + ambient
        vec3 skyAmb = mix(
            mix(vec3(0.10, 0.11, 0.14), vec3(0.26, 0.34, 0.48), 0.5 * N.y + 0.5),
            mix(vec3(0.12, 0.13, 0.20), vec3(0.28, 0.38, 0.62), 0.5 * N.y + 0.5),
            xmas
        );
        skyAmb = mix(
            skyAmb,
            mix(vec3(0.16, 0.12, 0.14), vec3(0.38, 0.32, 0.44), 0.5 * N.y + 0.5),
            nwyr
        );
        vec3 R = reflect(-V, N);
        vec3 envColor = sampleStudioEnv(R, roughness, xmas, nwyr);
        float fv = 1.0 - NdotV;
        float fv2 = fv * fv;
        vec3 F_ibl = F0 + (max(vec3(1.0 - roughness), F0) - F0) * (fv2 * fv2 * fv);
        float specOcclusion = clamp(pow(NdotV + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
        vec3 ambDiff = albedo * (1.0 - F_ibl) * (1.0 - metallic) * skyAmb * ao;
        vec3 ambSpec = envColor * F_ibl * (1.0 - 0.55 * roughness) * specOcclusion;

        // Charlie / velvet micro-fiber grazing sheen for cotton shirt & denim jeans!
        vec3 sheen = vec3(0.0);
        if (isSuit) {
            float shF = pow(fv, 3.2);
            sheen = mix(vec3(0.16), albedo * 0.55 + vec3(0.08), 0.55) * shF * 0.26 * (0.45 + 0.55 * shadow);
        }

        // Crisp subtle studio back-rim light separating shoulders & jaw
        float rimMask = (fv2 * fv) * smoothstep(-0.15, 0.65, dot(Ng, rimDir));
        float rimStr = isSuit ? 0.16 : 0.24 * (0.35 + 0.65 * (1.0 - roughness));
        color = ambDiff + ambSpec + direct + fill + sssCol + sheen + rimMask * rimCol * rimStr;
    }

    float xray = uCamPosXray.w;
    if (xray > 0.01) {
        vec3 glow = muscleGradient(vMuscleAct);
        float shell = 0.28 + 0.72 * pow(1.0 - NdotV, 1.8);
        vec3 xrayColor = glow * (0.45 + 2.4 * vMuscleAct) * shell;
        color = mix(color, mix(color * 0.22, xrayColor, 0.86), xray);
    }
    outColor = vec4(color, 1.0);
}`;

const PBR_XRAY_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;

uniform mat4 uViewProj;
uniform mat4 uLightVP;
uniform mat4 uModel;
uniform float uIsFloor;

out vec3 vWorldPos;
out vec3 vNormal;
out vec4 vShadowCoord;
out float vIsFloor;

void main() {
    vec4 worldPos = uModel * vec4(inPos, 1.0);
    vWorldPos = worldPos.xyz;
    vNormal = normalize(mat3(uModel) * inNormal);
    vShadowCoord = uLightVP * worldPos;
    vIsFloor = uIsFloor;
    gl_Position = uViewProj * worldPos;
}`;

const PBR_XRAY_FS = `#version 300 es
precision highp float;
in vec3 vWorldPos;
in vec3 vNormal;
in vec4 vShadowCoord;
in float vIsFloor;

uniform vec4 uCamPosXray;
uniform vec4 uLightDirIce;
uniform vec4 uXmasParams;
uniform vec4 uBaseColorRough;
uniform vec4 uParams; // x = metallic, y = unused, z = isFloor, w = sssAmount
uniform sampler2D uShadowMap;

out vec4 outColor;

const float PI = 3.14159265359;

float distributionGGX(vec3 N, vec3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float NdotH = max(dot(N, H), 0.0);
    float denom = (NdotH * NdotH * (a2 - 1.0) + 1.0);
    return a2 / max(PI * denom * denom, 1e-4);
}

float geometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-4);
}

// Matching 9-tap rotated Vogel-disk soft PCF on floor & props
float calcShadow(vec4 sc, float ndl) {
    vec3 proj = sc.xyz / max(sc.w, 1e-5);
    vec3 uvd = proj * 0.5 + 0.5;
    if (uvd.x < 0.0 || uvd.x > 1.0 || uvd.y < 0.0 || uvd.y > 1.0 || uvd.z < 0.0 || uvd.z > 1.0) {
        return 1.0;
    }
    float bias = max(0.0018 * (1.0 - ndl), 0.0005);
    float d = uvd.z - bias;
    float ang = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) * 6.2831853;
    float ca = cos(ang), sa = sin(ang);
    mat2 rot = mat2(ca, -sa, sa, ca);
    float rad = 1.85 / ${kShadowSize}.0;
    const vec2 disk[9] = vec2[9](
        vec2( 0.000,  0.000),
        vec2( 0.354,  0.000),
        vec2(-0.369,  0.340),
        vec2( 0.056, -0.574),
        vec2( 0.562,  0.409),
        vec2(-0.752, -0.172),
        vec2( 0.440, -0.715),
        vec2(-0.285,  0.846),
        vec2( 0.892,  0.360)
    );
    float s = 0.0;
    for (int i = 0; i < 9; ++i) {
        s += (d <= texture(uShadowMap, uvd.xy + (rot * disk[i]) * rad).r) ? 1.0 : 0.0;
    }
    return s * (1.0 / 9.0);
}

void main() {
    float sss = uParams.w;
    if (sss < -0.5) {
        outColor = vec4(uBaseColorRough.rgb * (-sss), 1.0);
        return;
    }

    vec3 N = normalize(vNormal);
    vec3 V = normalize(uCamPosXray.xyz - vWorldPos);
    vec3 L = normalize(uLightDirIce.xyz);
    vec3 H = normalize(V + L);

    vec3 albedo = uBaseColorRough.rgb;
    float roughness = clamp(uBaseColorRough.a, 0.05, 1.0);
    float metallic = clamp(uParams.x, 0.0, 1.0);
    float xmas = clamp(uXmasParams.x, 0.0, 1.0);
    float nwyr = clamp(uXmasParams.z, 0.0, 1.0);

    if (vIsFloor > 0.5) {
        float ice = uLightDirIce.w;
        vec2 g1 = abs(fract(vWorldPos.xz - 0.5) - 0.5) / max(fwidth(vWorldPos.xz), vec2(1e-4));
        float line1 = 1.0 - clamp(min(g1.x, g1.y), 0.0, 1.0);
        vec2 g5 = abs(fract(vWorldPos.xz * 0.2 - 0.5) - 0.5) / max(fwidth(vWorldPos.xz * 0.2), vec2(1e-4));
        float line5 = 1.0 - clamp(min(g5.x, g5.y), 0.0, 1.0);
        float noise = fract(sin(dot(floor(vWorldPos.xz * 12.0), vec2(12.9898, 78.233))) * 43758.5453);
        vec3 baseFloor = mix(vec3(0.11, 0.12, 0.15), vec3(0.28, 0.52, 0.72), ice);
        vec3 gridCol = mix(vec3(0.24, 0.30, 0.42), vec3(0.65, 0.90, 1.00), ice);
        float distFade = exp(-0.012 * dot(vWorldPos.xz, vWorldPos.xz));
        albedo = baseFloor + gridCol * (0.28 * line1 + 0.55 * line5) * distFade;
        roughness = mix(0.62 + 0.14 * (noise - 0.5), 0.10 + 0.06 * noise, ice);
        metallic = mix(0.05, 0.18, ice);

        if (xmas > 0.01) {
            float drift = 0.5 + 0.5 * sin(vWorldPos.x * 0.45) * cos(vWorldPos.z * 0.42);
            vec3 snowCol = mix(vec3(0.56, 0.64, 0.78), vec3(0.76, 0.83, 0.93), drift);
            snowCol = mix(snowCol, vec3(0.32, 0.58, 0.82), ice * 0.75);
            float frost = smoothstep(0.968, 0.999, fract(sin(dot(floor(vWorldPos.xz * 28.0), vec2(41.13, 97.71))) * 15731.743));
            float tw = 0.5 + 0.5 * sin(uXmasParams.y * 3.8 + noise * 25.0);
            snowCol += vec3(0.85, 0.92, 1.25) * frost * tw * 0.85 * distFade;
            snowCol += vec3(0.18, 0.24, 0.36) * line5 * 0.22 * distFade;
            albedo = mix(albedo, snowCol, xmas);
            roughness = mix(roughness, mix(0.78 + 0.12 * (noise - 0.5), 0.12 + 0.05 * noise, ice), xmas);
        }
        if (nwyr > 0.01) {
            vec2 tileId = floor(vWorldPos.xz * vec2(1.25, 1.15));
            float tileHash = fract(sin(dot(tileId, vec2(17.13, 91.7))) * 43758.5453);
            vec2 tf = abs(fract(vWorldPos.xz * vec2(1.25, 1.15)) - 0.5);
            float mortar = smoothstep(0.45, 0.49, max(tf.x, tf.y));
            vec3 gravel = mix(vec3(0.32, 0.29, 0.27), vec3(0.42, 0.38, 0.34), tileHash);
            vec3 paver = mix(vec3(0.44, 0.41, 0.38), vec3(0.54, 0.50, 0.46), tileHash);
            float onSando = 1.0 - smoothstep(1.18, 1.24, abs(vWorldPos.x));
            float onBorder = (1.0 - smoothstep(0.05, 0.09, abs(abs(vWorldPos.x) - 1.12))) * step(vWorldPos.z, 6.0) * step(-7.8, vWorldPos.z);
            float onPathZ = smoothstep(-8.2, -7.2, vWorldPos.z) * (1.0 - smoothstep(5.5, 6.8, vWorldPos.z));
            vec3 shrineCol = mix(gravel, paver, onSando * onPathZ);
            shrineCol = mix(shrineCol, vec3(0.24, 0.22, 0.20), mortar * onSando * onPathZ * 0.55);
            shrineCol = mix(shrineCol, vec3(0.76, 0.19, 0.13), onBorder * 0.85);
            float goldMote = smoothstep(0.975, 0.999, fract(sin(dot(floor(vWorldPos.xz * 26.0), vec2(37.7, 83.3))) * 19231.11));
            float gtw = 0.5 + 0.5 * sin(uXmasParams.y * 2.6 + tileHash * 19.0);
            shrineCol += vec3(1.15, 0.86, 0.38) * goldMote * gtw * 0.45 * distFade;
            shrineCol = mix(shrineCol, vec3(0.32, 0.58, 0.82), ice * 0.72);
            albedo = mix(albedo, shrineCol, nwyr);
            roughness = mix(roughness, mix(0.74 + 0.12 * (noise - 0.5), 0.12 + 0.05 * noise, ice), nwyr);
        }
    }

    float NdotL = max(dot(N, L), 0.0);
    float NdotV = max(dot(N, V), 0.0);
    float shadow = calcShadow(vShadowCoord, NdotL);

    vec3 keyCol = mix(vec3(2.8, 2.65, 2.45), vec3(2.90, 2.45, 1.98), xmas);
    keyCol = mix(keyCol, vec3(3.15, 2.52, 1.88), nwyr);
    vec3 F0 = mix(vec3(0.04), albedo, metallic);
    float fh = 1.0 - max(dot(H, V), 0.0);
    float fh2 = fh * fh;
    vec3 F = F0 + (1.0 - F0) * (fh2 * fh2 * fh);
    float D = distributionGGX(N, H, roughness);
    float G = geometrySchlickGGX(NdotV, roughness) * geometrySchlickGGX(NdotL, roughness);
    vec3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-4);
    vec3 kD = (1.0 - F) * (1.0 - metallic);
    vec3 direct = (kD * albedo / PI + spec) * keyCol * NdotL * shadow;

    float wrap = max((dot(N, L) + 0.45) / 1.45, 0.0);
    vec3 sssCol = albedo * vec3(1.15, 0.42, 0.30) * wrap * sss * (0.35 + 0.65 * shadow);

    vec3 ambLo = mix(vec3(0.07, 0.08, 0.11), vec3(0.08, 0.10, 0.18), xmas);
    vec3 ambHi = mix(vec3(0.20, 0.27, 0.40), vec3(0.24, 0.34, 0.58), xmas);
    ambLo = mix(ambLo, vec3(0.18, 0.12, 0.10), nwyr);
    ambHi = mix(ambHi, vec3(0.42, 0.32, 0.34), nwyr);
    vec3 skyAmb = mix(ambLo, ambHi, 0.5 * N.y + 0.5);
    float fv = 1.0 - NdotV;
    float fv2 = fv * fv;
    float rim = fv2 * fv;
    vec3 rimCol = mix(vec3(0.16, 0.26, 0.42), vec3(0.28, 0.36, 0.58), xmas);
    rimCol = mix(rimCol, vec3(0.55, 0.36, 0.26), nwyr);
    vec3 color = albedo * skyAmb + direct + sssCol + rim * rimCol;

    float outAlpha = 1.0;
    if (vIsFloor > 0.5) {
        float dist = length(vWorldPos.xz - uCamPosXray.xz);
        float fog = 1.0 - exp(-0.0085 * dist * dist);
        vec3 fogCol = mix(vec3(0.088, 0.115, 0.168), vec3(0.036, 0.064, 0.148), xmas);
        fogCol = mix(fogCol, vec3(0.32, 0.18, 0.16), nwyr);
        color = mix(color, fogCol, clamp(fog, 0.0, 1.0));
        outAlpha = 1.0 - smoothstep(10.0, 26.0, dist);
    }
    outColor = vec4(color, outAlpha);
}`;

const LINE_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec4 inColor;
uniform mat4 uViewProj;
out vec4 vColor;
void main() {
    vColor = inColor;
    gl_Position = uViewProj * vec4(inPos, 1.0);
}`;

const LINE_FS = `#version 300 es
precision highp float;
in vec4 vColor;
out vec4 outColor;
void main() { outColor = vColor; }`;

const PARTICLE_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec4 inPosLife;
layout(location = 1) in float inSize;
layout(location = 2) in vec4 inColor;
uniform mat4 uViewProj;
uniform float uPixelScale;
out vec4 vColor;
void main() {
    if (inPosLife.w <= 0.0) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        gl_PointSize = 0.0;
        vColor = vec4(0.0);
        return;
    }
    vec4 clip = uViewProj * vec4(inPosLife.xyz, 1.0);
    gl_Position = clip;
    gl_PointSize = clamp(inSize * uPixelScale / max(clip.w, 0.5), 1.5, 28.0);
    vColor = inColor;
}`;

const PARTICLE_FS = `#version 300 es
precision highp float;
in vec4 vColor;
out vec4 outColor;
void main() {
    vec2 c = gl_PointCoord - 0.5;
    float d2 = dot(c, c);
    if (d2 > 0.25) discard;
    float a = exp(-d2 * 10.0) * vColor.a;
    outColor = vec4(vColor.rgb * a, a);
}`;

const FULLSCREEN_VS = `#version 300 es
precision highp float;
out vec2 vUV;
void main() {
    vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    vUV = pos * 0.5 + 0.5;
    gl_Position = vec4(pos, 0.0, 1.0);
}`;

const POST_BRIGHT_FS = `#version 300 es
precision highp float;
in vec2 vUV;
uniform sampler2D uHdrTex;
out vec4 outColor;
void main() {
    vec3 col = texture(uHdrTex, vUV).rgb;
    float lum = dot(col, vec3(0.2126, 0.7152, 0.0722));
    float soft = clamp((lum - 0.85) / 0.5, 0.0, 1.0);
    outColor = vec4(col * soft * soft, 1.0);
}`;

const POST_BLUR_FS = `#version 300 es
precision highp float;
in vec2 vUV;
uniform sampler2D uSrcTex;
uniform vec2 uDir;
out vec4 outColor;
void main() {
    vec2 off1 = uDir * (1.38461538 * 1.35);
    vec2 off2 = uDir * (3.23076923 * 1.35);
    vec3 res = texture(uSrcTex, vUV).rgb * 0.22702703;
    res += texture(uSrcTex, vUV + off1).rgb * 0.31621622;
    res += texture(uSrcTex, vUV - off1).rgb * 0.31621622;
    res += texture(uSrcTex, vUV + off2).rgb * 0.07027027;
    res += texture(uSrcTex, vUV - off2).rgb * 0.07027027;
    outColor = vec4(res, 1.0);
}`;

const POST_COMPOSITE_FS = `#version 300 es
precision highp float;
in vec2 vUV;
uniform sampler2D uHdrTex;
uniform sampler2D uBloomTex;
uniform sampler2D uDepthTex;
uniform vec4 uParams;   // x = focusDepth, y = slowMo, z = exposure, w = hasDepthTex
uniform vec2 uInvRes;
out vec4 outColor;

vec3 acesFilm(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float linearizeDepth(float d) {
    float zNear = 0.1, zFar = 60.0;
    float zNdc = d * 2.0 - 1.0;
    return (2.0 * zNear * zFar) / max(zFar + zNear - zNdc * (zFar - zNear), 1e-4);
}

void main() {
    vec2 uv = vUV;
    vec3 col = texture(uHdrTex, uv).rgb;

    // Subtle miniature DoF focused at lockedAgentId distance (zero camera shake!)
    if (uParams.w > 0.5) {
        float z = linearizeDepth(texture(uDepthTex, uv).r);
        float coc = clamp(abs(z - uParams.x) / max(uParams.x * 1.4, 2.0), 0.0, 1.0);
        if (coc > 0.12) {
            vec2 texel = uInvRes * (coc * 2.5);
            vec3 blurCol = (
                texture(uHdrTex, uv + vec2(texel.x, 0.0)).rgb +
                texture(uHdrTex, uv - vec2(texel.x, 0.0)).rgb +
                texture(uHdrTex, uv + vec2(0.0, texel.y)).rgb +
                texture(uHdrTex, uv - vec2(0.0, texel.y)).rgb
            ) * 0.25;
            col = mix(col, blurCol, coc * 0.55);
        }
    }

    vec3 bloom = texture(uBloomTex, uv).rgb;
    col = (col + bloom * 0.55) * uParams.z;
    col = acesFilm(col);

    // Subtle vignette + slow-mo cyan edge tint
    float vig = 1.0 - 0.25 * dot(uv - 0.5, uv - 0.5) * 2.2;
    col *= clamp(vig, 0.72, 1.0);
    if (uParams.y > 0.01) {
        vec2 sd = uv - 0.5;
        float edge = clamp(dot(sd, sd) * 2.6, 0.0, 1.0);
        col = mix(col, col * vec3(0.75, 0.96, 1.15), edge * 0.45 * uParams.y);
    }

    col = pow(max(col, vec3(0.0)), vec3(1.0 / 2.2));
    outColor = vec4(col, 1.0);
}`;

const SKY_BG_FS = `#version 300 es
precision highp float;
in vec2 vUV;
uniform float uXmas;
uniform float uNwyr;
out vec4 outColor;
void main() {
    float h = clamp(vUV.y, 0.0, 1.0);
    // Clean studio cyclorama gradient (soft luminous horizon band behind subjects!)
    vec3 botStudio = vec3(0.048, 0.064, 0.095);
    vec3 midStudio = vec3(0.115, 0.148, 0.210);
    vec3 topStudio = vec3(0.036, 0.048, 0.078);
    vec3 studio = mix(botStudio, midStudio, smoothstep(0.0, 0.42, h));
    studio = mix(studio, topStudio, smoothstep(0.42, 1.0, h));
    float glow = exp(-pow((h - 0.46) / 0.22, 2.0) - pow((vUV.x - 0.5) / 0.48, 2.0));
    studio += vec3(0.055, 0.072, 0.110) * glow;

    // Cozy starry winter twilight in XMAS mode
    vec3 botXmas = vec3(0.022, 0.040, 0.095);
    vec3 midXmas = vec3(0.048, 0.082, 0.185);
    vec3 topXmas = vec3(0.012, 0.022, 0.062);
    vec3 xmas = mix(botXmas, midXmas, smoothstep(0.0, 0.45, h));
    xmas = mix(xmas, topXmas, smoothstep(0.45, 1.0, h));

    // Crisp Hatsuhinode (First Sunrise) dawn sky in NWYR mode: indigo -> sakura-peach -> golden horizon!
    vec3 botNwyr = vec3(0.38, 0.16, 0.11);
    vec3 midNwyr = vec3(0.56, 0.26, 0.24);
    vec3 topNwyr = vec3(0.065, 0.085, 0.22);
    vec3 nwyr = mix(botNwyr, midNwyr, smoothstep(0.12, 0.48, h));
    nwyr = mix(nwyr, topNwyr, smoothstep(0.48, 0.96, h));
    float sunGlow = exp(-pow((h - 0.44) / 0.20, 2.0) - pow((vUV.x - 0.5) / 0.36, 2.0));
    nwyr += vec3(0.52, 0.28, 0.09) * sunGlow;

    vec3 col = mix(studio, xmas, clamp(uXmas, 0.0, 1.0));
    col = mix(col, nwyr, clamp(uNwyr, 0.0, 1.0));
    outColor = vec4(col, 1.0);
}`;

// Fast crisp single-pass FXAA on tone-mapped LDR output (eliminates hair/silhouette/grid stair-steps!)
const POST_FXAA_FS = `#version 300 es
precision highp float;
in vec2 vUV;
uniform sampler2D uTex;
uniform vec2 uInvRes;
out vec4 outColor;
float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }
void main() {
    vec3 rgbM  = texture(uTex, vUV).rgb;
    vec3 rgbNW = texture(uTex, vUV + vec2(-1.0, -1.0) * uInvRes).rgb;
    vec3 rgbNE = texture(uTex, vUV + vec2( 1.0, -1.0) * uInvRes).rgb;
    vec3 rgbSW = texture(uTex, vUV + vec2(-1.0,  1.0) * uInvRes).rgb;
    vec3 rgbSE = texture(uTex, vUV + vec2( 1.0,  1.0) * uInvRes).rgb;
    float lM = luma(rgbM), lNW = luma(rgbNW), lNE = luma(rgbNE), lSW = luma(rgbSW), lSE = luma(rgbSE);
    float lMin = min(lM, min(min(lNW, lNE), min(lSW, lSE)));
    float lMax = max(lM, max(max(lNW, lNE), max(lSW, lSE)));
    float contrast = lMax - lMin;
    if (contrast < max(0.0312, lMax * 0.125)) {
        outColor = vec4(rgbM, 1.0);
        return;
    }
    vec2 dir;
    dir.x = -((lNW + lNE) - (lSW + lSE));
    dir.y =  ((lNW + lSW) - (lNE + lSE));
    float dirReduce = max((lNW + lNE + lSW + lSE) * 0.03125, 1.0 / 128.0);
    float rcpMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
    dir = clamp(dir * rcpMin, vec2(-8.0), vec2(8.0)) * uInvRes;
    vec3 rgbA = 0.5 * (
        texture(uTex, vUV + dir * (1.0 / 3.0 - 0.5)).rgb +
        texture(uTex, vUV + dir * (2.0 / 3.0 - 0.5)).rgb
    );
    vec3 rgbB = rgbA * 0.5 + 0.25 * (
        texture(uTex, vUV + dir * -0.5).rgb +
        texture(uTex, vUV + dir *  0.5).rgb
    );
    float lB = luma(rgbB);
    outColor = vec4((lB < lMin || lB > lMax) ? rgbA : rgbB, 1.0);
}`;

// -----------------------------------------------------------------------------
// Procedural Geometry Builders (exact match to VulkanRenderer.cpp:24-278, 491-602)
// -----------------------------------------------------------------------------

function makeMeshBuilder() {
    const pos = [];
    const idx = [];
    const pushV = (p, n) => {
        pos.push(p[0], p[1], p[2], n[0], n[1], n[2]);
    };
    const beginPart = () => idx.length;
    const endPart = (start) => ({ firstIndex: start, indexCount: idx.length - start });

    const appendTri = (a, b, c, n) => {
        const base = pos.length / 6;
        pushV(a, n); pushV(b, n); pushV(c, n);
        idx.push(base, base + 1, base + 2);
    };

    const appendBox = (c, half, tiltX = 0) => {
        const cs = Math.cos(tiltX), sn = Math.sin(tiltX);
        const xf = (x, y, z) => [c[0] + x, c[1] + y * cs - z * sn, c[2] + y * sn + z * cs];
        const xn = (x, y, z) => [x, y * cs - z * sn, y * sn + z * cs];
        const p = [
            xf(-half[0], -half[1],  half[2]), xf( half[0], -half[1],  half[2]),
            xf( half[0],  half[1],  half[2]), xf(-half[0],  half[1],  half[2]),
            xf(-half[0], -half[1], -half[2]), xf( half[0], -half[1], -half[2]),
            xf( half[0],  half[1], -half[2]), xf(-half[0],  half[1], -half[2]),
        ];
        const faces = [[0,1,2,3], [5,4,7,6], [1,5,6,2], [4,0,3,7], [3,2,6,7], [4,5,1,0]];
        const norms = [xn(0,0,1), xn(0,0,-1), xn(1,0,0), xn(-1,0,0), xn(0,1,0), xn(0,-1,0)];
        for (let f = 0; f < 6; ++f) {
            const b = pos.length / 6;
            for (let k = 0; k < 4; ++k) pushV(p[faces[f][k]], norms[f]);
            idx.push(b, b + 1, b + 2, b, b + 2, b + 3);
        }
    };

    const appendEllipTorus = (center, rx, rz, tubeR, tiltX = 0, majSegs = 28, minSegs = 12, fluffAmp = 0) => {
        const cs = Math.cos(tiltX), sn = Math.sin(tiltX);
        const xf = (p) => [center[0] + p[0], center[1] + p[1] * cs - p[2] * sn, center[2] + p[1] * sn + p[2] * cs];
        const xn = (n) => v3Normalize([n[0], n[1] * cs - n[2] * sn, n[1] * sn + n[2] * cs]);
        const base = pos.length / 6;
        for (let i = 0; i <= majSegs; ++i) {
            const u = (2 * PI * i) / majSegs;
            const cu = Math.cos(u), su = Math.sin(u);
            const spine = [rx * cu, 0, rz * su];
            const outDir = v3Normalize([cu / Math.max(rx, 1e-4), 0, su / Math.max(rz, 1e-4)], [cu, 0, su]);
            const wave = 1 + fluffAmp * Math.sin(u * 9);
            for (let j = 0; j <= minSegs; ++j) {
                const w = (2 * PI * j) / minSegs;
                const cw = Math.cos(w), sw = Math.sin(w);
                const locN = v3Normalize([outDir[0] * cw, sw, outDir[2] * cw]);
                pushV(xf(v3Add(spine, v3Scale(locN, tubeR * wave))), xn(locN));
            }
        }
        const stride = minSegs + 1;
        for (let i = 0; i < majSegs; ++i) {
            for (let j = 0; j < minSegs; ++j) {
                const a = base + i * stride + j;
                const b = a + stride;
                idx.push(a, b, a + 1, b, b + 1, a + 1);
            }
        }
    };

    const appendEllipBeltBand = (center, rxIn, rzIn, thick, halfH, segs = 32) => {
        const rxOut = rxIn + thick, rzOut = rzIn + thick;
        const pushRing = (rx, rz, y, ny, useRadial) => {
            const b = pos.length / 6;
            for (let i = 0; i <= segs; ++i) {
                const u = (2 * PI * i) / segs;
                const cu = Math.cos(u), su = Math.sin(u);
                const n = useRadial ? v3Normalize([cu / Math.max(rx, 1e-4), 0, su / Math.max(rz, 1e-4)]) : ny;
                pushV([center[0] + rx * cu, center[1] + y, center[2] + rz * su], n);
            }
            return b;
        };
        const o0 = pushRing(rxOut, rzOut, -halfH, [0,0,0], true);
        const o1 = pushRing(rxOut, rzOut,  halfH, [0,0,0], true);
        const t0 = pushRing(rxIn,  rzIn,   halfH, [0,1,0], false);
        const t1 = pushRing(rxOut, rzOut,  halfH, [0,1,0], false);
        const b0 = pushRing(rxOut, rzOut, -halfH, [0,-1,0], false);
        const b1 = pushRing(rxIn,  rzIn,  -halfH, [0,-1,0], false);
        for (let i = 0; i < segs; ++i) {
            idx.push(o0+i, o0+i+1, o1+i+1, o0+i, o1+i+1, o1+i);
            idx.push(t0+i, t0+i+1, t1+i+1, t0+i, t1+i+1, t1+i);
            idx.push(b0+i, b0+i+1, b1+i+1, b0+i, b1+i+1, b1+i);
        }
    };

    const appendSphere = (c, r, stacks = 10, slices = 14) => {
        const base = pos.length / 6;
        for (let st = 0; st <= stacks; ++st) {
            const phi = (st / stacks) * PI;
            for (let sl = 0; sl <= slices; ++sl) {
                const th = (sl / slices) * 2 * PI;
                const n = [Math.sin(phi) * Math.cos(th), Math.cos(phi), Math.sin(phi) * Math.sin(th)];
                pushV(v3Add(c, v3Scale(n, r)), n);
            }
        }
        const stride = slices + 1;
        for (let st = 0; st < stacks; ++st) {
            for (let sl = 0; sl < slices; ++sl) {
                const a = base + st * stride + sl;
                const b = a + stride;
                idx.push(a, b, a + 1, b, b + 1, a + 1);
            }
        }
    };

    const appendSantaHatCone = () => {
        // Smooth plush cubic-Bezier Santa cap fitted strictly to v2.14.5 Head+Hair bounds:
        // y=0.18..0.22 -> rx=0.091, rz=0.111, cz=+0.035; verified 1120/1120 (100%) outward CCW!
        const kRings = 20, kSegs = 28;
        const tiltX = -0.10, cs = Math.cos(tiltX), sn = Math.sin(tiltX);
        const p0 = [0.000, 0.194,  0.035];
        const p1 = [0.000, 0.310,  0.022];
        const p2 = [0.055, 0.400, -0.020];
        const p3 = [0.165, 0.235, -0.075];
        const centers = [], rxs = [], rzs = [];
        for (let r = 0; r <= kRings; ++r) {
            const t = r / kRings, u = 1 - t;
            centers.push([
                p0[0]*u*u*u + p1[0]*3*u*u*t + p2[0]*3*u*t*t + p3[0]*t*t*t,
                p0[1]*u*u*u + p1[1]*3*u*u*t + p2[1]*3*u*t*t + p3[1]*t*t*t,
                p0[2]*u*u*u + p1[2]*3*u*u*t + p2[2]*3*u*t*t + p3[2]*t*t*t,
            ]);
            let taper = Math.pow(1 - t, 1.15);
            if (t < 0.35) taper *= (1.0 + 0.08 * Math.sin((t / 0.35) * PI));
            rxs.push(0.012 + (0.095 - 0.012) * taper);
            rzs.push(0.012 + (0.118 - 0.012) * taper);
        }
        const base = pos.length / 6;
        let side = [1, 0, 0], fwd = [0, -sn, cs];
        for (let r = 0; r <= kRings; ++r) {
            let tang;
            if (r === 0) tang = v3Normalize(v3Sub(centers[1], centers[0]), [0, 1, 0]);
            else if (r === kRings) tang = v3Normalize(v3Sub(centers[r], centers[r - 1]), [0, -1, 0]);
            else tang = v3Normalize(v3Sub(centers[r + 1], centers[r - 1]), [0, 1, 0]);
            if (r > 0) {
                const proj = side[0] * tang[0] + side[1] * tang[1] + side[2] * tang[2];
                side = v3Normalize([side[0] - tang[0] * proj, side[1] - tang[1] * proj, side[2] - tang[2] * proj], [1, 0, 0]);
                fwd = v3Normalize(v3Cross(side, tang), [0, 0, 1]);
            }
            for (let s = 0; s <= kSegs; ++s) {
                const u = (2 * PI * s) / kSegs;
                const cu = Math.cos(u), su = Math.sin(u);
                const p = v3Add(centers[r], v3Add(v3Scale(side, rxs[r] * cu), v3Scale(fwd, rzs[r] * su)));
                const n = v3Normalize(v3Add(v3Add(v3Scale(side, cu), v3Scale(fwd, su)), v3Scale(tang, 0.22)));
                pushV(p, n);
            }
        }
        const stride = kSegs + 1;
        for (let r = 0; r < kRings; ++r) {
            for (let s = 0; s < kSegs; ++s) {
                const a = base + r * stride + s, b = a + stride;
                idx.push(a, b + 1, a + 1, a, b, b + 1);
            }
        }
        const bc = pos.length / 6;
        pushV(p0, [0, -cs, -sn]);
        for (let s = 0; s <= kSegs; ++s) {
            const u = (2 * PI * s) / kSegs;
            pushV([p0[0] + rxs[0] * Math.cos(u), p0[1] - sn * rzs[0] * Math.sin(u), p0[2] + cs * rzs[0] * Math.sin(u)], [0, -cs, -sn]);
        }
        for (let s = 0; s < kSegs; ++s) idx.push(bc, bc + 1 + s, bc + 1 + s + 1);
        const tc = pos.length / 6;
        const tipN = v3Normalize(v3Sub(centers[kRings], centers[kRings - 1]), [1, 0, 0]);
        pushV(p3, tipN);
        for (let s = 0; s <= kSegs; ++s) {
            const o = (base + kRings * stride + s) * 6;
            pushV([pos[o], pos[o + 1], pos[o + 2]], tipN);
        }
        for (let s = 0; s < kSegs; ++s) idx.push(tc, tc + 1 + s + 1, tc + 1 + s);
    };

    const appendKimonoSleeve = (sideSign) => {
        const kRings = 10, kSegs = 20;
        const base = pos.length / 6;
        for (let r = 0; r <= kRings; ++r) {
            const t = r / kRings;
            const y = 0.028 - 0.295 * t;
            const cap = t < 0.16 ? Math.sin((t / 0.16) * PI * 0.5) : 1.0;
            const rx = 0.022 + (0.054 + 0.012 * t) * cap;
            const rzF = 0.022 + (0.058 + 0.008 * t) * cap;
            const rzB = 0.022 + (0.064 + 0.036 * Math.sin(t * PI * 0.90)) * cap;
            const cx = sideSign * (0.010 + 0.004 * t);
            const cz = -0.004 - 0.024 * Math.sin(t * PI * 0.85);
            for (let s = 0; s <= kSegs; ++s) {
                const u = (2 * PI * s) / kSegs, su = Math.sin(u), cu = Math.cos(u);
                const rz = cu >= 0 ? rzF : rzB;
                pushV([cx + rx * su, y, cz + rz * cu], v3Normalize([su / rx, t < 0.16 ? (1 - t / 0.16) * 1.6 : 0, cu / rz], [su, 0, cu]));
            }
        }
        const stride = kSegs + 1;
        for (let r = 0; r < kRings; ++r) {
            for (let s = 0; s < kSegs; ++s) {
                const a = base + r * stride + s, b = a + stride;
                idx.push(a, b + 1, a + 1, a, b, b + 1);
            }
        }
        const tc = pos.length / 6;
        pushV([sideSign * 0.010, 0.030, -0.004], [0, 1, 0]);
        for (let s = 0; s <= kSegs; ++s) {
            const o = (base + s) * 6;
            pushV([pos[o], pos[o + 1], pos[o + 2]], [0, 1, 0]);
        }
        for (let s = 0; s < kSegs; ++s) idx.push(tc, tc + 1 + s + 1, tc + 1 + s);
    };

    const shoulderGarmentRadii = (t, rxB, rzB, rxM, rzM, neckRx, neckRz) => {
        if (t <= 0.72) {
            const k = t / 0.72;
            return [rxB + (rxM - rxB) * k, rzB + (rzM - rzB) * k];
        }
        const k = (t - 0.72) / 0.28;
        const w = k * k * k;
        return [rxM + (neckRx - rxM) * w, rzM + (neckRz - rzM) * w];
    };

    const appendShoulderHaoriShell = (cz, yBot, yTopCenter, shoulderDrop, rxB, rzB, rxM, rzM, neckRx, neckRz, angStart, angEnd, thick, segs = 30, rings = 8) => {
        const stride = segs + 1;
        const oBase = pos.length / 6;
        for (let r = 0; r <= rings; ++r) {
            const t = r / rings;
            const [rx, rz] = shoulderGarmentRadii(t, rxB, rzB, rxM, rzM, neckRx, neckRz);
            const upSlope = t > 0.72 ? 1.35 * Math.sin(((t - 0.72) / 0.28) * PI * 0.5) : 0;
            for (let s = 0; s <= segs; ++s) {
                const u = angStart + (angEnd - angStart) * (s / segs);
                const su = Math.sin(u), cu = Math.cos(u);
                const yTop = yTopCenter - shoulderDrop * (su * su);
                const y = yBot + (yTop - yBot) * t;
                pushV([rx * su, y, cz + rz * cu], v3Normalize([su / Math.max(rx, 1e-4), upSlope * 5.0, cu / Math.max(rz, 1e-4)], [su, 0, cu]));
            }
        }
        const iBase = pos.length / 6;
        for (let r = 0; r <= rings; ++r) {
            const t = r / rings;
            const [rx0, rz0] = shoulderGarmentRadii(t, rxB, rzB, rxM, rzM, neckRx, neckRz);
            const rx = Math.max(0.01, rx0 - thick);
            const rz = Math.max(0.01, rz0 - thick);
            for (let s = 0; s <= segs; ++s) {
                const u = angStart + (angEnd - angStart) * (s / segs);
                const su = Math.sin(u), cu = Math.cos(u);
                const yTop = yTopCenter - shoulderDrop * (su * su);
                const y = yBot + (yTop - yBot) * t;
                pushV([rx * su, y, cz + rz * cu], v3Normalize([-su / Math.max(rx, 1e-4), 0, -cu / Math.max(rz, 1e-4)], [-su, 0, -cu]));
            }
        }
        for (let r = 0; r < rings; ++r) {
            for (let s = 0; s < segs; ++s) {
                const a = oBase + r * stride + s, b = a + stride;
                idx.push(a, a + 1, b + 1, a, b + 1, b);
                const c = iBase + r * stride + s, d = c + stride;
                idx.push(c, d + 1, c + 1, c, d, d + 1);
            }
        }
        const gp = (vi) => [pos[vi * 6], pos[vi * 6 + 1], pos[vi * 6 + 2]];
        for (let s = 0; s < segs; ++s) {
            appendTri(gp(iBase + s), gp(iBase + s + 1), gp(oBase + s + 1), [0, -1, 0]);
            appendTri(gp(iBase + s), gp(oBase + s + 1), gp(oBase + s), [0, -1, 0]);
            const tr = rings * stride;
            appendTri(gp(oBase + tr + s), gp(oBase + tr + s + 1), gp(iBase + tr + s + 1), [0, 1, 0]);
            appendTri(gp(oBase + tr + s), gp(iBase + tr + s + 1), gp(iBase + tr + s), [0, 1, 0]);
        }
        if (Math.abs((angEnd - angStart) - 2 * PI) > 0.02) {
            for (let sideI = 0; sideI < 2; ++sideI) {
                const s = sideI === 0 ? 0 : segs;
                const u = sideI === 0 ? angStart : angEnd;
                const capN = sideI === 0 ? [-Math.cos(u), 0, Math.sin(u)] : [Math.cos(u), 0, -Math.sin(u)];
                for (let r = 0; r < rings; ++r) {
                    const o0 = oBase + r * stride + s, o1 = o0 + stride;
                    const i0 = iBase + r * stride + s, i1 = i0 + stride;
                    if (sideI === 0) { appendTri(gp(i0), gp(o0), gp(o1), capN); appendTri(gp(i0), gp(o1), gp(i1), capN); }
                    else { appendTri(gp(o0), gp(i0), gp(i1), capN); appendTri(gp(o0), gp(i1), gp(o1), capN); }
                }
            }
        }
    };

    const appendEllipArcShell = (cx, cz, yBot, yTop, rxB, rzB, rxT, rzT, angStart, angEnd, thick, segs = 26, rings = 3) => {
        const stride = segs + 1;
        const oBase = pos.length / 6;
        for (let r = 0; r <= rings; ++r) {
            const t = r / rings, y = yBot + (yTop - yBot) * t;
            const rx = rxB + (rxT - rxB) * t, rz = rzB + (rzT - rzB) * t;
            for (let s = 0; s <= segs; ++s) {
                const u = angStart + (angEnd - angStart) * (s / segs);
                const su = Math.sin(u), cu = Math.cos(u);
                const n = v3Normalize([su / Math.max(rx, 1e-4), 0, cu / Math.max(rz, 1e-4)], [su, 0, cu]);
                pushV([cx + rx * su, y, cz + rz * cu], n);
            }
        }
        const iBase = pos.length / 6;
        for (let r = 0; r <= rings; ++r) {
            const t = r / rings, y = yBot + (yTop - yBot) * t;
            const rx = Math.max(0.01, rxB + (rxT - rxB) * t - thick);
            const rz = Math.max(0.01, rzB + (rzT - rzB) * t - thick);
            for (let s = 0; s <= segs; ++s) {
                const u = angStart + (angEnd - angStart) * (s / segs);
                const su = Math.sin(u), cu = Math.cos(u);
                const n = v3Normalize([-su / Math.max(rx, 1e-4), 0, -cu / Math.max(rz, 1e-4)], [-su, 0, -cu]);
                pushV([cx + rx * su, y, cz + rz * cu], n);
            }
        }
        for (let r = 0; r < rings; ++r) {
            for (let s = 0; s < segs; ++s) {
                const a = oBase + r * stride + s, b = a + stride;
                idx.push(a, a + 1, b + 1, a, b + 1, b);
                const c = iBase + r * stride + s, d = c + stride;
                idx.push(c, d + 1, c + 1, c, d, d + 1);
            }
        }
        const gp = (vi) => [pos[vi * 6], pos[vi * 6 + 1], pos[vi * 6 + 2]];
        for (let s = 0; s < segs; ++s) {
            appendTri(gp(iBase + s), gp(iBase + s + 1), gp(oBase + s + 1), [0, -1, 0]);
            appendTri(gp(iBase + s), gp(oBase + s + 1), gp(oBase + s), [0, -1, 0]);
            const tr = rings * stride;
            appendTri(gp(oBase + tr + s), gp(oBase + tr + s + 1), gp(iBase + tr + s + 1), [0, 1, 0]);
            appendTri(gp(oBase + tr + s), gp(iBase + tr + s + 1), gp(iBase + tr + s), [0, 1, 0]);
        }
        if (Math.abs((angEnd - angStart) - 2 * PI) > 0.02) {
            for (let sideI = 0; sideI < 2; ++sideI) {
                const s = sideI === 0 ? 0 : segs;
                const u = sideI === 0 ? angStart : angEnd;
                const capN = sideI === 0 ? [-Math.cos(u), 0, Math.sin(u)] : [Math.cos(u), 0, -Math.sin(u)];
                for (let r = 0; r < rings; ++r) {
                    const o0 = oBase + r * stride + s, o1 = o0 + stride;
                    const i0 = iBase + r * stride + s, i1 = i0 + stride;
                    if (sideI === 0) { appendTri(gp(i0), gp(o0), gp(o1), capN); appendTri(gp(i0), gp(o1), gp(i1), capN); }
                    else { appendTri(gp(o0), gp(i0), gp(i1), capN); appendTri(gp(o0), gp(i1), gp(o1), capN); }
                }
            }
        }
    };

    const appendDiagBamboo = (cx, cz, yBot, yTop, r, slopeX, slopeZ, segs = 12) => {
        const base = pos.length / 6;
        for (let s = 0; s <= segs; ++s) {
            const u = (2 * PI * s) / segs, cu = Math.cos(u), su = Math.sin(u);
            const yt = yTop + (slopeX * cu + slopeZ * su) * r;
            pushV([cx + r * cu, yBot, cz + r * su], [cu, 0, su]);
            pushV([cx + r * cu, yt,   cz + r * su], [cu, 0, su]);
        }
        for (let s = 0; s < segs; ++s) { const a = base + s * 2; idx.push(a, a + 2, a + 3, a, a + 3, a + 1); }
        const topN = v3Normalize([-slopeX, 1, -slopeZ], [0, 1, 0]);
        const tc = pos.length / 6;
        pushV([cx, yTop, cz], topN);
        for (let s = 0; s <= segs; ++s) {
            const u = (2 * PI * s) / segs, cu = Math.cos(u), su = Math.sin(u);
            pushV([cx + r * cu, yTop + (slopeX * cu + slopeZ * su) * r, cz + r * su], topN);
        }
        for (let s = 0; s < segs; ++s) idx.push(tc, tc + 1 + s + 1, tc + 1 + s);
    };

    const appendDiagStrip = (a, b, halfW, halfD) => {
        const dir = v3Normalize(v3Sub(b, a), [0, -1, 0]);
        const side = v3Scale(v3Normalize(v3Cross(dir, [0, 0, 1]), [1, 0, 0]), halfW);
        const fwd = [0, 0, halfD];
        const p0 = v3Add(v3Sub(a, side), fwd), p1 = v3Add(v3Add(a, side), fwd), p2 = v3Add(v3Add(b, side), fwd), p3 = v3Add(v3Sub(b, side), fwd);
        const q0 = v3Sub(v3Sub(a, side), fwd), q1 = v3Sub(v3Add(a, side), fwd), q2 = v3Sub(v3Add(b, side), fwd), q3 = v3Sub(v3Sub(b, side), fwd);
        const sN = v3Normalize(side, [1, 0, 0]), nsN = v3Scale(sN, -1);
        appendTri(p0, p1, p2, [0, 0, 1]); appendTri(p0, p2, p3, [0, 0, 1]);
        appendTri(q1, q0, q3, [0, 0, -1]); appendTri(q1, q3, q2, [0, 0, -1]);
        appendTri(p1, q1, q2, sN); appendTri(p1, q2, p2, sN);
        appendTri(q0, p0, p3, nsN); appendTri(q0, p3, q3, nsN);
    };

    const appendOffsetCylinder = (cx, cz, yBot, yTop, rBot, rTop, segs = 16) => {
        const dy = yTop - yBot, slope = (rBot - rTop) / Math.max(dy, 1e-4);
        const base = pos.length / 6;
        for (let s = 0; s <= segs; ++s) {
            const u = (2 * PI * s) / segs, cu = Math.cos(u), su = Math.sin(u);
            const n = v3Normalize([cu, slope, su]);
            pushV([cx + rBot * cu, yBot, cz + rBot * su], n);
            pushV([cx + rTop * cu, yTop, cz + rTop * su], n);
        }
        for (let s = 0; s < segs; ++s) { const a = base + s * 2; idx.push(a, a + 2, a + 3, a, a + 3, a + 1); }
    };

    const appendShide = (cx, topY, cz) => {
        appendBox([cx, topY - 0.08, cz], [0.045, 0.08, 0.006]);
        appendBox([cx + 0.03, topY - 0.21, cz], [0.055, 0.075, 0.006]);
        appendBox([cx - 0.02, topY - 0.34, cz], [0.048, 0.08, 0.006]);
    };

    const appendChestPlacket = () => {
        // Flush white fur center strip hugging measured Chest front surface (y=0.00..0.24: z=+0.129..+0.034)
        const ys = [0.000, 0.080, 0.160, 0.232];
        const zf = [0.140, 0.134, 0.102, 0.066];
        const zb = [0.116, 0.106, 0.072, 0.038];
        const hw = 0.024;
        for (let i = 0; i < 3; ++i) {
            const y0 = ys[i], y1 = ys[i + 1];
            const p00 = [-hw, y0, zf[i]], p10 = [hw, y0, zf[i]], p11 = [hw, y1, zf[i+1]], p01 = [-hw, y1, zf[i+1]];
            const q00 = [-hw, y0, zb[i]], q10 = [hw, y0, zb[i]], q11 = [hw, y1, zb[i+1]], q01 = [-hw, y1, zb[i+1]];
            const nF = v3Normalize(v3Cross(v3Sub(p10, p00), v3Sub(p01, p00)), [0, 0, 1]);
            appendTri(p00, p10, p11, nF); appendTri(p00, p11, p01, nF);
            appendTri(p10, q10, q11, [1,0,0]); appendTri(p10, q11, p11, [1,0,0]);
            appendTri(q00, p00, p01, [-1,0,0]); appendTri(q00, p01, q01, [-1,0,0]);
        }
    };

    const appendBuckleFrame = (cy, cz, hw, hh, bar, depth) => {
        // Hollow 4-bar gold belt buckle frame (lets black leather belt show cleanly inside!)
        const zOff = depth * 0.5;
        appendBox([0, cy + hh - bar * 0.5, cz], [hw, bar * 0.5, zOff]);
        appendBox([0, cy - hh + bar * 0.5, cz], [hw, bar * 0.5, zOff]);
        appendBox([-hw + bar * 0.5, cy, cz], [bar * 0.5, hh - bar, zOff]);
        appendBox([ hw - bar * 0.5, cy, cz], [bar * 0.5, hh - bar, zOff]);
        appendBox([0, cy, cz], [bar * 0.35, hh - bar * 0.8, zOff * 0.8]); // center prong bar
    };

    const appendCone = (yBot, yTop, rBot, rTop, segs = 16, scallop = 0) => {
        const dy = yTop - yBot;
        const slope = (rBot - rTop) / Math.max(dy, 1e-4);
        const base = pos.length / 6;
        for (let s = 0; s <= segs; ++s) {
            const u = (2 * PI * s) / segs;
            const sc = 1 + scallop * Math.sin(u * 8);
            const cu = Math.cos(u), su = Math.sin(u);
            const n = v3Normalize([cu, slope, su]);
            pushV([rBot * sc * cu, yBot, rBot * sc * su], n);
            pushV([rTop * cu, yTop, rTop * su], n);
        }
        for (let s = 0; s < segs; ++s) {
            const a = base + s * 2;
            idx.push(a, a + 2, a + 3, a, a + 3, a + 1);
        }
        const cb = pos.length / 6;
        pushV([0, yBot, 0], [0, -1, 0]);
        for (let s = 0; s <= segs; ++s) {
            const u = (2 * PI * s) / segs;
            const sc = 1 + scallop * Math.sin(u * 8);
            pushV([rBot * sc * Math.cos(u), yBot, rBot * sc * Math.sin(u)], [0, -1, 0]);
        }
        for (let s = 0; s < segs; ++s) {
            idx.push(cb, cb + 1 + s + 1, cb + 1 + s);
        }
    };

    const appendStarTop = (outerR = 0.24, innerR = 0.095, depth = 0.07) => {
        const front = [0, 0, depth], back = [0, 0, -depth];
        for (let i = 0; i < 10; ++i) {
            const a0 = PI * 0.5 + (2 * PI * i) / 10;
            const a1 = PI * 0.5 + (2 * PI * (i + 1)) / 10;
            const r0 = (i % 2 === 0) ? outerR : innerR;
            const r1 = ((i + 1) % 2 === 0) ? outerR : innerR;
            const p0 = [Math.cos(a0) * r0, Math.sin(a0) * r0, 0];
            const p1 = [Math.cos(a1) * r1, Math.sin(a1) * r1, 0];
            const nF = v3Normalize(v3Cross(v3Sub(p0, front), v3Sub(p1, front)), [0, 0, 1]);
            const nB = v3Normalize(v3Cross(v3Sub(p1, back), v3Sub(p0, back)), [0, 0, -1]);
            appendTri(front, p0, p1, nF);
            appendTri(back, p1, p0, nB);
        }
    };

    const appendTransformedRange = (src, xf) => {
        const vBase = pos.length / 6;
        let minV = 1e9, maxV = 0;
        for (let k = 0; k < src.indexCount; ++k) {
            const vi = idx[src.firstIndex + k];
            if (vi < minV) minV = vi;
            if (vi > maxV) maxV = vi;
        }
        const sc = Math.hypot(xf[0], xf[1], xf[2]);
        const invS = sc > 1e-5 ? 1 / sc : 1;
        for (let vi = minV; vi <= maxV; ++vi) {
            const o = vi * 6;
            const mp = [pos[o], pos[o + 1], pos[o + 2]];
            const mn = [pos[o + 3], pos[o + 4], pos[o + 5]];
            const tp = m4TransformPoint(xf, mp);
            const tn = v3Normalize([
                (xf[0] * mn[0] + xf[4] * mn[1] + xf[8]  * mn[2]) * invS,
                (xf[1] * mn[0] + xf[5] * mn[1] + xf[9]  * mn[2]) * invS,
                (xf[2] * mn[0] + xf[6] * mn[1] + xf[10] * mn[2]) * invS,
            ], [0, 1, 0]);
            pushV(tp, tn);
        }
        for (let k = 0; k < src.indexCount; ++k) {
            idx.push(vBase + (idx[src.firstIndex + k] - minV));
        }
    };

    return {
        pos, idx, beginPart, endPart,
        appendBox, appendEllipTorus, appendEllipBeltBand, appendSphere,
        appendSantaHatCone, appendChestPlacket, appendBuckleFrame, appendCone, appendStarTop,
        appendEllipArcShell, appendDiagBamboo, appendDiagStrip, appendOffsetCylinder, appendShide,
        appendKimonoSleeve, shoulderGarmentRadii, appendShoulderHaoriShell,
        appendTransformedRange,
    };
}

function computeBoneScale(a, bi) {
    const idx = (a.archetypeIndex >= 0 && a.archetypeIndex < 6) ? a.archetypeIndex : 0;
    const s = kShapes[idx];
    const hS = a.heightScale;
    switch (bi) {
    case kBoneHead:      return [s.headIso, s.headIso, s.headIso];
    case kBoneChest:     return [s.chestX,  hS, s.chestZ];
    case kBoneSpine:     return [s.waistX,  hS, s.waistZ];
    case kBonePelvis:    return [s.pelvisX, hS, s.pelvisZ];
    case kBoneRUpperArm:
    case kBoneLUpperArm:
    case kBoneRForearm:
    case kBoneLForearm:  return [s.armXZ, hS, s.armXZ];
    case kBoneRHand:
    case kBoneLHand:     return [s.extXZ, hS, s.extXZ];
    case kBoneRThigh:
    case kBoneLThigh:
    case kBoneRShin:
    case kBoneLShin:     return [s.legXZ, hS, s.legXZ];
    case kBoneRFoot:
    case kBoneLFoot:     return [s.extXZ, hS, s.extXZ];
    default:             return [a.widthScale, hS, a.widthScale];
    }
}

// -----------------------------------------------------------------------------
// WebGL2 Renderer Class
// -----------------------------------------------------------------------------

export class PhyshumanRenderer {
    constructor(canvas) {
        this.canvas = canvas;
        const gl = canvas.getContext('webgl2', {
            antialias: false,
            alpha: false,
            depth: false,
            stencil: false,
            powerPreference: 'high-performance',
            preserveDrawingBuffer: false,
        });
        if (!gl) throw new Error('WebGL2 is not supported in this browser.');
        this.gl = gl;

        this.extColorBufFloat = gl.getExtension('EXT_color_buffer_float');
        this.extColorBufHalfFloat = gl.getExtension('EXT_color_buffer_half_float');
        this.extFloatLinear = gl.getExtension('OES_texture_float_linear');
        this.useHalfFloat = Boolean(this.extColorBufFloat || this.extColorBufHalfFloat);

        this.width = 1;
        this.height = 1;
        this.ready = false;

        this.invBind = Array.from({ length: kBoneCount }, () => m4Identity());
        this.bindPosArr = new Float32Array(kBoneCount * 3);
        this.boneQRArr = new Float32Array(kBoneCount * 4);
        this.boneQDArr = new Float32Array(kBoneCount * 4);
        this.boneScaleArr = new Float32Array(kBoneCount * 3);
        this.tmpQuat = [0, 0, 0, 1];
        this.tmpScaleMat = new Float32Array(16);
        this.tmpBoneScaled = new Float32Array(16);
        this.tmpSkinMat = new Float32Array(16);
        this.tmpModelMat = new Float32Array(16);
        this.lightVP = new Float32Array(16);
        this.lightProj = new Float32Array(16);
        this.lightView = new Float32Array(16);

        this.lineData = new Float32Array(kMaxLineVerts * 7);
        this.lineVertCount = 0;

        this.snowSeeds = [];
        this.snowVerts = new Float32Array(kSnowVerts * 6);
        for (let i = 0; i < kSnowCount; ++i) {
            const h1 = Math.sin(i * 12.9898) * 43758.5453;
            const h2 = Math.sin(i * 78.2330) * 24634.6345;
            const h3 = Math.sin(i * 39.4250) * 31987.1234;
            const f1 = h1 - Math.floor(h1);
            const f2 = h2 - Math.floor(h2);
            const f3 = h3 - Math.floor(h3);
            this.snowSeeds.push({
                rx: f1 * 14.0, ry: f2 * 7.0, rz: f3 * 14.0,
                spd: 0.55 + 0.55 * f1, sz: 0.018 + 0.022 * f3,
                spinRate: 0.9 + f2, phase: i,
            });
        }

        // CPU particle pool (mirrors ParticleSystem.cpp + particle.comp)
        this.particlesPosLife = new Float32Array(kMaxParticles * 4);
        this.particlesVel = new Float32Array(kMaxParticles * 3);
        this.particlesSize = new Float32Array(kMaxParticles);
        this.particlesColor = new Float32Array(kMaxParticles * 4);
        this.particleCursor = 0;
        this.particleActiveTimer = 0;
        this.rng = 0x13579bdf >>> 0;

        this._initPrograms();
        this._initStaticMeshes();
        this._initShadowTarget();
        this._initPostBuffers();
        this.resize(canvas.clientWidth || 1280, canvas.clientHeight || 720, window.devicePixelRatio || 1);
    }

    _compile(type, src) {
        const gl = this.gl;
        const sh = gl.createShader(type);
        gl.shaderSource(sh, src);
        gl.compileShader(sh);
        if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
            const info = gl.getShaderInfoLog(sh) || 'unknown';
            gl.deleteShader(sh);
            throw new Error('Shader compile failed: ' + info);
        }
        return sh;
    }

    _link(vsSrc, fsSrc) {
        const gl = this.gl;
        const vs = this._compile(gl.VERTEX_SHADER, vsSrc);
        const fs = this._compile(gl.FRAGMENT_SHADER, fsSrc);
        const prog = gl.createProgram();
        gl.attachShader(prog, vs);
        gl.attachShader(prog, fs);
        gl.linkProgram(prog);
        gl.deleteShader(vs);
        gl.deleteShader(fs);
        if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
            const info = gl.getProgramInfoLog(prog) || 'unknown';
            gl.deleteProgram(prog);
            throw new Error('Program link failed: ' + info);
        }
        return prog;
    }

    _uniforms(prog, names) {
        const gl = this.gl;
        const out = { prog };
        for (const n of names) out[n] = gl.getUniformLocation(prog, n);
        return out;
    }

    _initPrograms() {
        this.pShadowSkin = this._uniforms(this._link(SHADOW_SKIN_VS, SHADOW_FS), ['uLightVP', 'uBoneQR', 'uBoneQD', 'uBoneScale', 'uBindPos']);
        this.pShadowStatic = this._uniforms(this._link(SHADOW_STATIC_VS, SHADOW_FS), ['uLightVP', 'uModel']);
        this.pPbrSkin = this._uniforms(this._link(PBR_SKIN_VS, PBR_SKIN_FS), [
            'uViewProj', 'uLightVP', 'uBoneQR', 'uBoneQD', 'uBoneScale', 'uBindPos', 'uMuscles', 'uShirtTint',
            'uCamPosXray', 'uLightDirIce', 'uXmasParams',
            'uShadowMap', 'uAlbedoAtlas', 'uNormalAtlas', 'uOrmAtlas',
        ]);
        this.pPbrXray = this._uniforms(this._link(PBR_XRAY_VS, PBR_XRAY_FS), [
            'uViewProj', 'uLightVP', 'uModel', 'uIsFloor',
            'uCamPosXray', 'uLightDirIce', 'uXmasParams',
            'uBaseColorRough', 'uParams', 'uShadowMap',
        ]);
        this.pLine = this._uniforms(this._link(LINE_VS, LINE_FS), ['uViewProj']);
        this.pParticle = this._uniforms(this._link(PARTICLE_VS, PARTICLE_FS), ['uViewProj', 'uPixelScale']);
        this.pBright = this._uniforms(this._link(FULLSCREEN_VS, POST_BRIGHT_FS), ['uHdrTex']);
        this.pBlur = this._uniforms(this._link(FULLSCREEN_VS, POST_BLUR_FS), ['uSrcTex', 'uDir']);
        this.pComp = this._uniforms(this._link(FULLSCREEN_VS, POST_COMPOSITE_FS), [
            'uHdrTex', 'uBloomTex', 'uDepthTex', 'uParams', 'uInvRes',
        ]);

        const gl = this.gl;
        gl.useProgram(this.pPbrSkin.prog);
        gl.uniform1i(this.pPbrSkin.uShadowMap, 0);
        gl.uniform1i(this.pPbrSkin.uAlbedoAtlas, 1);
        gl.uniform1i(this.pPbrSkin.uNormalAtlas, 2);
        gl.uniform1i(this.pPbrSkin.uOrmAtlas, 3);
        gl.useProgram(this.pPbrXray.prog);
        gl.uniform1i(this.pPbrXray.uShadowMap, 0);
        gl.useProgram(this.pBright.prog);
        gl.uniform1i(this.pBright.uHdrTex, 0);
        gl.useProgram(this.pBlur.prog);
        gl.uniform1i(this.pBlur.uSrcTex, 0);
        gl.useProgram(this.pComp.prog);
        gl.uniform1i(this.pComp.uHdrTex, 0);
        gl.uniform1i(this.pComp.uBloomTex, 1);
        gl.uniform1i(this.pComp.uDepthTex, 2);
        this.pSky = this._uniforms(this._link(FULLSCREEN_VS, SKY_BG_FS), ['uXmas', 'uNwyr']);
        this.pFxaa = this._uniforms(this._link(FULLSCREEN_VS, POST_FXAA_FS), ['uTex', 'uInvRes']);
        gl.useProgram(this.pFxaa.prog);
        gl.uniform1i(this.pFxaa.uTex, 0);
        gl.useProgram(null);
    }

    _makePosNormVAO(vertArray, idxArray, idxType) {
        const gl = this.gl;
        const vao = gl.createVertexArray();
        gl.bindVertexArray(vao);
        const vb = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, vb);
        gl.bufferData(gl.ARRAY_BUFFER, vertArray, gl.STATIC_DRAW);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);
        let ib = null;
        if (idxArray) {
            ib = gl.createBuffer();
            gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ib);
            gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idxArray, gl.STATIC_DRAW);
        }
        gl.bindVertexArray(null);
        return { vao, vb, ib, count: idxArray ? idxArray.length : vertArray.length / 6, idxType };
    }

    _initStaticMeshes() {
        const gl = this.gl;
        // Floor quad (64m x 64m, alpha-fades seamlessly into HDR sky cyclorama!)
        const S = 32.0;
        const floorVerts = new Float32Array([
            -S, 0, -S, 0, 1, 0,  -S, 0,  S, 0, 1, 0,   S, 0,  S, 0, 1, 0,
            -S, 0, -S, 0, 1, 0,   S, 0,  S, 0, 1, 0,   S, 0, -S, 0, 1, 0,
        ]);
        this.floorMesh = this._makePosNormVAO(floorVerts, null, 0);

        // Unit UV sphere (for thrown balls)
        const stacks = 14, slices = 20;
        const sv = [], si = [];
        for (let st = 0; st <= stacks; ++st) {
            const phi = (st / stacks) * PI;
            for (let sl = 0; sl <= slices; ++sl) {
                const th = (sl / slices) * 2 * PI;
                const x = Math.sin(phi) * Math.cos(th);
                const y = Math.cos(phi);
                const z = Math.sin(phi) * Math.sin(th);
                sv.push(x, y, z, x, y, z);
            }
        }
        for (let st = 0; st < stacks; ++st) {
            for (let sl = 0; sl < slices; ++sl) {
                const a = st * (slices + 1) + sl;
                const b = a + slices + 1;
                si.push(a, b, a + 1, b, b + 1, a + 1);
            }
        }
        this.sphereMesh = this._makePosNormVAO(new Float32Array(sv), new Uint16Array(si), gl.UNSIGNED_SHORT);

        // Christmas / Santa procedural meshes (re-fitted strictly to v2.14 human_mesh.bin bone-local bounds!)
        const mb = makeMeshBuilder();
        let st = mb.beginPart(); mb.appendSantaHatCone(); this.santaHatCone = mb.endPart(st);
        st = mb.beginPart();
        mb.appendEllipTorus([0, 0.192, 0.035], 0.096, 0.119, 0.022, -0.10, 28, 12, 0.055);
        mb.appendSphere([0.165, 0.235, -0.075], 0.031, 10, 14);
        this.santaHeadFur = mb.endPart(st);
        st = mb.beginPart();
        mb.appendEllipTorus([0, 0.236, -0.006], 0.108, 0.076, 0.020, 0.14, 28, 12, 0.045);
        mb.appendChestPlacket();
        this.santaChestFur = mb.endPart(st);
        // Continuous overlap from belt top (Spine y=0.042) to Chest bottom (Spine y=0.170, +8mm overlap!)
        st = mb.beginPart(); mb.appendBox([0, 0.110, 0.130], [0.024, 0.068, 0.012]); this.santaPlacketSpine = mb.endPart(st);
        st = mb.beginPart(); mb.appendEllipBeltBand([0, 0.048, 0.015], 0.167, 0.119, 0.014, 0.025, 32); this.santaBelt = mb.endPart(st);
        st = mb.beginPart(); mb.appendBuckleFrame(0.048, 0.150, 0.034, 0.028, 0.006, 0.010); this.santaBuckle = mb.endPart(st);
        st = mb.beginPart(); mb.appendEllipTorus([0, 0.008, 0.004], 0.170, 0.127, 0.021, 0, 30, 12, 0.055); this.santaHem = mb.endPart(st);
        st = mb.beginPart(); mb.appendEllipTorus([-0.014, -0.218, 0.010], 0.034, 0.038, 0.013, 0, 20, 10, 0.05); this.santaCuffR = mb.endPart(st);
        st = mb.beginPart(); mb.appendEllipTorus([ 0.014, -0.218, 0.010], 0.034, 0.038, 0.013, 0, 20, 10, 0.05); this.santaCuffL = mb.endPart(st);
        st = mb.beginPart(); mb.appendEllipTorus([-0.007, -0.368, -0.022], 0.047, 0.056, 0.015, 0, 22, 10, 0.05); this.santaBootCuffR = mb.endPart(st);
        st = mb.beginPart(); mb.appendEllipTorus([ 0.007, -0.368, -0.022], 0.047, 0.056, 0.015, 0, 22, 10, 0.05); this.santaBootCuffL = mb.endPart(st);

        st = mb.beginPart(); mb.appendCone(0.0, 0.85, 0.16, 0.11, 12); this.treeTrunk = mb.endPart(st);
        st = mb.beginPart();
        mb.appendCone(0.65, 1.95, 1.18, 0.36, 18, 0.08);
        mb.appendCone(1.48, 2.75, 0.90, 0.25, 18, 0.08);
        mb.appendCone(2.25, 3.48, 0.60, 0.03, 16, 0.08);
        this.treeFoliage = mb.endPart(st);
        // Subtle natural frosted snow caps near upper tips only (replaces thick white stripes!)
        st = mb.beginPart();
        mb.appendCone(1.52, 1.97, 0.640, 0.372, 18, 0.06);
        mb.appendCone(2.30, 2.77, 0.495, 0.262, 18, 0.06);
        mb.appendCone(2.96, 3.51, 0.285, 0.030, 16, 0.05);
        this.treeSnow = mb.endPart(st);
        st = mb.beginPart(); mb.appendStarTop(0.24, 0.095, 0.07); this.starTop = mb.endPart(st);

        st = mb.beginPart();
        for (const tr of kTreesInit) mb.appendTransformedRange(this.treeTrunk, m4FromTRS([tr.x, 0, tr.z], quatFromAxisAngle([0, 1, 0], tr.yaw), [tr.s, tr.s, tr.s]));
        this.allTreesTrunk = mb.endPart(st);
        st = mb.beginPart();
        for (const tr of kTreesInit) mb.appendTransformedRange(this.treeFoliage, m4FromTRS([tr.x, 0, tr.z], quatFromAxisAngle([0, 1, 0], tr.yaw), [tr.s, tr.s, tr.s]));
        this.allTreesFoliage = mb.endPart(st);
        st = mb.beginPart();
        for (const tr of kTreesInit) mb.appendTransformedRange(this.treeSnow, m4FromTRS([tr.x, 0, tr.z], quatFromAxisAngle([0, 1, 0], tr.yaw), [tr.s, tr.s, tr.s]));
        this.allTreesSnow = mb.endPart(st);

        const treeOuterR = (h) => {
            let r = 0.25;
            if (h >= 0.65 && h <= 1.95) r = Math.max(r, 1.18 + (0.36 - 1.18) * ((h - 0.65) / 1.30));
            if (h >= 1.48 && h <= 2.75) r = Math.max(r, 0.90 + (0.25 - 0.90) * ((h - 1.48) / 1.27));
            if (h >= 2.25 && h <= 3.48) r = Math.max(r, 0.60 + (0.03 - 0.60) * ((h - 2.25) / 1.23));
            return r;
        };
        this.bulbBatches = [];
        for (let bi = 0; bi < 8; ++bi) {
            st = mb.beginPart();
            const wantCol = bi & 3;
            const wantPhase = (bi >> 2) & 1;
            for (let ti = 0; ti < kTreesInit.length; ++ti) {
                const tr = kTreesInit[ti];
                for (let k = 0; k < 10; ++k) {
                    if (((ti + k) & 3) !== wantCol) continue;
                    if (((ti * 3 + k) & 1) !== wantPhase) continue;
                    const h = 0.85 + k * 0.245;
                    const r = (treeOuterR(h) + 0.055) * tr.s;
                    const ang = tr.yaw + k * 2.39996 + ti * 0.6;
                    mb.appendSphere([tr.x + Math.cos(ang) * r, h * tr.s, tr.z + Math.sin(ang) * r], 0.072 * tr.s, 7, 10);
                }
            }
            this.bulbBatches.push(mb.endPart(st));
        }
        this.santaMesh = this._makePosNormVAO(new Float32Array(mb.pos), new Uint32Array(mb.idx), gl.UNSIGNED_INT);

        // New Year (NWYR) procedural meshes: Kimono + Haori + Torii + Kadomatsu + Lanterns!
        const nb = makeMeshBuilder();
        const kKimCz = 0.010, kKimBot = -0.025, kKimTop = 0.250, kKimDrop = 0.020;
        const kKimRxB = 0.190, kKimRzB = 0.148, kKimRxM = 0.212, kKimRzM = 0.156, kKimNRx = 0.088, kKimNRz = 0.086;
        const kHaoCz = 0.010, kHaoBot = -0.024, kHaoTop = 0.258, kHaoDrop = 0.022;
        const kHaoRxB = 0.204, kHaoRzB = 0.160, kHaoRxM = 0.224, kHaoRzM = 0.168, kHaoNRx = 0.100, kHaoNRz = 0.096;
        const kHaoGap = 0.44;
        const kimSurfPt = (t, xFrac, zPush) => {
            const [rx, rz] = nb.shoulderGarmentRadii(t, kKimRxB, kKimRzB, kKimRxM, kKimRzM, kKimNRx, kKimNRz);
            const x = xFrac * rx;
            const nx = Math.max(-0.98, Math.min(0.98, x / Math.max(rx, 1e-4)));
            const z = kKimCz + rz * Math.sqrt(Math.max(0.02, 1 - nx * nx)) + zPush;
            const yTop = kKimTop - kKimDrop * nx * nx;
            return [x, kKimBot + (yTop - kKimBot) * t, z];
        };
        const haoEdgePt = (t, side, push) => {
            const [rx, rz] = nb.shoulderGarmentRadii(t, kHaoRxB, kHaoRzB, kHaoRxM, kHaoRzM, kHaoNRx, kHaoNRz);
            const u = side * kHaoGap, su = Math.sin(u), cu = Math.cos(u);
            const yTop = kHaoTop - kHaoDrop * su * su;
            return [(rx + push) * su, kHaoBot + (yTop - kHaoBot) * t, kHaoCz + (rz + push) * cu];
        };

        let ns = nb.beginPart();
        for (let k = 0; k < 5; ++k) {
            const t0 = 0.96 - 0.16 * k, t1 = 0.96 - 0.16 * (k + 1);
            const xf0 = 0.62 * (1 - k * 0.24), xf1 = 0.62 * (1 - (k + 1) * 0.24);
            nb.appendDiagStrip(kimSurfPt(t0, -xf0, 0.010), kimSurfPt(t1, -xf1, 0.010), 0.011, 0.006);
            nb.appendDiagStrip(kimSurfPt(t0,  xf0, 0.014), kimSurfPt(t1,  xf1, 0.014), 0.011, 0.006);
        }
        nb.appendEllipTorus([0, 0.248, 0.004], 0.090, 0.084, 0.010, 0.08, 24, 8, 0);
        this.nwyrHaneri = nb.endPart(ns);

        ns = nb.beginPart();
        for (let k = 0; k < 5; ++k) {
            const t0 = 0.94 - 0.17 * k, t1 = 0.94 - 0.17 * (k + 1);
            const xf0 = 0.72 - k * 0.16, xf1 = 0.72 - (k + 1) * 0.16;
            nb.appendDiagStrip(kimSurfPt(t0, -xf0, 0.007), kimSurfPt(t1, -xf1, 0.007), 0.018, 0.007);
        }
        this.nwyrKimonoCollarR = nb.endPart(ns);

        ns = nb.beginPart();
        for (let k = 0; k < 5; ++k) {
            const t0 = 0.94 - 0.17 * k, t1 = 0.94 - 0.17 * (k + 1);
            const xf0 = 0.72 - k * 0.16, xf1 = 0.72 - (k + 1) * 0.16;
            nb.appendDiagStrip(kimSurfPt(t0,  xf0, 0.011), kimSurfPt(t1,  xf1, 0.011), 0.018, 0.007);
        }
        this.nwyrKimonoCollarL = nb.endPart(ns);

        ns = nb.beginPart(); nb.appendShoulderHaoriShell(kKimCz, kKimBot, kKimTop, kKimDrop, kKimRxB, kKimRzB, kKimRxM, kKimRzM, kKimNRx, kKimNRz, 0, 2 * PI, 0.010, 30, 8); this.nwyrKimonoChest = nb.endPart(ns);
        ns = nb.beginPart(); nb.appendEllipArcShell(0, 0.004, -0.105, 0.175, 0.190, 0.150, 0.188, 0.148, 0, 2 * PI, 0.010, 28, 3); this.nwyrKimonoSpine = nb.endPart(ns);
        ns = nb.beginPart(); nb.appendEllipArcShell(0, 0.000, -0.155, 0.075, 0.204, 0.160, 0.196, 0.154, 0, 2 * PI, 0.010, 28, 3); this.nwyrKimonoPelvis = nb.endPart(ns);

        ns = nb.beginPart(); nb.appendShoulderHaoriShell(kHaoCz, kHaoBot, kHaoTop, kHaoDrop, kHaoRxB, kHaoRzB, kHaoRxM, kHaoRzM, kHaoNRx, kHaoNRz, kHaoGap, 2 * PI - kHaoGap, 0.010, 30, 8); this.nwyrHaoriChest = nb.endPart(ns);
        ns = nb.beginPart(); nb.appendEllipArcShell(0, 0.004, -0.032, 0.180, 0.204, 0.162, 0.204, 0.160, kHaoGap, 2 * PI - kHaoGap, 0.010, 28, 2); this.nwyrHaoriSpine = nb.endPart(ns);
        ns = nb.beginPart(); nb.appendEllipArcShell(0, 0.004, -0.180, 0.070, 0.218, 0.172, 0.208, 0.164, kHaoGap + 0.02, 2 * PI - (kHaoGap + 0.02), 0.010, 28, 3); this.nwyrHaoriPelvis = nb.endPart(ns);

        ns = nb.beginPart();
        for (let k = 0; k < 6; ++k) {
            const t0 = 0.16 * k, t1 = 0.16 * (k + 1);
            nb.appendDiagStrip(haoEdgePt(t0,  1, 0.003), haoEdgePt(t1,  1, 0.003), 0.0045, 0.0055);
            nb.appendDiagStrip(haoEdgePt(t0, -1, 0.003), haoEdgePt(t1, -1, 0.003), 0.0045, 0.0055);
        }
        {
            const kt = 0.68;
            const [, krz] = nb.shoulderGarmentRadii(kt, kHaoRxB, kHaoRzB, kHaoRxM, kHaoRzM, kHaoNRx, kHaoNRz);
            nb.appendSphere([0, kHaoBot + (kHaoTop - kHaoBot) * kt, kHaoCz - krz - 0.001], 0.021, 8, 12);
        }
        this.nwyrHaoriTrim = nb.endPart(ns);
        ns = nb.beginPart();
        const xs = 0.206 * Math.sin(kHaoGap), zs = 0.004 + 0.164 * Math.cos(kHaoGap);
        nb.appendBox([xs, 0.074, zs], [0.0045, 0.106, 0.006]); nb.appendBox([-xs, 0.074, zs], [0.0045, 0.106, 0.006]);
        this.nwyrHaoriTrimS = nb.endPart(ns);
        ns = nb.beginPart();
        const xp = 0.215 * Math.sin(kHaoGap + 0.02), zp = 0.004 + 0.170 * Math.cos(kHaoGap + 0.02);
        nb.appendBox([xp, -0.056, zp], [0.0045, 0.122, 0.006]); nb.appendBox([-xp, -0.056, zp], [0.0045, 0.122, 0.006]);
        this.nwyrHaoriTrimP = nb.endPart(ns);

        ns = nb.beginPart();
        {
            const hpL = haoEdgePt(0.41, -1, 0.004);
            const hpR = haoEdgePt(0.41,  1, 0.004);
            const hpM = [0, hpL[1] - 0.009, Math.max(hpL[2] + 0.008, kHaoCz + kHaoRzM + 0.002)];
            nb.appendDiagStrip(hpL, hpM, 0.004, 0.004);
            nb.appendDiagStrip(hpM, hpR, 0.004, 0.004);
            nb.appendSphere([hpM[0], hpM[1], hpM[2] + 0.003], 0.009, 6, 10);
        }
        this.nwyrHaoriHimo = nb.endPart(ns);

        ns = nb.beginPart(); nb.appendEllipBeltBand([0, 0.050, 0.004], 0.196, 0.154, 0.013, 0.044, 30); nb.appendBox([0, 0.050, -0.156], [0.052, 0.036, 0.012]); this.nwyrObi = nb.endPart(ns);
        ns = nb.beginPart(); nb.appendEllipBeltBand([0, 0.050, 0.004], 0.209, 0.167, 0.005, 0.007, 30); nb.appendBox([0, 0.050, -0.169], [0.016, 0.037, 0.005]); this.nwyrObiGold = nb.endPart(ns);

        ns = nb.beginPart(); nb.appendKimonoSleeve( 1.0); this.nwyrSleeveR = nb.endPart(ns);
        ns = nb.beginPart(); nb.appendKimonoSleeve(-1.0); this.nwyrSleeveL = nb.endPart(ns);

        ns = nb.beginPart(); nb.appendOffsetCylinder( 0.014, 0.000, -0.440, 0.068, 0.106, 0.114, 22); this.nwyrThighR = nb.endPart(ns);
        ns = nb.beginPart(); nb.appendOffsetCylinder(-0.014, 0.000, -0.440, 0.068, 0.106, 0.114, 22); this.nwyrThighL = nb.endPart(ns);
        ns = nb.beginPart(); nb.appendOffsetCylinder(-0.006, -0.018, -0.415, 0.072, 0.092, 0.106, 22); this.nwyrShinR = nb.endPart(ns);
        ns = nb.beginPart(); nb.appendOffsetCylinder( 0.006, -0.018, -0.415, 0.072, 0.092, 0.106, 22); this.nwyrShinL = nb.endPart(ns);

        ns = nb.beginPart(); nb.appendEllipTorus([-0.004, 0.028, -0.012], 0.046, 0.056, 0.012, 0, 20, 8, 0); this.nwyrTabiR = nb.endPart(ns);
        ns = nb.beginPart(); nb.appendEllipTorus([ 0.004, 0.028, -0.012], 0.046, 0.056, 0.012, 0, 20, 8, 0); this.nwyrTabiL = nb.endPart(ns);
        ns = nb.beginPart();
        nb.appendDiagStrip([-0.004, 0.026, 0.125], [-0.046, 0.006, 0.028], 0.008, 0.006);
        nb.appendDiagStrip([-0.004, 0.026, 0.125], [ 0.038, 0.006, 0.028], 0.008, 0.006);
        this.nwyrZoriR = nb.endPart(ns);
        ns = nb.beginPart();
        nb.appendDiagStrip([ 0.004, 0.026, 0.125], [-0.038, 0.006, 0.028], 0.008, 0.006);
        nb.appendDiagStrip([ 0.004, 0.026, 0.125], [ 0.046, 0.006, 0.028], 0.008, 0.006);
        this.nwyrZoriL = nb.endPart(ns);

        const tz = -6.8;
        ns = nb.beginPart();
        nb.appendOffsetCylinder(-1.52, tz, 0.36, 3.56, 0.20, 0.158, 16);
        nb.appendOffsetCylinder( 1.52, tz, 0.36, 3.56, 0.20, 0.158, 16);
        nb.appendBox([0, 2.86, tz], [2.24, 0.125, 0.095]);
        nb.appendBox([0, 3.60, tz], [2.58, 0.13,  0.145]);
        nb.appendBox([0, 3.24, tz], [0.13, 0.36,  0.095]);
        this.nwyrToriiRed = nb.endPart(ns);

        ns = nb.beginPart();
        nb.appendOffsetCylinder(-1.52, tz, 0, 0.42, 0.29, 0.22, 16);
        nb.appendOffsetCylinder( 1.52, tz, 0, 0.42, 0.29, 0.22, 16);
        nb.appendBox([0, 3.78, tz], [2.42, 0.10, 0.20]);
        nb.appendDiagStrip([-2.38, 3.78, tz], [-2.98, 3.92, tz], 0.20, 0.10);
        nb.appendDiagStrip([ 2.38, 3.78, tz], [ 2.98, 3.92, tz], 0.20, 0.10);
        nb.appendBox([0, 3.26, tz + 0.11], [0.26, 0.34, 0.04]);
        this.nwyrToriiDark = nb.endPart(ns);

        ns = nb.beginPart();
        nb.appendBox([0, 3.26, tz + 0.10], [0.30, 0.38, 0.03]);
        for (let i = 0; i < 10; ++i) {
            const t0 = -1 + 0.2 * i, t1 = -1 + 0.2 * (i + 1);
            const xm = 0.5 * (t0 + t1) * 1.44;
            const ym = 2.66 + 0.14 * (0.5 * (t0 * t0 + t1 * t1));
            nb.appendSphere([xm, ym, tz + 0.12], 0.068 - 0.025 * Math.abs(0.5 * (t0 + t1)), 7, 10);
        }
        this.nwyrToriiGold = nb.endPart(ns);

        ns = nb.beginPart();
        nb.appendShide(-0.78, 2.62, tz + 0.14);
        nb.appendShide( 0.00, 2.58, tz + 0.14);
        nb.appendShide( 0.78, 2.62, tz + 0.14);
        this.nwyrToriiWhite = nb.endPart(ns);

        const kKados = [
            [-2.70, -5.75,  0.25], [ 2.70, -5.75, -0.25],
            [-5.90, -3.50,  0.75], [ 5.90, -3.50, -0.75],
            [-6.40,  2.80,  1.25], [ 6.40,  2.80, -1.25],
        ];
        ns = nb.beginPart(); for (const [x, z] of kKados) nb.appendOffsetCylinder(x, z, 0, 0.56, 0.30, 0.28, 16); this.nwyrKadoStraw = nb.endPart(ns);
        ns = nb.beginPart();
        for (const [x, z] of kKados) {
            nb.appendEllipTorus([x, 0.14, z], 0.30, 0.30, 0.020, 0, 16, 6, 0);
            nb.appendEllipTorus([x, 0.30, z], 0.295, 0.295, 0.020, 0, 16, 6, 0);
            nb.appendEllipTorus([x, 0.46, z], 0.29, 0.29, 0.022, 0, 16, 6, 0);
        }
        this.nwyrKadoRope = nb.endPart(ns);
        ns = nb.beginPart();
        for (const [x, z] of kKados) {
            nb.appendDiagBamboo(x,        z - 0.05, 0.48, 1.38, 0.068,  0.00, -0.95, 12);
            nb.appendDiagBamboo(x - 0.10, z + 0.04, 0.48, 1.16, 0.062,  0.55, -0.70, 12);
            nb.appendDiagBamboo(x + 0.10, z + 0.04, 0.48, 1.04, 0.062, -0.55, -0.70, 12);
        }
        this.nwyrKadoBamboo = nb.endPart(ns);
        ns = nb.beginPart();
        for (const [x, z, yaw] of kKados) {
            for (let k = 0; k < 6; ++k) {
                const a = yaw + k * (PI / 3);
                nb.appendSphere([x + Math.cos(a) * 0.21, 0.62, z + Math.sin(a) * 0.21], 0.13, 6, 9);
            }
        }
        this.nwyrKadoPine = nb.endPart(ns);
        ns = nb.beginPart();
        for (const [x, z] of kKados) { nb.appendSphere([x - 0.16, 0.72, z + 0.22], 0.042, 6, 8); nb.appendSphere([x + 0.18, 0.68, z + 0.20], 0.038, 6, 8); }
        this.nwyrKadoPlumRed = nb.endPart(ns);
        ns = nb.beginPart();
        for (const [x, z] of kKados) { nb.appendSphere([x + 0.02, 0.76, z + 0.24], 0.040, 6, 8); nb.appendSphere([x - 0.08, 0.66, z + 0.28], 0.034, 6, 8); }
        this.nwyrKadoPlumWht = nb.endPart(ns);

        const kLants = [[-3.95, -4.45], [3.95, -4.45], [-4.95, 0.50], [4.95, 0.50]];
        ns = nb.beginPart();
        for (const [x, z] of kLants) {
            const sx = x < 0 ? 1 : -1;
            nb.appendOffsetCylinder(x, z, 0, 2.38, 0.075, 0.055, 10);
            nb.appendBox([x + sx * 0.16, 2.28, z], [0.22, 0.045, 0.045]);
            nb.appendOffsetCylinder(x + sx * 0.30, z, 2.15, 2.24, 0.10, 0.08, 12);
            nb.appendOffsetCylinder(x + sx * 0.30, z, 1.72, 1.80, 0.08, 0.10, 12);
        }
        this.nwyrLanternWood = nb.endPart(ns);
        ns = nb.beginPart();
        for (const [x, z] of kLants) {
            const sx = x < 0 ? 1 : -1;
            nb.appendOffsetCylinder(x + sx * 0.30, z, 1.80, 2.15, 0.165, 0.165, 14);
        }
        this.nwyrLanternGlow = nb.endPart(ns);
        this.nwyrMesh = this._makePosNormVAO(new Float32Array(nb.pos), new Uint32Array(nb.idx), gl.UNSIGNED_INT);

        // Dynamic soft bokeh snow VAO (GL_POINTS rendered with soft radial falloff shader)
        this.snowPosLife = new Float32Array(kSnowCount * 4);
        this.snowSizes = new Float32Array(kSnowCount);
        this.snowColors = new Float32Array(kSnowCount * 4);
        this.snowVAO = gl.createVertexArray();
        gl.bindVertexArray(this.snowVAO);
        this.snowPosVB = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.snowPosVB);
        gl.bufferData(gl.ARRAY_BUFFER, this.snowPosLife.byteLength, gl.DYNAMIC_DRAW);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 16, 0);
        this.snowSizeVB = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.snowSizeVB);
        gl.bufferData(gl.ARRAY_BUFFER, this.snowSizes.byteLength, gl.DYNAMIC_DRAW);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 4, 0);
        this.snowColVB = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.snowColVB);
        gl.bufferData(gl.ARRAY_BUFFER, this.snowColors.byteLength, gl.DYNAMIC_DRAW);
        gl.enableVertexAttribArray(2);
        gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 16, 0);

        // Dynamic lines VAO (pos3 + color4 = 28 bytes)
        this.lineVAO = gl.createVertexArray();
        gl.bindVertexArray(this.lineVAO);
        this.lineVB = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.lineVB);
        gl.bufferData(gl.ARRAY_BUFFER, this.lineData.byteLength, gl.DYNAMIC_DRAW);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);

        // Dynamic particles VAO (SoA buffers)
        this.particleVAO = gl.createVertexArray();
        gl.bindVertexArray(this.particleVAO);
        this.particlePosVB = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.particlePosVB);
        gl.bufferData(gl.ARRAY_BUFFER, this.particlesPosLife.byteLength, gl.DYNAMIC_DRAW);
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 16, 0);
        this.particleSizeVB = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.particleSizeVB);
        gl.bufferData(gl.ARRAY_BUFFER, this.particlesSize.byteLength, gl.DYNAMIC_DRAW);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 4, 0);
        this.particleColVB = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.particleColVB);
        gl.bufferData(gl.ARRAY_BUFFER, this.particlesColor.byteLength, gl.DYNAMIC_DRAW);
        gl.enableVertexAttribArray(2);
        gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 16, 0);

        // Empty VAO for fullscreen triangle passes
        this.emptyVAO = gl.createVertexArray();
        gl.bindVertexArray(null);
    }

    _initShadowTarget() {
        const gl = this.gl;
        this.shadowTex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.DEPTH_COMPONENT24, kShadowSize, kShadowSize, 0, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, null);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.NONE);

        this.shadowFBO = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFBO);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.shadowTex, 0);
        gl.drawBuffers([gl.NONE]);
        gl.readBuffer(gl.NONE);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }

    _initPostBuffers() {
        this.hdrFBO = null;
        this.hdrColorTex = null;
        this.hdrDepthTex = null;
        this.bloomFBA = null;
        this.bloomTexA = null;
        this.bloomFBB = null;
        this.bloomTexB = null;
        this.bloomW = 1;
        this.bloomH = 1;
    }

    _createColorTex(w, h, hdr) {
        const gl = this.gl;
        const tex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, tex);
        if (hdr && this.useHalfFloat) {
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
        } else {
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
        }
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        return tex;
    }

    _rebuildRenderTargets(w, h) {
        const gl = this.gl;
        const del = (fbo, tex) => {
            if (fbo) gl.deleteFramebuffer(fbo);
            if (tex) gl.deleteTexture(tex);
        };
        del(this.hdrFBO, this.hdrColorTex);
        if (this.hdrDepthTex) gl.deleteTexture(this.hdrDepthTex);
        del(this.bloomFBA, this.bloomTexA);
        del(this.bloomFBB, this.bloomTexB);
        del(this.ldrFBO, this.ldrColorTex);

        const tryBuild = (useHdr) => {
            this.hdrColorTex = this._createColorTex(w, h, useHdr);
            this.hdrDepthTex = gl.createTexture();
            gl.bindTexture(gl.TEXTURE_2D, this.hdrDepthTex);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.DEPTH_COMPONENT24, w, h, 0, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, null);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.NONE);

            this.hdrFBO = gl.createFramebuffer();
            gl.bindFramebuffer(gl.FRAMEBUFFER, this.hdrFBO);
            gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.hdrColorTex, 0);
            gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.hdrDepthTex, 0);
            return gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
        };

        if (!tryBuild(this.useHalfFloat)) {
            this.useHalfFloat = false;
            gl.deleteFramebuffer(this.hdrFBO);
            gl.deleteTexture(this.hdrColorTex);
            gl.deleteTexture(this.hdrDepthTex);
            if (!tryBuild(false)) {
                throw new Error('Failed to create offscreen HDR/LDR framebuffer.');
            }
        }

        this.bloomW = Math.max(1, (w / 4) | 0);
        this.bloomH = Math.max(1, (h / 4) | 0);
        this.bloomTexA = this._createColorTex(this.bloomW, this.bloomH, this.useHalfFloat);
        this.bloomFBA = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.bloomFBA);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.bloomTexA, 0);

        this.bloomTexB = this._createColorTex(this.bloomW, this.bloomH, this.useHalfFloat);
        this.bloomFBB = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.bloomFBB);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.bloomTexB, 0);

        this.ldrColorTex = this._createColorTex(w, h, false);
        this.ldrFBO = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.ldrFBO);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.ldrColorTex, 0);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }

    resize(cssWidth, cssHeight, dpr) {
        const cappedDpr = Math.min(dpr || 1, 2);
        const w = Math.max(64, Math.round(cssWidth * cappedDpr));
        const h = Math.max(64, Math.round(cssHeight * cappedDpr));
        if (w === this.width && h === this.height && this.hdrFBO) return;
        this.width = w;
        this.height = h;
        this.canvas.width = w;
        this.canvas.height = h;
        this._rebuildRenderTargets(w, h);
    }

    async loadAssets(onProgress) {
        const fetchBuf = async (url) => {
            const r = await fetch(url, { cache: 'no-store' });
            if (!r.ok) throw new Error(`Failed to fetch ${url}: ${r.status}`);
            return r.arrayBuffer();
        };
        if (onProgress) onProgress('Loading human mesh & PBR atlases...');
        const vq = '?v=2.14.5';
        const [meshBuf, atlasBuf, normalBuf, ormBuf] = await Promise.all([
            fetchBuf('/assets/models/human_mesh.bin' + vq),
            fetchBuf('/assets/models/human_atlas.bin' + vq),
            fetchBuf('/assets/models/human_normal.bin' + vq),
            fetchBuf('/assets/models/human_orm.bin' + vq),
        ]);
        this._uploadSkinnedMesh(meshBuf);
        this.atlasTex = this._uploadHpt1Texture(atlasBuf, true);
        this.normalTex = this._uploadHpt1Texture(normalBuf, false);
        this.ormTex = this._uploadHpt1Texture(ormBuf, false);
        this.ready = true;
    }

    _uploadSkinnedMesh(buf) {
        const gl = this.gl;
        const dv = new DataView(buf);
        const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
        if (magic !== 'HPM1') throw new Error('Invalid human_mesh.bin magic: ' + magic);
        const vertCount = dv.getUint32(4, true);
        const idxCount = dv.getUint32(8, true);

        const invBindOffset = 12;
        for (let bi = 0; bi < kBoneCount; ++bi) {
            this.invBind[bi] = new Float32Array(buf, invBindOffset + bi * 64, 16);
            this.bindPosArr[bi * 3 + 0] = -this.invBind[bi][12];
            this.bindPosArr[bi * 3 + 1] = -this.invBind[bi][13];
            this.bindPosArr[bi * 3 + 2] = -this.invBind[bi][14];
        }
        const vertOffset = 12 + kBoneCount * 64; // 1036
        const stride = 84;
        const vertBytes = new Uint8Array(buf, vertOffset, vertCount * stride);
        const idxOffset = vertOffset + vertCount * stride;
        const idxArr = new Uint32Array(buf.slice(idxOffset, idxOffset + idxCount * 4));

        this.skinVAO = gl.createVertexArray();
        gl.bindVertexArray(this.skinVAO);
        this.skinVB = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, this.skinVB);
        gl.bufferData(gl.ARRAY_BUFFER, vertBytes, gl.STATIC_DRAW);

        // SkinnedVertex (84 B): pos(0), normal(12), colorRough(24), joints u32x4(40), weights(56), sss(72), uv(76)
        gl.enableVertexAttribArray(0);
        gl.vertexAttribPointer(0, 3, gl.FLOAT, false, stride, 0);
        gl.enableVertexAttribArray(1);
        gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride, 12);
        gl.enableVertexAttribArray(2);
        gl.vertexAttribPointer(2, 4, gl.FLOAT, false, stride, 24);
        gl.enableVertexAttribArray(3);
        gl.vertexAttribIPointer(3, 4, gl.UNSIGNED_INT, stride, 40);
        gl.enableVertexAttribArray(4);
        gl.vertexAttribPointer(4, 4, gl.FLOAT, false, stride, 56);
        gl.enableVertexAttribArray(5);
        gl.vertexAttribPointer(5, 1, gl.FLOAT, false, stride, 72);
        gl.enableVertexAttribArray(6);
        gl.vertexAttribPointer(6, 2, gl.FLOAT, false, stride, 76);

        this.skinIB = gl.createBuffer();
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.skinIB);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idxArr, gl.STATIC_DRAW);
        gl.bindVertexArray(null);

        this.skinIndexCount = idxCount;
    }

    _uploadHpt1Texture(buf, isSrgb) {
        const gl = this.gl;
        const dv = new DataView(buf);
        const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
        if (magic !== 'HPT1') throw new Error('Invalid HPT1 texture magic: ' + magic);
        const w = dv.getUint32(4, true);
        const h = dv.getUint32(8, true);
        const pixels = new Uint8Array(buf, 12, w * h * 4);

        const tex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
        gl.texImage2D(gl.TEXTURE_2D, 0, isSrgb ? gl.SRGB8_ALPHA8 : gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
        gl.generateMipmap(gl.TEXTURE_2D);
        return tex;
    }

    // --- Particle Pool (exact match to ParticleSystem.cpp) ---
    _rand01() {
        let x = this.rng;
        x ^= (x << 13) >>> 0;
        x ^= x >>> 17;
        x ^= (x << 5) >>> 0;
        this.rng = x >>> 0;
        return (this.rng & 0x00FFFFFF) / 0x01000000;
    }

    emitParticles(events) {
        if (!events || events.length === 0) return;
        this.particleActiveTimer = 1.05;
        for (const e of events) {
            const burst = e.type === 1 ? 28 : 18;
            const imp = clamp(e.impulse, 0.3, 2.5);
            for (let i = 0; i < burst; ++i) {
                const idx = this.particleCursor;
                this.particleCursor = (idx + 1) % kMaxParticles;
                const ang = this._rand01() * 2 * PI;
                const spd = (0.6 + 1.8 * this._rand01()) * imp;
                const o4 = idx * 4, o3 = idx * 3;
                this.particlesPosLife[o4 + 0] = e.pos[0] + (this._rand01() - 0.5) * 0.14;
                this.particlesPosLife[o4 + 1] = e.pos[1] + 0.03;
                this.particlesPosLife[o4 + 2] = e.pos[2] + (this._rand01() - 0.5) * 0.14;
                this.particlesPosLife[o4 + 3] = 0.35 + 0.55 * this._rand01();
                this.particlesVel[o3 + 0] = Math.cos(ang) * spd + e.normal[0] * 0.8;
                this.particlesVel[o3 + 1] = (0.8 + 1.6 * this._rand01()) * (e.type === 1 ? 1.4 : 0.7);
                this.particlesVel[o3 + 2] = Math.sin(ang) * spd + e.normal[2] * 0.8;
                if (e.type === 1) {
                    this.particlesSize[idx] = 0.16 + 0.12 * this._rand01();
                    this.particlesColor[o4 + 0] = 2.4; this.particlesColor[o4 + 1] = 1.3; this.particlesColor[o4 + 2] = 0.35; this.particlesColor[o4 + 3] = 1.0;
                } else if (e.type === 2) {
                    this.particlesSize[idx] = 0.28 + 0.18 * this._rand01();
                    this.particlesColor[o4 + 0] = 0.65; this.particlesColor[o4 + 1] = 0.90; this.particlesColor[o4 + 2] = 1.15; this.particlesColor[o4 + 3] = 0.65;
                } else {
                    this.particlesSize[idx] = 0.22 + 0.14 * this._rand01();
                    this.particlesColor[o4 + 0] = 0.72; this.particlesColor[o4 + 1] = 0.68; this.particlesColor[o4 + 2] = 0.62; this.particlesColor[o4 + 3] = 0.55;
                }
            }
        }
    }

    _stepParticles(dt) {
        if (this.particleActiveTimer <= 0) return;
        this.particleActiveTimer = Math.max(0, this.particleActiveTimer - dt);
        for (let i = 0; i < kMaxParticles; ++i) {
            const o4 = i * 4;
            let life = this.particlesPosLife[o4 + 3];
            if (life <= 0) continue;
            life -= dt;
            this.particlesPosLife[o4 + 3] = life;
            if (life <= 0) continue;
            const o3 = i * 3;
            this.particlesVel[o3 + 1] -= 9.81 * dt * 0.45;
            this.particlesPosLife[o4 + 0] += this.particlesVel[o3 + 0] * dt;
            this.particlesPosLife[o4 + 1] += this.particlesVel[o3 + 1] * dt;
            this.particlesPosLife[o4 + 2] += this.particlesVel[o3 + 2] * dt;
            if (this.particlesPosLife[o4 + 1] < 0.02) {
                this.particlesPosLife[o4 + 1] = 0.02;
                this.particlesVel[o3 + 1] *= -0.3;
                this.particlesVel[o3 + 0] *= 0.85;
                this.particlesVel[o3 + 2] *= 0.85;
            }
            this.particlesColor[o4 + 3] = clamp(life * 1.2, 0.0, 1.0);
        }
        const gl = this.gl;
        gl.bindBuffer(gl.ARRAY_BUFFER, this.particlePosVB);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.particlesPosLife);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.particleSizeVB);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.particlesSize);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.particleColVB);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.particlesColor);
    }

    // --- Line Geometry (Target beacon, lock-on ring + chevron, X-Ray COM & support polygon) ---
    _pushLine(ax, ay, az, bx, by, bz, r, g, b, a) {
        if (this.lineVertCount + 2 > kMaxLineVerts) return;
        let o = this.lineVertCount * 7;
        const d = this.lineData;
        d[o++] = ax; d[o++] = ay; d[o++] = az; d[o++] = r; d[o++] = g; d[o++] = b; d[o++] = a;
        d[o++] = bx; d[o++] = by; d[o++] = bz; d[o++] = r; d[o++] = g; d[o++] = b; d[o++] = a;
        this.lineVertCount += 2;
    }

    _pushCircle(cx, cy, cz, radius, r, g, b, a, segs = 32) {
        for (let i = 0; i < segs; ++i) {
            const a0 = (2 * PI * i) / segs;
            const a1 = (2 * PI * (i + 1)) / segs;
            this._pushLine(
                cx + Math.cos(a0) * radius, cy, cz + Math.sin(a0) * radius,
                cx + Math.cos(a1) * radius, cy, cz + Math.sin(a1) * radius,
                r, g, b, a
            );
        }
    }

    _buildLines(snap, settings) {
        this.lineVertCount = 0;
        if (snap.targetActive) {
            const p = 0.5 + 0.5 * Math.sin(snap.targetPulse * 1.4);
            const tx = snap.targetPos[0], ty = 0.03, tz = snap.targetPos[2];
            this._pushCircle(tx, ty, tz, 0.34 + 0.32 * p, 0.20, 1.00, 1.00, 0.95, 36);
            this._pushCircle(tx, ty, tz, 0.18, 1.00, 0.92, 0.25, 1.00, 24);
            this._pushLine(tx, ty, tz, tx, 1.45, tz, 1.00, 0.95, 0.35, 0.35);
            const hy = 1.05 + 0.12 * p, hr = 0.12;
            this._pushLine(tx, hy + hr, tz, tx + hr, hy, tz, 1.0, 0.95, 0.25, 0.95);
            this._pushLine(tx + hr, hy, tz, tx, hy - hr, tz, 0.2, 1.0, 1.0, 0.95);
            this._pushLine(tx, hy - hr, tz, tx - hr, hy, tz, 1.0, 0.95, 0.25, 0.95);
            this._pushLine(tx - hr, hy, tz, tx, hy + hr, tz, 0.2, 1.0, 1.0, 0.95);
        }

        const simT = snap.simTime;
        for (const a of snap.agents) {
            if (a.id === settings.lockedAgentId) {
                const pulse = 0.5 + 0.5 * Math.sin(simT * 5.0);
                this._pushCircle(a.rootPos[0], 0.028, a.rootPos[2], 0.52, 1.00, 0.85, 0.18, 0.98, 36);
                this._pushCircle(a.rootPos[0], 0.028, a.rootPos[2], 0.64 + 0.06 * pulse, 0.20, 0.95, 1.00, 0.88, 36);
                const hx = a.chestCenter[0], hz = a.chestCenter[2];
                const hy = a.chestCenter[1] + 0.68 + 0.06 * pulse, r = 0.10;
                this._pushLine(hx, hy - r, hz, hx + r, hy + r, hz, 1.00, 0.86, 0.16, 1.00);
                this._pushLine(hx, hy - r, hz, hx - r, hy + r, hz, 1.00, 0.86, 0.16, 1.00);
                this._pushLine(hx - r, hy + r, hz, hx + r, hy + r, hz, 0.20, 0.95, 1.00, 0.95);
            }
            if (settings.xrayBlend > 0.05) {
                const alpha = settings.xrayBlend * 0.95;
                this._pushLine(a.comPos[0], a.comPos[1], a.comPos[2], a.comPos[0], 0.02, a.comPos[2], 1.0, 0.90, 0.20, alpha);
                if (a.leftFootGrounded) this._pushCircle(a.leftFoot[0], 0.025, a.leftFoot[2], 0.13, 0.20, 1.0, 0.55, alpha, 16);
                if (a.rightFootGrounded) this._pushCircle(a.rightFoot[0], 0.025, a.rightFoot[2], 0.13, 0.20, 1.0, 0.55, alpha, 16);
                if (a.leftFootGrounded && a.rightFootGrounded) {
                    this._pushLine(a.leftFoot[0], 0.025, a.leftFoot[2], a.rightFoot[0], 0.025, a.rightFoot[2], 0.15, 1.0, 0.65, alpha);
                }
            }
        }
        if (this.lineVertCount > 0) {
            const gl = this.gl;
            gl.bindBuffer(gl.ARRAY_BUFFER, this.lineVB);
            gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.lineData.subarray(0, this.lineVertCount * 7));
        }
    }

    findLockedAgent(snap, viewProj) {
        let bestId = -1, bestD2 = Infinity;
        for (const a of snap.agents) {
            const clip = m4TransformVec4(viewProj, [a.chestCenter[0], a.chestCenter[1], a.chestCenter[2], 1.0]);
            if (clip[3] <= 0.1) continue;
            const sx = (clip[0] / clip[3]) * 0.5 + 0.5;
            const sy = 0.5 - (clip[1] / clip[3]) * 0.5;
            const d2 = (sx - 0.5) * (sx - 0.5) + (sy - 0.5) * (sy - 0.5);
            if (d2 < bestD2) { bestD2 = d2; bestId = a.id; }
        }
        return bestId;
    }

    screenToGround(normX, normY, viewProj) {
        const inv = m4Invert(viewProj);
        if (!inv) return null;
        const ndcX = normX * 2.0 - 1.0;
        const ndcY = 1.0 - normY * 2.0; // WebGL2 Y-up NDC
        const pNear = m4TransformVec4(inv, [ndcX, ndcY, -1.0, 1.0]);
        const pFar  = m4TransformVec4(inv, [ndcX, ndcY,  1.0, 1.0]);
        if (Math.abs(pNear[3]) < 1e-5 || Math.abs(pFar[3]) < 1e-5) return null;
        const ro = [pNear[0] / pNear[3], pNear[1] / pNear[3], pNear[2] / pNear[3]];
        const rf = [pFar[0] / pFar[3], pFar[1] / pFar[3], pFar[2] / pFar[3]];
        const rd = v3Normalize(v3Sub(rf, ro), [0, -1, 0]);
        if (Math.abs(rd[1]) < 1e-4) return null;
        const t = -ro[1] / rd[1];
        if (t < 0 || t > 80) return null;
        return [ro[0] + rd[0] * t, 0, ro[2] + rd[2] * t];
    }

    _fillAgentBonePalette(a) {
        // Build rigid dual-quaternions representing bw * translate(-bindPos), plus per-bone non-uniform scale!
        const q = this.tmpQuat;
        for (let bi = 0; bi < kBoneCount; ++bi) {
            const bw = a.bones.subarray(bi * 16, (bi + 1) * 16);
            mat4ToQuat(bw, q);
            const qx = q[0], qy = q[1], qz = q[2], qw = q[3];
            const bx = this.bindPosArr[bi * 3 + 0];
            const by = this.bindPosArr[bi * 3 + 1];
            const bz = this.bindPosArr[bi * 3 + 2];
            // t_dq = bw.t - R * bindPos
            const rbx = bw[0] * bx + bw[4] * by + bw[8]  * bz;
            const rby = bw[1] * bx + bw[5] * by + bw[9]  * bz;
            const rbz = bw[2] * bx + bw[6] * by + bw[10] * bz;
            const tx = bw[12] - rbx;
            const ty = bw[13] - rby;
            const tz = bw[14] - rbz;
            // qd = 0.5 * (t_dq, 0) * (qx, qy, qz, qw)
            const o4 = bi * 4;
            this.boneQRArr[o4 + 0] = qx;
            this.boneQRArr[o4 + 1] = qy;
            this.boneQRArr[o4 + 2] = qz;
            this.boneQRArr[o4 + 3] = qw;
            this.boneQDArr[o4 + 0] = 0.5 * (qw * tx + (ty * qz - tz * qy));
            this.boneQDArr[o4 + 1] = 0.5 * (qw * ty + (tz * qx - tx * qz));
            this.boneQDArr[o4 + 2] = 0.5 * (qw * tz + (tx * qy - ty * qx));
            this.boneQDArr[o4 + 3] = -0.5 * (tx * qx + ty * qy + tz * qz);
            const s = computeBoneScale(a, bi);
            this.boneScaleArr[bi * 3 + 0] = s[0];
            this.boneScaleArr[bi * 3 + 1] = s[1];
            this.boneScaleArr[bi * 3 + 2] = s[2];
        }
    }

    renderFrame(snap, camPos, camTarget, viewProj, settings, dt) {
        if (!this.ready || !snap) return;
        const gl = this.gl;
        const xb = clamp(settings.xmasBlend, 0, 1);
        const nb = clamp(settings.nwyrBlend || 0, 0, 1);
        const lightDir = v3Normalize([0.48, 0.78, 0.40]);
        const shCenter = settings.locoMode === 2 ? [camTarget[0], 0.5, camTarget[2]] : [0, 0.5, 0];
        const shHalf = settings.locoMode === 2 ? 5.5 : 4.5;
        m4Ortho(-shHalf, shHalf, -shHalf, shHalf, 1.0, 26.0, this.lightProj);
        m4LookAt(v3Add(shCenter, v3Scale(lightDir, 12.0)), shCenter, [0, 1, 0], this.lightView);
        m4Mul(this.lightProj, this.lightView, this.lightVP);

        this._stepParticles(dt);
        this._buildLines(snap, settings);

        // 1) Shadow Map Pass (2048x2048) — unbind sampled textures to guarantee zero feedback loops
        for (let u = 0; u < 4; ++u) {
            gl.activeTexture(gl.TEXTURE0 + u);
            gl.bindTexture(gl.TEXTURE_2D, null);
        }
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowFBO);
        gl.viewport(0, 0, kShadowSize, kShadowSize);
        gl.enable(gl.DEPTH_TEST);
        gl.depthMask(true);
        gl.disable(gl.BLEND);
        gl.disable(gl.CULL_FACE);
        gl.clear(gl.DEPTH_BUFFER_BIT);

        gl.useProgram(this.pShadowSkin.prog);
        gl.uniformMatrix4fv(this.pShadowSkin.uLightVP, false, this.lightVP);
        gl.uniform3fv(this.pShadowSkin.uBindPos, this.bindPosArr);
        gl.bindVertexArray(this.skinVAO);
        for (const a of snap.agents) {
            this._fillAgentBonePalette(a);
            gl.uniform4fv(this.pShadowSkin.uBoneQR, this.boneQRArr);
            gl.uniform4fv(this.pShadowSkin.uBoneQD, this.boneQDArr);
            gl.uniform3fv(this.pShadowSkin.uBoneScale, this.boneScaleArr);
            gl.drawElements(gl.TRIANGLES, this.skinIndexCount, gl.UNSIGNED_INT, 0);
        }

        // Cast shadows from thrown balls too
        if (snap.balls.length > 0) {
            gl.useProgram(this.pShadowStatic.prog);
            gl.uniformMatrix4fv(this.pShadowStatic.uLightVP, false, this.lightVP);
            gl.bindVertexArray(this.sphereMesh.vao);
            for (const b of snap.balls) {
                m4FromTRS(b.pos, b.quat, [b.radius, b.radius, b.radius], this.tmpModelMat);
                gl.uniformMatrix4fv(this.pShadowStatic.uModel, false, this.tmpModelMat);
                gl.drawElements(gl.TRIANGLES, this.sphereMesh.count, this.sphereMesh.idxType, 0);
            }
        }

        // 2) HDR Main Pass
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.hdrFBO);
        gl.viewport(0, 0, this.width, this.height);
        gl.clearColor(
            lerp(lerp(0.045, 0.024, xb), 0.34, nb),
            lerp(lerp(0.06, 0.044, xb), 0.19, nb),
            lerp(lerp(0.09, 0.105, xb), 0.16, nb),
            1.0
        );
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

        // Studio cyclorama / XMAS twilight / NWYR Hatsuhinode sunrise sky
        gl.disable(gl.DEPTH_TEST);
        gl.depthMask(false);
        gl.useProgram(this.pSky.prog);
        gl.uniform1f(this.pSky.uXmas, xb);
        gl.uniform1f(this.pSky.uNwyr, nb);
        gl.bindVertexArray(this.emptyVAO);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        gl.enable(gl.DEPTH_TEST);
        gl.depthMask(true);

        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.shadowTex);

        // Floor
        gl.useProgram(this.pPbrXray.prog);
        gl.uniformMatrix4fv(this.pPbrXray.uViewProj, false, viewProj);
        gl.uniformMatrix4fv(this.pPbrXray.uLightVP, false, this.lightVP);
        gl.uniform4f(this.pPbrXray.uCamPosXray, camPos[0], camPos[1], camPos[2], settings.xrayBlend);
        gl.uniform4f(this.pPbrXray.uLightDirIce, lightDir[0], lightDir[1], lightDir[2], settings.iceBlend);
        gl.uniform4f(this.pPbrXray.uXmasParams, xb, snap.simTime, nb, 0);

        m4Translation(0, snap.eqVisualOffsetY, 0, this.tmpModelMat);
        gl.uniformMatrix4fv(this.pPbrXray.uModel, false, this.tmpModelMat);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.uniform1f(this.pPbrXray.uIsFloor, 1.0);
        gl.uniform4f(this.pPbrXray.uBaseColorRough, 0.15, 0.17, 0.21, 0.6);
        gl.uniform4f(this.pPbrXray.uParams, 0.05, -1.0, 1.0, 0.0);
        gl.bindVertexArray(this.floorMesh.vao);
        gl.drawArrays(gl.TRIANGLES, 0, 6);
        gl.disable(gl.BLEND);

        // Skinned Humans
        gl.useProgram(this.pPbrSkin.prog);
        gl.uniformMatrix4fv(this.pPbrSkin.uViewProj, false, viewProj);
        gl.uniformMatrix4fv(this.pPbrSkin.uLightVP, false, this.lightVP);
        gl.uniform4f(this.pPbrSkin.uCamPosXray, camPos[0], camPos[1], camPos[2], settings.xrayBlend);
        gl.uniform4f(this.pPbrSkin.uLightDirIce, lightDir[0], lightDir[1], lightDir[2], settings.iceBlend);
        gl.uniform4f(this.pPbrSkin.uXmasParams, xb, snap.simTime, nb, 0);
        gl.uniform3fv(this.pPbrSkin.uBindPos, this.bindPosArr);
        gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.atlasTex);
        gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, this.normalTex);
        gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, this.ormTex);
        gl.bindVertexArray(this.skinVAO);

        for (const a of snap.agents) {
            this._fillAgentBonePalette(a);
            const isLocked = a.id === settings.lockedAgentId;
            const boost = (isLocked ? 1.28 : 1.00) * lerp(1.0, 1.18, xb);
            gl.uniform4fv(this.pPbrSkin.uBoneQR, this.boneQRArr);
            gl.uniform4fv(this.pPbrSkin.uBoneQD, this.boneQDArr);
            gl.uniform3fv(this.pPbrSkin.uBoneScale, this.boneScaleArr);
            gl.uniform1fv(this.pPbrSkin.uMuscles, a.muscles);
            gl.uniform3f(
                this.pPbrSkin.uShirtTint,
                Math.min(1.25, a.shirtColor[0] * boost + (isLocked ? 0.14 : 0.0)),
                Math.min(1.25, a.shirtColor[1] * boost + (isLocked ? 0.10 : 0.0)),
                Math.min(1.25, a.shirtColor[2] * boost)
            );
            gl.drawElements(gl.TRIANGLES, this.skinIndexCount, gl.UNSIGNED_INT, 0);
        }

        // Christmas Mode: Bespoke Santa outfit + 11 pine trees + 8 bulb batches + rotating stars + 260 snowflakes
        gl.useProgram(this.pPbrXray.prog);
        gl.uniform1f(this.pPbrXray.uIsFloor, 0.0);
        if (xb > 0.02) {
            gl.bindVertexArray(this.santaMesh.vao);
            const drawPart = (range, model, col, rough, metal, sss) => {
                gl.uniformMatrix4fv(this.pPbrXray.uModel, false, model);
                gl.uniform4f(this.pPbrXray.uBaseColorRough, col[0], col[1], col[2], rough);
                gl.uniform4f(this.pPbrXray.uParams, metal, -1.0, 0.0, sss);
                gl.drawElements(gl.TRIANGLES, range.indexCount, this.santaMesh.idxType, range.firstIndex * 4);
            };
            const furCol = [0.94, 0.93, 0.91];
            const beltCol = [0.06, 0.055, 0.06];
            const goldCol = [1.35, 1.00, 0.24];

            if (xb > 0.15 && settings.xrayBlend < 0.55) {
                const boneMat = (a, bi) => {
                    const s = computeBoneScale(a, bi);
                    m4Scale(s[0], s[1], s[2], this.tmpScaleMat);
                    const out = new Float32Array(16);
                    m4Mul(a.bones.subarray(bi * 16, (bi + 1) * 16), this.tmpScaleMat, out);
                    return out;
                };
                for (const a of snap.agents) {
                    const isLocked = a.id === settings.lockedAgentId;
                    const hBoost = isLocked ? 1.24 : 1.06;
                    const hatCol = [
                        Math.min(1.22, a.shirtColor[0] * hBoost),
                        Math.min(1.22, a.shirtColor[1] * hBoost),
                        Math.min(1.22, a.shirtColor[2] * hBoost),
                    ];
                    const mHead = boneMat(a, kBoneHead);
                    const mChest = boneMat(a, kBoneChest);
                    const mSpine = boneMat(a, kBoneSpine);
                    const mPelvis = boneMat(a, kBonePelvis);
                    drawPart(this.santaHatCone, mHead, hatCol, 0.85, 0.0, 0.07);
                    drawPart(this.santaHeadFur, mHead, furCol, 0.92, 0.0, 0.14);
                    drawPart(this.santaChestFur, mChest, furCol, 0.92, 0.0, 0.14);
                    drawPart(this.santaPlacketSpine, mSpine, furCol, 0.92, 0.0, 0.12);
                    drawPart(this.santaBelt, mSpine, beltCol, 0.28, 0.15, 0.0);
                    drawPart(this.santaBuckle, mSpine, goldCol, 0.16, 0.92, 0.0);
                    drawPart(this.santaHem, mPelvis, furCol, 0.92, 0.0, 0.14);
                    drawPart(this.santaCuffR, boneMat(a, kBoneRForearm), furCol, 0.92, 0.0, 0.14);
                    drawPart(this.santaCuffL, boneMat(a, kBoneLForearm), furCol, 0.92, 0.0, 0.14);
                    drawPart(this.santaBootCuffR, boneMat(a, kBoneRShin), furCol, 0.92, 0.0, 0.14);
                    drawPart(this.santaBootCuffL, boneMat(a, kBoneLShin), furCol, 0.92, 0.0, 0.14);
                }
            }

            const floorY = snap.eqVisualOffsetY;
            const simT = snap.simTime;
            if (xb >= 0.99) {
                const fm = m4Translation(0, floorY, 0);
                drawPart(this.allTreesTrunk, fm, [0.16, 0.09, 0.05], 0.92, 0.0, 0.0);
                drawPart(this.allTreesFoliage, fm, [0.055, 0.21, 0.095], 0.82, 0.0, 0.08);
                drawPart(this.allTreesSnow, fm, [0.84, 0.89, 0.96], 0.86, 0.0, 0.12);
                for (let bi = 0; bi < 8; ++bi) {
                    const bc = kBulbCols[bi & 3];
                    const phase = (bi & 3) * 1.57 + ((bi >> 2) ? 3.14 : 0.0);
                    const tw = 0.65 + 0.35 * Math.sin(simT * 3.1 + phase);
                    drawPart(this.bulbBatches[bi], fm, [bc[0] * tw, bc[1] * tw, bc[2] * tw], 0.2, 0.0, -2.5);
                }
            } else {
                for (const tr of kTreesInit) {
                    const sc = tr.s * xb;
                    const tMat = m4FromTRS([tr.x, floorY, tr.z], quatFromAxisAngle([0, 1, 0], tr.yaw), [sc, sc, sc]);
                    drawPart(this.treeTrunk, tMat, [0.16, 0.09, 0.05], 0.92, 0.0, 0.0);
                    drawPart(this.treeFoliage, tMat, [0.055, 0.21, 0.095], 0.82, 0.0, 0.08);
                    drawPart(this.treeSnow, tMat, [0.84, 0.89, 0.96], 0.86, 0.0, 0.12);
                }
            }
            for (const tr of kTreesInit) {
                const sc = tr.s * xb;
                const sMat = m4FromTRS([tr.x, floorY + 3.60 * sc, tr.z], quatFromAxisAngle([0, 1, 0], tr.yaw + simT * 0.45), [sc, sc, sc]);
                const glow = (0.85 + 0.17 * Math.sin(simT * 2.5 + tr.x)) * xb;
                drawPart(this.starTop, sMat, [glow, 0.82 * glow, 0.26 * glow], 0.20, 0.8, -3.2);
            }

            // Soft circular bokeh snowflakes wrapped around camTarget (GL_POINTS via pParticle!)
            const wrapPos = (v, center, span) => {
                let d = (v - center + span * 0.5) % span;
                if (d < 0) d += span;
                return center - span * 0.5 + d;
            };
            for (let i = 0; i < kSnowCount; ++i) {
                const sd = this.snowSeeds[i];
                const sx = wrapPos(sd.rx + Math.sin(simT * 0.7 + sd.phase) * 0.45, camTarget[0], 14.0);
                const sz = wrapPos(sd.rz + Math.cos(simT * 0.6 + sd.phase * 1.3) * 0.45, camTarget[2], 14.0);
                let wy = (sd.ry - simT * sd.spd) % 7.0;
                if (wy < 0) wy += 7.0;
                const o4 = i * 4;
                this.snowPosLife[o4 + 0] = sx;
                this.snowPosLife[o4 + 1] = 0.15 + wy;
                this.snowPosLife[o4 + 2] = sz;
                this.snowPosLife[o4 + 3] = 1.0;
                this.snowSizes[i] = (0.14 + sd.sz * 3.8) * xb;
                this.snowColors[o4 + 0] = 0.92 * xb;
                this.snowColors[o4 + 1] = 0.96 * xb;
                this.snowColors[o4 + 2] = 1.08 * xb;
                this.snowColors[o4 + 3] = 0.78 * xb;
            }
            gl.bindBuffer(gl.ARRAY_BUFFER, this.snowPosVB);
            gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.snowPosLife);
            gl.bindBuffer(gl.ARRAY_BUFFER, this.snowSizeVB);
            gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.snowSizes);
            gl.bindBuffer(gl.ARRAY_BUFFER, this.snowColVB);
            gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.snowColors);
            gl.enable(gl.BLEND);
            gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
            gl.depthMask(false);
            gl.useProgram(this.pParticle.prog);
            gl.uniformMatrix4fv(this.pParticle.uViewProj, false, viewProj);
            gl.uniform1f(this.pParticle.uPixelScale, Math.min(340, this.height * 0.42));
            gl.bindVertexArray(this.snowVAO);
            gl.drawArrays(gl.POINTS, 0, kSnowCount);
            gl.depthMask(true);
            gl.disable(gl.BLEND);
            gl.useProgram(this.pPbrXray.prog);
        }

        // New Year (NWYR) Mode: Kimono + Haori + Torii + Kadomatsu + Glowing Lanterns + Hatsuhinode + Gold/Sakura Confetti!
        if (nb > 0.02 && this.nwyrMesh) {
            gl.bindVertexArray(this.nwyrMesh.vao);
            const drawN = (range, model, col, rough, metal, sss) => {
                gl.uniformMatrix4fv(this.pPbrXray.uModel, false, model);
                gl.uniform4f(this.pPbrXray.uBaseColorRough, col[0], col[1], col[2], rough);
                gl.uniform4f(this.pPbrXray.uParams, metal, -1.0, 0.0, sss);
                gl.drawElements(gl.TRIANGLES, range.indexCount, this.nwyrMesh.idxType, range.firstIndex * 4);
            };
            const haoriCol = [0.085, 0.105, 0.165];
            const whiteCol = [0.94, 0.93, 0.90];
            const goldCol = [0.92, 0.70, 0.24];
            const obiCol = [0.58, 0.15, 0.12];
            const vermCol = [0.82, 0.18, 0.11];
            if (nb > 0.15 && settings.xrayBlend < 0.55) {
                const boneMat = (a, bi) => {
                    const s = computeBoneScale(a, bi);
                    m4Scale(s[0], s[1], s[2], this.tmpScaleMat);
                    const out = new Float32Array(16);
                    m4Mul(a.bones.subarray(bi * 16, (bi + 1) * 16), this.tmpScaleMat, out);
                    return out;
                };
                for (const a of snap.agents) {
                    const kimCol = [a.shirtColor[0] * 0.72, a.shirtColor[1] * 0.72, a.shirtColor[2] * 0.72];
                    const kimLo = [a.shirtColor[0] * 0.58, a.shirtColor[1] * 0.58, a.shirtColor[2] * 0.58];
                    const mPel = boneMat(a, kBonePelvis);
                    const mSpi = boneMat(a, kBoneSpine);
                    const mCh = boneMat(a, kBoneChest);
                    drawN(this.nwyrHaneri, mCh, whiteCol, 0.72, 0.0, 0.05);
                    drawN(this.nwyrKimonoCollarR, mCh, kimCol, 0.68, 0.0, 0.04);
                    drawN(this.nwyrKimonoCollarL, mCh, kimCol, 0.68, 0.0, 0.04);
                    drawN(this.nwyrKimonoChest, mCh, kimCol, 0.68, 0.0, 0.04);
                    drawN(this.nwyrKimonoSpine, mSpi, kimCol, 0.68, 0.0, 0.04);
                    drawN(this.nwyrKimonoPelvis, mPel, kimCol, 0.68, 0.0, 0.04);
                    drawN(this.nwyrHaoriChest, mCh, haoriCol, 0.60, 0.08, 0.03);
                    drawN(this.nwyrHaoriSpine, mSpi, haoriCol, 0.60, 0.08, 0.03);
                    drawN(this.nwyrHaoriPelvis, mPel, haoriCol, 0.60, 0.08, 0.03);
                    drawN(this.nwyrHaoriTrim, mCh, goldCol, 0.28, 0.85, 0.0);
                    drawN(this.nwyrHaoriTrimS, mSpi, goldCol, 0.28, 0.85, 0.0);
                    drawN(this.nwyrHaoriTrimP, mPel, goldCol, 0.28, 0.85, 0.0);
                    drawN(this.nwyrHaoriHimo, mCh, [0.95, 0.86, 0.56], 0.42, 0.25, 0.0);
                    drawN(this.nwyrObi, mSpi, obiCol, 0.55, 0.12, 0.02);
                    drawN(this.nwyrObiGold, mSpi, goldCol, 0.25, 0.85, 0.0);
                    drawN(this.nwyrSleeveR, boneMat(a, kBoneRUpperArm), haoriCol, 0.62, 0.06, 0.02);
                    drawN(this.nwyrSleeveL, boneMat(a, kBoneLUpperArm), haoriCol, 0.62, 0.06, 0.02);
                    drawN(this.nwyrThighR, boneMat(a, kBoneRThigh), kimLo, 0.68, 0.04, 0.02);
                    drawN(this.nwyrThighL, boneMat(a, kBoneLThigh), kimLo, 0.68, 0.04, 0.02);
                    drawN(this.nwyrShinR, boneMat(a, kBoneRShin), kimLo, 0.68, 0.04, 0.02);
                    drawN(this.nwyrShinL, boneMat(a, kBoneLShin), kimLo, 0.68, 0.04, 0.02);
                    drawN(this.nwyrTabiR, boneMat(a, kBoneRFoot), whiteCol, 0.80, 0.0, 0.04);
                    drawN(this.nwyrTabiL, boneMat(a, kBoneLFoot), whiteCol, 0.80, 0.0, 0.04);
                    drawN(this.nwyrZoriR, boneMat(a, kBoneRFoot), vermCol, 0.55, 0.0, 0.02);
                    drawN(this.nwyrZoriL, boneMat(a, kBoneLFoot), vermCol, 0.55, 0.0, 0.02);
                }
            }
            const floorY = snap.eqVisualOffsetY;
            const simT = snap.simTime;
            const sMat = m4FromTRS([0, floorY, 0], [0, 0, 0, 1], [1, nb, 1]);
            drawN(this.nwyrToriiRed, sMat, vermCol, 0.34, 0.12, 0.0);
            drawN(this.nwyrToriiDark, sMat, [0.14, 0.14, 0.16], 0.58, 0.18, 0.0);
            drawN(this.nwyrToriiGold, sMat, goldCol, 0.24, 0.88, 0.0);
            drawN(this.nwyrToriiWhite, sMat, whiteCol, 0.88, 0.0, 0.06);
            drawN(this.nwyrKadoStraw, sMat, [0.68, 0.54, 0.30], 0.90, 0.0, 0.0);
            drawN(this.nwyrKadoRope, sMat, [0.20, 0.14, 0.09], 0.92, 0.0, 0.0);
            drawN(this.nwyrKadoBamboo, sMat, [0.16, 0.52, 0.20], 0.42, 0.0, 0.08);
            drawN(this.nwyrKadoPine, sMat, [0.06, 0.24, 0.10], 0.82, 0.0, 0.06);
            drawN(this.nwyrKadoPlumRed, sMat, [0.92, 0.26, 0.30], 0.45, 0.0, 0.12);
            drawN(this.nwyrKadoPlumWht, sMat, [0.96, 0.90, 0.88], 0.45, 0.0, 0.12);
            drawN(this.nwyrLanternWood, sMat, [0.14, 0.10, 0.08], 0.84, 0.0, 0.0);
            const lGlow = (0.90 + 0.10 * Math.sin(simT * 2.3)) * nb;
            drawN(this.nwyrLanternGlow, sMat, [1.15 * lGlow, 0.56 * lGlow, 0.22 * lGlow], 0.2, 0.0, -2.5);

            // Distant Hatsuhinode (First Sunrise) glowing disk behind Torii gate!
            gl.bindVertexArray(this.sphereMesh.vao);
            m4FromTRS([0, floorY + 2.15 * nb, -18.5], [0, 0, 0, 1], [1.80 * nb, 1.80 * nb, 0.5 * nb], this.tmpModelMat);
            gl.uniformMatrix4fv(this.pPbrXray.uModel, false, this.tmpModelMat);
            gl.uniform4f(this.pPbrXray.uBaseColorRough, 1.45 * nb, 0.68 * nb, 0.26 * nb, 0.2);
            gl.uniform4f(this.pPbrXray.uParams, 0.0, -1.0, 0.0, -2.8);
            gl.drawElements(gl.TRIANGLES, this.sphereMesh.count, this.sphereMesh.idxType, 0);

            // Drifting gold-leaf, plum/sakura petals & red/white confetti!
            const wrapPos = (v, center, span) => {
                let d = (v - center + span * 0.5) % span;
                if (d < 0) d += span;
                return center - span * 0.5 + d;
            };
            const pal = [
                [1.45, 1.15, 0.34], // Gold leaf
                [1.12, 0.62, 0.72], // Sakura/plum petal
                [1.18, 0.25, 0.20], // Vermilion
                [1.00, 0.96, 0.90], // Crisp white
            ];
            for (let i = 0; i < kSnowCount; ++i) {
                const sd = this.snowSeeds[i];
                const sx = wrapPos(sd.rx + Math.sin(simT * 0.85 + sd.phase) * 0.65, camTarget[0], 14.0);
                const sz = wrapPos(sd.rz + Math.cos(simT * 0.72 + sd.phase * 1.4) * 0.55, camTarget[2], 14.0);
                let wy = (sd.ry - simT * (sd.spd * 0.82)) % 7.0;
                if (wy < 0) wy += 7.0;
                const o4 = i * 4;
                const pc = pal[i & 3];
                this.snowPosLife[o4 + 0] = sx;
                this.snowPosLife[o4 + 1] = 0.15 + wy;
                this.snowPosLife[o4 + 2] = sz;
                this.snowPosLife[o4 + 3] = 1.0;
                this.snowSizes[i] = (0.16 + sd.sz * 4.4) * nb;
                this.snowColors[o4 + 0] = pc[0] * nb;
                this.snowColors[o4 + 1] = pc[1] * nb;
                this.snowColors[o4 + 2] = pc[2] * nb;
                this.snowColors[o4 + 3] = 0.86 * nb;
            }
            gl.bindBuffer(gl.ARRAY_BUFFER, this.snowPosVB);
            gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.snowPosLife);
            gl.bindBuffer(gl.ARRAY_BUFFER, this.snowSizeVB);
            gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.snowSizes);
            gl.bindBuffer(gl.ARRAY_BUFFER, this.snowColVB);
            gl.bufferSubData(gl.ARRAY_BUFFER, 0, this.snowColors);
            gl.enable(gl.BLEND);
            gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
            gl.depthMask(false);
            gl.useProgram(this.pParticle.prog);
            gl.uniformMatrix4fv(this.pParticle.uViewProj, false, viewProj);
            gl.uniform1f(this.pParticle.uPixelScale, Math.min(340, this.height * 0.42));
            gl.bindVertexArray(this.snowVAO);
            gl.drawArrays(gl.POINTS, 0, kSnowCount);
            gl.depthMask(true);
            gl.disable(gl.BLEND);
            gl.useProgram(this.pPbrXray.prog);
        }

        // Thrown Balls (orange-gold HDR)
        if (snap.balls.length > 0) {
            gl.bindVertexArray(this.sphereMesh.vao);
            gl.uniform1f(this.pPbrXray.uIsFloor, 0.0);
            gl.uniform4f(this.pPbrXray.uBaseColorRough, 1.85, 0.48, 0.16, 0.24);
            gl.uniform4f(this.pPbrXray.uParams, 0.35, -1.0, 0.0, 0.0);
            for (const b of snap.balls) {
                m4FromTRS(b.pos, b.quat, [b.radius, b.radius, b.radius], this.tmpModelMat);
                gl.uniformMatrix4fv(this.pPbrXray.uModel, false, this.tmpModelMat);
                gl.drawElements(gl.TRIANGLES, this.sphereMesh.count, this.sphereMesh.idxType, 0);
            }
        }

        // Lines (target beacon, double lock-on ring + chevron, X-Ray COM & support polygon)
        if (this.lineVertCount > 0) {
            gl.enable(gl.BLEND);
            gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
            gl.depthMask(false);
            gl.useProgram(this.pLine.prog);
            gl.uniformMatrix4fv(this.pLine.uViewProj, false, viewProj);
            gl.bindVertexArray(this.lineVAO);
            gl.drawArrays(gl.LINES, 0, this.lineVertCount);
            gl.depthMask(true);
            gl.disable(gl.BLEND);
        }

        // Particles (additive soft sprites)
        if (this.particleActiveTimer > 0) {
            gl.enable(gl.BLEND);
            gl.blendFunc(gl.ONE, gl.ONE);
            gl.depthMask(false);
            gl.useProgram(this.pParticle.prog);
            gl.uniformMatrix4fv(this.pParticle.uViewProj, false, viewProj);
            gl.uniform1f(this.pParticle.uPixelScale, Math.min(340, this.height * 0.42));
            gl.bindVertexArray(this.particleVAO);
            gl.drawArrays(gl.POINTS, 0, kMaxParticles);
            gl.depthMask(true);
            gl.disable(gl.BLEND);
        }

        // 3) Quarter-res Bloom Bright Extract -> A
        gl.disable(gl.DEPTH_TEST);
        gl.depthMask(false);
        gl.bindVertexArray(this.emptyVAO);
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.bloomFBA);
        gl.viewport(0, 0, this.bloomW, this.bloomH);
        gl.useProgram(this.pBright.prog);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, this.hdrColorTex);
        gl.drawArrays(gl.TRIANGLES, 0, 3);

        // 4) Separable Gaussian Blur H (A->B) & V (B->A)
        gl.useProgram(this.pBlur.prog);
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.bloomFBB);
        gl.bindTexture(gl.TEXTURE_2D, this.bloomTexA);
        gl.uniform2f(this.pBlur.uDir, 1.0 / this.bloomW, 0.0);
        gl.drawArrays(gl.TRIANGLES, 0, 3);

        gl.bindFramebuffer(gl.FRAMEBUFFER, this.bloomFBA);
        gl.bindTexture(gl.TEXTURE_2D, this.bloomTexB);
        gl.uniform2f(this.pBlur.uDir, 0.0, 1.0 / this.bloomH);
        gl.drawArrays(gl.TRIANGLES, 0, 3);

        // 5) Composite (DoF + Bloom + ACES Filmic + vignette + slow-mo + gamma) -> LDR buffer
        gl.bindFramebuffer(gl.FRAMEBUFFER, this.ldrFBO);
        gl.viewport(0, 0, this.width, this.height);
        gl.useProgram(this.pComp.prog);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.hdrColorTex);
        gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.bloomTexA);
        gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, this.hdrDepthTex);
        gl.uniform4f(this.pComp.uParams, settings.focusDepth, settings.slowMoBlend, 1.05, 1.0);
        gl.uniform2f(this.pComp.uInvRes, 1.0 / this.width, 1.0 / this.height);
        gl.drawArrays(gl.TRIANGLES, 0, 3);

        // 6) Crisp single-pass FXAA -> screen
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.viewport(0, 0, this.width, this.height);
        gl.useProgram(this.pFxaa.prog);
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.ldrColorTex);
        gl.uniform2f(this.pFxaa.uInvRes, 1.0 / this.width, 1.0 / this.height);
        gl.drawArrays(gl.TRIANGLES, 0, 3);

        gl.bindVertexArray(null);
    }
}
