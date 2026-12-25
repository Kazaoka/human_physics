#version 450

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inShadowCoord;
layout(location = 3) flat in float inMuscleIdx;
layout(location = 4) flat in float inIsFloor;

layout(set = 0, binding = 0) uniform SceneUBO {
    mat4 viewProj;
    mat4 lightVP;
    vec4 camPos_xray;
    vec4 lightDir_ice;
    vec4 time_quake;
    vec4 xmas_params;
} ubo;

layout(set = 0, binding = 1) readonly buffer MuscleSSBO {
    float activations[];
} muscles;

layout(set = 0, binding = 2) uniform sampler2DShadow shadowMap;

layout(push_constant) uniform Push {
    mat4 model;
    vec4 baseColor_rough;
    vec4 params; // x = metallic, y = muscleIndex, z = isFloor, w = sssAmount
} pc;

layout(location = 0) out vec4 outColor;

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

float calcShadow(vec4 sc, float ndl) {
    vec3 proj = sc.xyz / max(sc.w, 1e-5);
    vec2 uv = proj.xy * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || proj.z < 0.0 || proj.z > 1.0) {
        return 1.0;
    }
    float bias = max(0.0020 * (1.0 - ndl), 0.0007);
    // 4-tap bilinear hardware PCF (55% fewer shadow fetches across full-screen floor!)
    const vec2 h = vec2(0.5 / 1024.0);
    float d = proj.z - bias;
    return 0.25 * (
        texture(shadowMap, vec3(uv + vec2(-h.x, -h.y), d)) +
        texture(shadowMap, vec3(uv + vec2( h.x, -h.y), d)) +
        texture(shadowMap, vec3(uv + vec2(-h.x,  h.y), d)) +
        texture(shadowMap, vec3(uv + vec2( h.x,  h.y), d))
    );
}

void main() {
    float sss = pc.params.w;
    // Early-out unlit HDR emissive bypass (skips shadow PCF fetches, GGX BRDF, SSS, ambient on 381 bulbs/stars/flakes!)
    if (sss < -0.5) {
        outColor = vec4(pc.baseColor_rough.rgb * (-sss), 1.0);
        return;
    }

    vec3 N = normalize(inNormal);
    vec3 V = normalize(ubo.camPos_xray.xyz - inWorldPos);
    vec3 L = normalize(ubo.lightDir_ice.xyz);
    vec3 H = normalize(V + L);

    vec3 albedo = pc.baseColor_rough.rgb;
    float roughness = clamp(pc.baseColor_rough.a, 0.05, 1.0);
    float metallic = clamp(pc.params.x, 0.0, 1.0);

    float xmas = clamp(ubo.xmas_params.x, 0.0, 1.0);
    if (inIsFloor > 0.5) {
        // Procedural studio stage floor (blends to glistening moonlight snow field in Christmas mode!)
        float ice = ubo.lightDir_ice.w;
        vec2 g1 = abs(fract(inWorldPos.xz - 0.5) - 0.5) / max(fwidth(inWorldPos.xz), vec2(1e-4));
        float line1 = 1.0 - clamp(min(g1.x, g1.y), 0.0, 1.0);
        vec2 g5 = abs(fract(inWorldPos.xz * 0.2 - 0.5) - 0.5) / max(fwidth(inWorldPos.xz * 0.2), vec2(1e-4));
        float line5 = 1.0 - clamp(min(g5.x, g5.y), 0.0, 1.0);
        float noise = fract(sin(dot(floor(inWorldPos.xz * 12.0), vec2(12.9898, 78.233))) * 43758.5453);
        vec3 baseFloor = mix(vec3(0.11, 0.12, 0.15), vec3(0.28, 0.52, 0.72), ice);
        vec3 gridCol = mix(vec3(0.24, 0.30, 0.42), vec3(0.65, 0.90, 1.00), ice);
        float distFade = exp(-0.012 * dot(inWorldPos.xz, inWorldPos.xz));
        albedo = baseFloor + gridCol * (0.28 * line1 + 0.55 * line5) * distFade;
        roughness = mix(0.62 + 0.14 * (noise - 0.5), 0.10 + 0.06 * noise, ice);
        metallic = mix(0.05, 0.18, ice);

        if (xmas > 0.01) {
            // Soft undulating snow drift tone + delicate sparkling ice crystals!
            float drift = 0.5 + 0.5 * sin(inWorldPos.x * 0.45) * cos(inWorldPos.z * 0.42);
            vec3 snowCol = mix(vec3(0.56, 0.64, 0.78), vec3(0.76, 0.83, 0.93), drift);
            snowCol = mix(snowCol, vec3(0.32, 0.58, 0.82), ice * 0.75);
            float frost = smoothstep(0.968, 0.999, fract(sin(dot(floor(inWorldPos.xz * 28.0), vec2(41.13, 97.71))) * 15731.743));
            float tw = 0.5 + 0.5 * sin(ubo.xmas_params.y * 3.8 + noise * 25.0);
            snowCol += vec3(0.85, 0.92, 1.25) * frost * tw * 0.85 * distFade;
            snowCol += vec3(0.18, 0.24, 0.36) * line5 * 0.22 * distFade;
            albedo = mix(albedo, snowCol, xmas);
            roughness = mix(roughness, mix(0.78 + 0.12 * (noise - 0.5), 0.12 + 0.05 * noise, ice), xmas);
        }
    }

    float NdotL = max(dot(N, L), 0.0);
    float NdotV = max(dot(N, V), 0.0);
    float shadow = calcShadow(inShadowCoord, NdotL);

    vec3 keyCol = mix(vec3(2.8, 2.65, 2.45), vec3(2.90, 2.45, 1.98), xmas);
    vec3 F0 = mix(vec3(0.04), albedo, metallic);
    float fh = 1.0 - max(dot(H, V), 0.0);
    float fh2 = fh * fh;
    vec3 F = F0 + (1.0 - F0) * (fh2 * fh2 * fh);
    float D = distributionGGX(N, H, roughness);
    float G = geometrySchlickGGX(NdotV, roughness) * geometrySchlickGGX(NdotL, roughness);
    vec3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-4);
    vec3 kD = (1.0 - F) * (1.0 - metallic);
    vec3 direct = (kD * albedo / PI + spec) * keyCol * NdotL * shadow;

    // Simplified warm subsurface scattering wrap for organic human segments
    float wrap = max((dot(N, L) + 0.45) / 1.45, 0.0);
    vec3 sssCol = albedo * vec3(1.15, 0.42, 0.30) * wrap * sss * (0.35 + 0.65 * shadow);

    // Hemisphere ambient + subtle rim (shifts toward cozy winter twilight in Christmas mode)
    vec3 ambLo = mix(vec3(0.07, 0.08, 0.11), vec3(0.08, 0.10, 0.18), xmas);
    vec3 ambHi = mix(vec3(0.20, 0.27, 0.40), vec3(0.24, 0.34, 0.58), xmas);
    vec3 skyAmb = mix(ambLo, ambHi, 0.5 * N.y + 0.5);
    float fv = 1.0 - NdotV;
    float fv2 = fv * fv;
    float rim = fv2 * fv;
    vec3 rimCol = mix(vec3(0.16, 0.26, 0.42), vec3(0.28, 0.36, 0.58), xmas);
    vec3 color = albedo * skyAmb + direct + sssCol + rim * rimCol;

    // X-Ray Muscle Activation Emissive Glow
    float xray = ubo.camPos_xray.w;
    if (xray > 0.01 && inMuscleIdx >= 0.0) {
        int idx = int(inMuscleIdx + 0.5);
        float act = clamp(muscles.activations[idx], 0.0, 1.0);
        vec3 glow = muscleGradient(act);
        float shell = 0.28 + 0.72 * pow(1.0 - NdotV, 1.8);
        vec3 xrayColor = glow * (0.45 + 2.4 * act) * shell;
        color = mix(color, mix(color * 0.22, xrayColor, 0.85), xray);
    }

    if (inIsFloor > 0.5) {
        float dist = length(inWorldPos.xz - ubo.camPos_xray.xz);
        float fog = 1.0 - exp(-0.008 * dist * dist);
        vec3 fogCol = mix(vec3(0.045, 0.06, 0.09), vec3(0.024, 0.044, 0.105), xmas);
        color = mix(color, fogCol, clamp(fog, 0.0, 1.0));
    }

    outColor = vec4(color, 1.0);
}
