#version 450

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inShadowCoord;
layout(location = 3) flat in float inMuscleAct;
layout(location = 4) in vec4 inColorRough;
layout(location = 5) in float inSSS;
layout(location = 6) in vec2 inUV;

layout(set = 0, binding = 0) uniform SceneUBO {
    mat4 viewProj;
    mat4 lightVP;
    vec4 camPos_xray;
    vec4 lightDir_ice;
    vec4 time_quake;
    vec4 xmas_params;
} ubo;

layout(set = 0, binding = 2) uniform sampler2DShadow shadowMap;
layout(set = 0, binding = 4) uniform sampler2D albedoAtlas;
layout(set = 0, binding = 5) uniform sampler2D normalAtlas;
layout(set = 0, binding = 6) uniform sampler2D ormAtlas;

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
    // 4-tap bilinear hardware PCF (equivalent soft edge in 4 samples vs 9 -> 55% fewer shadow fetches!)
    const vec2 h = vec2(0.5 / 1024.0);
    float d = proj.z - bias;
    return 0.25 * (
        texture(shadowMap, vec3(uv + vec2(-h.x, -h.y), d)) +
        texture(shadowMap, vec3(uv + vec2( h.x, -h.y), d)) +
        texture(shadowMap, vec3(uv + vec2(-h.x,  h.y), d)) +
        texture(shadowMap, vec3(uv + vec2( h.x,  h.y), d))
    );
}

vec3 perturbNormal(vec3 N, vec3 worldPos, vec2 uv, vec3 mapN) {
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
        return N;
    }
    float invmax = inversesqrt(max2);
    return normalize(mat3(T * invmax, B * invmax, N) * mapN);
}

void main() {
    vec4 texSample = texture(albedoAtlas, inUV);
    if (texSample.a < 0.35) {
        discard;
    }

    vec3 Ng = normalize(inNormal);
    if (!gl_FrontFacing) {
        Ng = -Ng;
    }
    // OpenGL tangent-space normal map (+X right, +Y up) -> flip Y for top-left UV (+v down)
    vec3 mapN = texture(normalAtlas, inUV).xyz * 2.0 - 1.0;
    mapN.y = -mapN.y;
    vec3 N = perturbNormal(Ng, inWorldPos, inUV, mapN);

    vec3 V = normalize(ubo.camPos_xray.xyz - inWorldPos);
    vec3 L = normalize(ubo.lightDir_ice.xyz);
    vec3 H = normalize(V + L);

    vec3 albedo = inColorRough.rgb * texSample.rgb;
    vec3 orm = texture(ormAtlas, inUV).rgb;
    float ao = clamp(orm.r, 0.15, 1.0);
    float roughness = clamp(orm.g, 0.05, 1.0);
    float metallic = clamp(orm.b, 0.0, 1.0);

    float NdotL = max(dot(N, L), 0.0);
    float NdotV = max(dot(N, V), 0.0);
    float shadow = calcShadow(inShadowCoord, max(dot(Ng, L), 0.0));

    vec3 F0 = mix(vec3(0.04), albedo, metallic);
    float fh = 1.0 - max(dot(H, V), 0.0);
    float fh2 = fh * fh;
    vec3 F = F0 + (1.0 - F0) * (fh2 * fh2 * fh);
    float D = distributionGGX(N, H, roughness);
    float G = geometrySchlickGGX(NdotV, roughness) * geometrySchlickGGX(NdotL, roughness);
    vec3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-4);
    vec3 kD = (1.0 - F) * (1.0 - metallic);
    float xmas = clamp(ubo.xmas_params.x, 0.0, 1.0);
    float nwyr = clamp(ubo.xmas_params.z, 0.0, 1.0);
    vec3 keyCol = mix(vec3(2.85, 2.70, 2.50), vec3(2.95, 2.48, 2.02), xmas);
    keyCol = mix(keyCol, vec3(3.15, 2.55, 1.92), nwyr);
    vec3 direct = (kD * albedo / PI + spec) * keyCol * NdotL * shadow;

    // Warm subsurface scattering wrap for skin (uses geometric normal for smooth wrap!)
    float wrap = max((dot(Ng, L) + 0.45) / 1.45, 0.0);
    vec3 sssCol = albedo * vec3(1.15, 0.42, 0.30) * wrap * inSSS * (0.35 + 0.65 * shadow);

    // Hemisphere diffuse ambient + roughness-attenuated specular IBL approximation (modulated by AO)
    vec3 skyAmb = mix(
        mix(vec3(0.08, 0.09, 0.12), vec3(0.25, 0.32, 0.46), 0.5 * N.y + 0.5),
        mix(vec3(0.11, 0.12, 0.19), vec3(0.28, 0.38, 0.62), 0.5 * N.y + 0.5),
        xmas
    );
    skyAmb = mix(
        skyAmb,
        mix(vec3(0.16, 0.12, 0.14), vec3(0.36, 0.32, 0.46), 0.5 * N.y + 0.5),
        nwyr
    );
    vec3 R = reflect(-V, N);
    vec3 envColor = mix(vec3(0.11, 0.12, 0.15), vec3(0.42, 0.52, 0.72), smoothstep(-0.25, 0.75, R.y));
    float fv = 1.0 - NdotV;
    float fv2 = fv * fv;
    vec3 F_ibl = F0 + (max(vec3(1.0 - roughness), F0) - F0) * (fv2 * fv2 * fv);
    float specOcclusion = clamp(pow(NdotV + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
    vec3 ambDiff = albedo * (1.0 - F_ibl) * (1.0 - metallic) * skyAmb * ao;
    vec3 ambSpec = envColor * F_ibl * (1.0 - 0.58 * roughness) * specOcclusion;
    float rim = (fv2 * fv) * (0.35 + 0.65 * (1.0 - roughness));
    vec3 color = ambDiff + ambSpec + direct + sssCol + rim * vec3(0.18, 0.28, 0.44);

    // Smooth X-Ray muscle activation glow across skinned mesh
    float xray = ubo.camPos_xray.w;
    if (xray > 0.01) {
        vec3 glow = muscleGradient(inMuscleAct);
        float shell = 0.28 + 0.72 * pow(1.0 - NdotV, 1.8);
        vec3 xrayColor = glow * (0.45 + 2.4 * inMuscleAct) * shell;
        color = mix(color, mix(color * 0.22, xrayColor, 0.86), xray);
    }

    outColor = vec4(color, 1.0);
}
