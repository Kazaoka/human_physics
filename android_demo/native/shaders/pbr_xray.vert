#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;

layout(set = 0, binding = 0) uniform SceneUBO {
    mat4 viewProj;
    mat4 lightVP;
    vec4 camPos_xray;     // xyz = camera pos, w = xray blend [0..1]
    vec4 lightDir_ice;    // xyz = dir to light, w = ice blend [0..1]
    vec4 time_quake;      // x = time, y = quake intensity, z = focus depth, w = aspect
    vec4 xmas_params;     // x = xmas blend [0..1], y = time, z = 0, w = 0
} ubo;

layout(push_constant) uniform Push {
    mat4 model;
    vec4 baseColor_rough; // rgb = albedo, a = roughness
    vec4 params;          // x = metallic, y = muscleIndex, z = isFloor, w = sssAmount
} pc;

layout(location = 0) out vec3 outWorldPos;
layout(location = 1) out vec3 outNormal;
layout(location = 2) out vec4 outShadowCoord;
layout(location = 3) flat out float outMuscleIdx;
layout(location = 4) flat out float outIsFloor;

void main() {
    vec4 worldPos = pc.model * vec4(inPos, 1.0);
    outWorldPos = worldPos.xyz;
    outNormal = normalize(mat3(pc.model) * inNormal);
    outShadowCoord = ubo.lightVP * worldPos;
    outMuscleIdx = pc.params.y;
    outIsFloor = pc.params.z;
    gl_Position = ubo.viewProj * worldPos;
}
