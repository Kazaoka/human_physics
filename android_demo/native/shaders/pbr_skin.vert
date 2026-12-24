#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inColorRough;
layout(location = 3) in uvec4 inJoints;
layout(location = 4) in vec4 inWeights;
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

layout(set = 0, binding = 1) readonly buffer MuscleSSBO {
    float activations[];
} muscles;

layout(set = 0, binding = 3) readonly buffer SkinSSBO {
    mat4 boneMatrices[];
} skin;

layout(push_constant) uniform Push {
    vec4 tint_agent; // rgb = shirt tint multiplier, w = agentIndex
} pc;

layout(location = 0) out vec3 outWorldPos;
layout(location = 1) out vec3 outNormal;
layout(location = 2) out vec4 outShadowCoord;
layout(location = 3) flat out float outMuscleAct;
layout(location = 4) out vec4 outColorRough;
layout(location = 5) out float outSSS;
layout(location = 6) out vec2 outUV;

void main() {
    uint base = uint(pc.tint_agent.w + 0.5) * 16u;
    mat4 skinMat =
        skin.boneMatrices[base + inJoints.x] * inWeights.x +
        skin.boneMatrices[base + inJoints.y] * inWeights.y +
        skin.boneMatrices[base + inJoints.z] * inWeights.z +
        skin.boneMatrices[base + inJoints.w] * inWeights.w;

    vec4 worldPos = skinMat * vec4(inPos, 1.0);
    outWorldPos = worldPos.xyz;
    outNormal = normalize(mat3(skinMat) * inNormal);
    outShadowCoord = ubo.lightVP * worldPos;

    // Smoothly blend muscle activations across skinning weights!
    outMuscleAct =
        muscles.activations[base + inJoints.x] * inWeights.x +
        muscles.activations[base + inJoints.y] * inWeights.y +
        muscles.activations[base + inJoints.z] * inWeights.z +
        muscles.activations[base + inJoints.w] * inWeights.w;

    // Apply subtle shirt tint when marked as tinted (sss < -0.5 signals torso shirt)
    float isShirt = (inSSS < -0.5) ? 1.0 : 0.0;
    vec3 col = mix(inColorRough.rgb, inColorRough.rgb * pc.tint_agent.rgb, isShirt);
    outColorRough = vec4(col, inColorRough.a);
    outSSS = max(inSSS, 0.0);
    outUV = inUV;

    gl_Position = ubo.viewProj * worldPos;
}
