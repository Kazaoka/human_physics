#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inColorRough;
layout(location = 3) in uvec4 inJoints;
layout(location = 4) in vec4 inWeights;
layout(location = 5) in float inSSS;

layout(set = 0, binding = 3) readonly buffer SkinSSBO {
    mat4 boneMatrices[];
} skin;

layout(push_constant) uniform Push {
    mat4 lightVP;
    float agentIdx;
    float pad0;
    float pad1;
    float pad2;
} pc;

void main() {
    uint base = uint(pc.agentIdx + 0.5) * 16u;
    mat4 skinMat =
        skin.boneMatrices[base + inJoints.x] * inWeights.x +
        skin.boneMatrices[base + inJoints.y] * inWeights.y +
        skin.boneMatrices[base + inJoints.z] * inWeights.z +
        skin.boneMatrices[base + inJoints.w] * inWeights.w;
    gl_Position = pc.lightVP * (skinMat * vec4(inPos, 1.0));
}
