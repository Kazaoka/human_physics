#version 450

layout(location = 0) in vec3 inPos;
layout(location = 1) in vec4 inColor;

layout(set = 0, binding = 0) uniform SceneUBO {
    mat4 viewProj;
    mat4 lightVP;
    vec4 camPos_xray;
    vec4 lightDir_ice;
    vec4 time_quake;
    vec4 xmas_params;
} ubo;

layout(location = 0) out vec4 outColor;

void main() {
    outColor = inColor;
    gl_Position = ubo.viewProj * vec4(inPos, 1.0);
}
