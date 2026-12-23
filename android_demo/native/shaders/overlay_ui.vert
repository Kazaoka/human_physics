#version 450

layout(location = 0) in vec2 inPos;   // NDC [0..1] screen coords converted in vertex shader
layout(location = 1) in vec4 inColor;

layout(location = 0) out vec4 outColor;

void main() {
    vec2 ndc = inPos * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);
    outColor = inColor;
}
