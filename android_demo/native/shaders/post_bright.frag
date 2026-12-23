#version 450

layout(location = 0) in vec2 inUV;
layout(set = 0, binding = 0) uniform sampler2D hdrTex;
layout(location = 0) out vec4 outColor;

void main() {
    vec3 col = texture(hdrTex, inUV).rgb;
    float lum = dot(col, vec3(0.2126, 0.7152, 0.0722));
    float soft = clamp((lum - 0.85) / 0.5, 0.0, 1.0);
    outColor = vec4(col * soft * soft, 1.0);
}
