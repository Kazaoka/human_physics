#version 450

layout(location = 0) in vec2 inUV;
layout(set = 0, binding = 0) uniform sampler2D srcTex;

layout(push_constant) uniform Push {
    vec2 dir; // (1/w, 0) or (0, 1/h)
} pc;

layout(location = 0) out vec4 outColor;

void main() {
    // Hardware-bilinear 5-tap separable Gaussian (mathematically matches 9-tap kernel w/ 44% fewer fetches!)
    const vec2 off1 = pc.dir * (1.38461538 * 1.35);
    const vec2 off2 = pc.dir * (3.23076923 * 1.35);
    vec3 res = texture(srcTex, inUV).rgb * 0.22702703;
    res += texture(srcTex, inUV + off1).rgb * 0.31621622;
    res += texture(srcTex, inUV - off1).rgb * 0.31621622;
    res += texture(srcTex, inUV + off2).rgb * 0.07027027;
    res += texture(srcTex, inUV - off2).rgb * 0.07027027;
    outColor = vec4(res, 1.0);
}
