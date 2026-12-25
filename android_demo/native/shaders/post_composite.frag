#version 450

layout(location = 0) in vec2 inUV;
layout(set = 0, binding = 0) uniform sampler2D hdrTex;
layout(set = 0, binding = 1) uniform sampler2D bloomTex;
layout(set = 0, binding = 2) uniform sampler2D depthTex;

layout(push_constant) uniform Push {
    float focusDepth;
    float quakeStrength;
    float slowMo;
    float exposure;
} pc;

layout(location = 0) out vec4 outColor;

vec3 acesFilm(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

float linearizeDepth(float d) {
    float zNear = 0.1;
    float zFar = 60.0;
    return (zNear * zFar) / max(zFar - d * (zFar - zNear), 1e-4);
}

void main() {
    vec2 uv = inUV;

    // Earthquake radial blur
    vec3 col = texture(hdrTex, uv).rgb;
    if (pc.quakeStrength > 0.01) {
        vec2 dir = uv - 0.5;
        vec3 acc = col;
        for (int i = 1; i <= 4; ++i) {
            acc += texture(hdrTex, uv - dir * (float(i) * 0.008 * pc.quakeStrength)).rgb;
        }
        col = acc / 5.0;
    }

    // Subtle miniature DoF focused at lockedAgentId depth
    float z = linearizeDepth(texture(depthTex, uv).r);
    float coc = clamp(abs(z - pc.focusDepth) / max(pc.focusDepth * 1.4, 2.0), 0.0, 1.0);
    if (coc > 0.12) {
        vec2 texel = vec2(1.0 / 1280.0, 1.0 / 720.0) * (coc * 2.5);
        vec3 blurCol = (
            texture(hdrTex, uv + vec2(texel.x, 0.0)).rgb +
            texture(hdrTex, uv - vec2(texel.x, 0.0)).rgb +
            texture(hdrTex, uv + vec2(0.0, texel.y)).rgb +
            texture(hdrTex, uv - vec2(0.0, texel.y)).rgb
        ) * 0.25;
        col = mix(col, blurCol, coc * 0.55);
    }

    vec3 bloom = texture(bloomTex, uv).rgb;
    col = (col + bloom * 0.55) * pc.exposure;
    col = acesFilm(col);

    // Subtle slow-mo cyan edge tint + vignette
    float vig = 1.0 - 0.25 * dot(uv - 0.5, uv - 0.5) * 2.2;
    col *= clamp(vig, 0.72, 1.0);
    if (pc.slowMo > 0.01) {
        vec2 sd = uv - 0.5;
        float edge = clamp(dot(sd, sd) * 2.6, 0.0, 1.0);
        col = mix(col, col * vec3(0.75, 0.96, 1.15), edge * 0.45 * pc.slowMo);
    }

    // Gamma encode
    col = pow(col, vec3(1.0 / 2.2));
    outColor = vec4(col, 1.0);
}
