#version 450

struct Particle {
    vec4 pos_life;
    vec4 vel_size;
    vec4 color;
};

layout(std430, set = 0, binding = 0) readonly buffer ParticleBuffer {
    Particle particles[];
};

layout(push_constant) uniform Push {
    mat4 viewProj;
} pc;

layout(location = 0) out vec4 outColor;

void main() {
    Particle p = particles[gl_VertexIndex];
    if (p.pos_life.w <= 0.0) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        gl_PointSize = 0.0;
        outColor = vec4(0.0);
        return;
    }
    vec4 clip = pc.viewProj * vec4(p.pos_life.xyz, 1.0);
    gl_Position = clip;
    gl_PointSize = clamp(p.vel_size.w * 280.0 / max(clip.w, 0.5), 1.5, 24.0);
    outColor = p.color;
}
