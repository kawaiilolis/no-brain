#version 450

// Particle vertex shader: one instance = one particle fetched from the SSBO
// (set 0, binding 2) that particle.comp updated earlier in the same frame.
// No vertex buffer is needed: gl_VertexIndex picks one of the 4 triangle-strip
// corners of a small camera-facing quad around the particle position.

struct Particle {
    vec2 pos;
    vec2 vel;
    float life;
    float seed;
    float size;
    float type;
};

layout(set = 0, binding = 0) uniform CameraUBO {
    mat4 viewProj;
    vec4 light;  // orbiting RT light (unused here)
    vec4 rtParams;  // RT parameters (unused here, keeps the 96-byte block layout)
} camera;

layout(std430, set = 0, binding = 2) readonly buffer ParticleBuffer {
    Particle particles[];
} particleBuffer;

layout(location = 0) out vec4 fragColor;
layout(location = 1) out vec2 fragUV;

void main() {
    const Particle p = particleBuffer.particles[gl_InstanceIndex];

    // 4-vertex triangle strip: (0,0) (1,0) (0,1) (1,1) -> corners (-1,-1)..(1,1).
    const vec2 corner = vec2(float(gl_VertexIndex & 1u), float((gl_VertexIndex >> 1u) & 1u)) * 2.0 - 1.0;
    const vec2 world = p.pos + corner * p.size;
    gl_Position = camera.viewProj * vec4(world, 0.0, 1.0);
    fragUV = corner;

    // Fade out as life runs out; burst particles (high speed) glow a bit brighter.
    const float fade = smoothstep(0.0, 0.55, p.life);
    const float boost = 0.85 + 0.35 * clamp(length(p.vel) * 0.6, 0.0, 1.0);

    if (p.type < 0.5) {
        // Plasma attracted to the player: cyan -> violet.
        const vec3 cool = mix(vec3(0.22, 0.72, 1.00), vec3(0.62, 0.42, 1.00), p.seed);
        fragColor = vec4(cool, 0.42 * fade * boost);
    } else {
        // Drifting embers: amber -> orange.
        const vec3 warm = mix(vec3(1.00, 0.70, 0.24), vec3(1.00, 0.36, 0.12), p.seed);
        fragColor = vec4(warm, 0.40 * fade * boost);
    }
}
