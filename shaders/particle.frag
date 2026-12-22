#version 450

// Particle fragment shader: procedural soft round glow (no texture needed).
// The particle pipeline uses additive blending (ONE, ONE), so the output is
// added on top of the already rendered sprites. Outside the unit circle the
// fragment simply outputs zero (no discard, so no DemoteToHelperInvocation
// capability is needed).

layout(location = 0) in vec4 fragColor;
layout(location = 1) in vec2 fragUV;

layout(location = 0) out vec4 outColor;

void main() {
    const float r2 = dot(fragUV, fragUV);
    const float inside = (r2 < 1.0) ? 1.0 : 0.0;       // cut the square quad into a disc
    const float glow = (1.0 - r2) * (1.0 - r2) * inside;  // soft falloff to the rim
    const float core = smoothstep(0.30, 0.0, r2) * inside;  // bright center
    const vec3 rgb = fragColor.rgb * (glow + 0.9 * core) * fragColor.a;
    outColor = vec4(rgb, glow * fragColor.a);
}
