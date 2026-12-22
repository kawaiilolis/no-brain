#version 450
#extension GL_EXT_nonuniform_qualifier : enable

layout(location = 0) in vec3 fragColor;
layout(location = 1) in vec2 fragTexCoord;

layout(location = 0) out vec4 outColor;

// Bindless textures: runtime-sized array of combined image samplers (descriptor
// indexing). The descriptor set has MAX_TEXTURES = 8 slots and binds 4 of them;
// the remaining slots stay unbound thanks to PARTIALLY_BOUND_BIT and are never
// indexed by any draw.
layout(set = 0, binding = 1) uniform sampler2D textures[];

// Same 96-byte push constant block as the vertex shader:
// model (64 B) + tint (16 B) + textureIndex (4 B) + 12 B padding.
layout(push_constant) uniform PushConstants {
    mat4 model;
    vec4 tint;
    int textureIndex;
    int pad0;
    int pad1;
    int pad2;
} pc;

void main() {
    // The index comes from the per-draw push constant; nonuniformEXT marks it as
    // non-uniform so the shader uses shaderSampledImageArrayNonUniformIndexing.
    vec4 texel = texture(textures[nonuniformEXT(pc.textureIndex)], fragTexCoord);
    vec3 base = texel.rgb * fragColor;

    // tint is white for the player/obstacle (identity) and a state colour for
    // enemies. Enemy textures are neutral grey, so the state colour stays clean:
    // Idle grey, Patrol blue, Chase yellow, Attack red.
    float grey = dot(base, vec3(0.299, 0.587, 0.114));
    vec3 stateColor = clamp(mix(base, vec3(grey), 0.85) * 1.35, 0.0, 1.0) * pc.tint.rgb;
    bool tinted = min(pc.tint.r, min(pc.tint.g, pc.tint.b)) < 0.99;
    vec3 rgb = tinted ? stateColor : base;

    outColor = vec4(rgb, texel.a * pc.tint.a);
}
