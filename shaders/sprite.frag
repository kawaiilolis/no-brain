#version 450

layout(location = 0) in vec3 fragColor;
layout(location = 1) in vec2 fragTexCoord;

layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 1) uniform sampler2D texSampler;

// Same 80-byte push constant block as the vertex shader: model (64 B) + tint (16 B).
layout(push_constant) uniform PushConstants {
    mat4 model;
    vec4 tint;
} pc;

void main() {
    vec4 texel = texture(texSampler, fragTexCoord);
    vec3 base = texel.rgb * fragColor;

    // tint is white for the player/object (identity) and a state colour for enemies.
    // Enemy sprites are desaturated before multiplying so the state colour reads clearly
    // on the blue/purple badge: Idle grey, Patrol blue, Chase yellow, Attack red.
    float grey = dot(base, vec3(0.299, 0.587, 0.114));
    vec3 stateColor = clamp(mix(base, vec3(grey), 0.85) * 1.35, 0.0, 1.0) * pc.tint.rgb;
    bool tinted = min(pc.tint.r, min(pc.tint.g, pc.tint.b)) < 0.99;
    vec3 rgb = tinted ? stateColor : base;

    outColor = vec4(rgb, texel.a * pc.tint.a);
}
