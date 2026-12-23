#version 450

layout(location = 0) in vec2 inPosition;
layout(location = 1) in vec3 inColor;
layout(location = 2) in vec2 inTexCoord;

layout(location = 0) out vec3 fragColor;
layout(location = 1) out vec2 fragTexCoord;
layout(location = 2) out vec2 fragLocalPos;  // sprite-local quad coords [-0.5, 0.5]
layout(location = 3) out vec2 fragWorldPos;  // world position on z = 0 (ray query origin)

// One camera UBO shared by every sprite: view * projection + orbiting point light.
layout(set = 0, binding = 0) uniform CameraUBO {
    mat4 viewProj;  // offset 0
    vec4 light;     // offset 64: xy = light position, z = intensity, w = time
    vec4 rtParams;  // offset 80: x = rt samples, y = reflections, z = disk radius, w = time
} camera;

// Per-sprite push constants (96 bytes): model matrix + state tint colour +
// bindless texture index (the fragment shader samples textures[textureIndex]).
layout(push_constant) uniform PushConstants {
    mat4 model;
    vec4 tint;
    int textureIndex;
    int pad0;
    int pad1;
    int pad2;
} pc;

void main() {
    const vec4 world = pc.model * vec4(inPosition, 0.0, 1.0);
    gl_Position = camera.viewProj * world;
    fragColor = inColor;
    fragTexCoord = inTexCoord;
    fragLocalPos = inPosition;
    fragWorldPos = world.xy;
}
