#version 450

layout(location = 0) in vec2 inPosition;
layout(location = 1) in vec3 inColor;
layout(location = 2) in vec2 inTexCoord;

layout(location = 0) out vec3 fragColor;
layout(location = 1) out vec2 fragTexCoord;

// One camera UBO shared by every sprite: view * projection.
layout(set = 0, binding = 0) uniform CameraUBO {
    mat4 viewProj;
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
    gl_Position = camera.viewProj * pc.model * vec4(inPosition, 0.0, 1.0);
    fragColor = inColor;
    fragTexCoord = inTexCoord;
}
