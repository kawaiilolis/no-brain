#version 460
#extension GL_EXT_nonuniform_qualifier : enable
#extension GL_EXT_ray_query : enable

layout(location = 0) in vec3 fragColor;
layout(location = 1) in vec2 fragTexCoord;
layout(location = 2) in vec2 fragLocalPos;
layout(location = 3) in vec2 fragWorldPos;

layout(location = 0) out vec4 outColor;

// Bindless textures: runtime-sized array of combined image samplers (descriptor
// indexing). The descriptor set has MAX_TEXTURES = 8 slots and binds 4 of them;
// the remaining slots stay unbound thanks to PARTIALLY_BOUND_BIT and are never
// indexed by any draw.
layout(set = 0, binding = 1) uniform sampler2D textures[];

// Camera UBO (binding 0) + top-level acceleration structure (binding 3,
// VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) for inline ray queries.
layout(set = 0, binding = 0) uniform CameraUBO {
    mat4 viewProj;
    vec4 light;
} camera;

layout(set = 0, binding = 3) uniform accelerationStructureEXT tlas;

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

    // ---- Ray-traced 2D lighting: exactly ONE ray query per fragment ----------
    // The TLAS holds one thin box per entity (same footprint/rotation/scale as
    // the sprite quad, thickness 0.12 around z = 0). The ray starts at this
    // fragment's world position - inside the entity's own box - and travels to
    // the orbiting point light in the z = 0 plane. CullBackFace discards the exit
    // face of the own box, so only OTHER entities between the fragment and the
    // light block the ray (a ray-traced cast shadow).
    const vec2 toLight = camera.light.xy - fragWorldPos;
    const float lightDist = length(toLight);
    const vec3 lightDir = vec3(toLight / max(lightDist, 1e-4), 0.0);

    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, tlas,
                          gl_RayFlagsOpaqueEXT | gl_RayFlagsCullBackFacingTrianglesEXT |
                              gl_RayFlagsTerminateOnFirstHitEXT,
                          0xFF, vec3(fragWorldPos, 0.0), 0.0, lightDir,
                          max(lightDist - 0.02, 0.0));
    while (rayQueryProceedEXT(rq)) {
    }
    const bool occluded = rayQueryGetIntersectionTypeEXT(rq, true) !=
                          gl_RayQueryCommittedIntersectionNoneEXT;
    const float rtShadow = occluded ? 0.0 : 1.0;

    // 2D direct lighting: treat the sprite as a shallow dome so the side facing
    // the light is brighter while the far side falls into shade. Blocked
    // fragments only keep the cool ambient term.
    const vec3 toLightLocal = normalize(transpose(mat3(pc.model)) * lightDir);
    const vec2 localXY = clamp(fragLocalPos * 2.0, vec2(-1.0), vec2(1.0));
    const vec3 normal = normalize(vec3(localXY * 0.9, 0.55));
    const float facing = 0.5 + 0.5 * dot(normal, vec3(toLightLocal.xy, 0.0));
    const float falloff = 1.0 / (1.0 + 0.30 * lightDist * lightDist);
    const vec3 lightColor = vec3(1.00, 0.90, 0.72);
    const vec3 ambient = vec3(0.38, 0.42, 0.56);
    const vec3 shade = ambient +
                       lightColor * (facing * 1.05 * falloff) *
                           max(camera.light.z, 0.0) * rtShadow;

    rgb = min(rgb * shade, vec3(1.0));
    outColor = vec4(rgb, texel.a * pc.tint.a);
}
