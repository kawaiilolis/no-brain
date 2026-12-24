#version 460
#extension GL_EXT_nonuniform_qualifier : enable
#extension GL_EXT_ray_query : enable

layout(location = 0) in vec3 fragColor;
layout(location = 1) in vec2 fragTexCoord;
layout(location = 2) in vec2 fragLocalPos;
layout(location = 3) in vec2 fragWorldPos;

layout(location = 0) out vec4 outColor;

// Bindless textures: runtime-sized array of combined image samplers (descriptor
// indexing). The descriptor set has MAX_TEXTURES = 8 slots and binds 5 of them
// (player, enemy_idle, enemy_chase, obstacle, Step 17 font atlas); the
// remaining slots stay unbound thanks to PARTIALLY_BOUND_BIT and are never
// indexed by any draw.
layout(set = 0, binding = 1) uniform sampler2D textures[];

// Camera UBO (binding 0) + top-level acceleration structure (binding 3,
// VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR) for inline ray queries.
layout(set = 0, binding = 0) uniform CameraUBO {
    mat4 viewProj;
    vec4 light;     // xy = orbiting light, z = intensity, w = time
    vec4 rtParams;  // x = rt samples, y = reflections, z = light disk radius, w = time
} camera;

layout(set = 0, binding = 3) uniform accelerationStructureEXT tlas;

// Same 112-byte push constant block as the vertex shader:
// model (64 B) + tint (16 B) + textureIndex (4 B) + uiFlags (4 B) + 8 B padding
// + uvRect (16 B). uiFlags bit 0 marks unlit UI text (font atlas glyph).
layout(push_constant) uniform PushConstants {
    mat4 model;
    vec4 tint;
    int textureIndex;
    int uiFlags;
    int pad1;
    int pad2;
    vec4 uvRect;
} pc;

// Fixed per-pixel hash (no temporal noise): rotates the shadow sample set.
float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

// Step 11 soft shadow: average visibility over `samples` shadow rays toward
// points on the light disk. --rt-samples 1 keeps the exact center-sample ray
// and tMax of the original 1-ray/pixel baseline.
float shadowVisibility(vec2 originXY, vec2 lightCenter, float diskRadius,
                       int samples, float pixelHash) {
    const float kGoldenAngle = 2.399963229728653;
    float visible = 0.0;
    for (int i = 0; i < samples; ++i) {
        vec2 samplePos = lightCenter;
        if (samples > 1) {
            const float fi = float(i);
            const float radius = sqrt((fi + 0.5) / float(samples));
            const float theta = fi * kGoldenAngle + pixelHash * 6.28318530718;
            samplePos += vec2(cos(theta), sin(theta)) * (radius * diskRadius);
        }
        const vec2 toSample = samplePos - originXY;
        const float sampleDist = length(toSample);
        const vec3 dir = vec3(toSample / max(sampleDist, 1e-4), 0.0);
        rayQueryEXT rq;
        rayQueryInitializeEXT(rq, tlas,
                              gl_RayFlagsOpaqueEXT | gl_RayFlagsCullBackFacingTrianglesEXT |
                                  gl_RayFlagsTerminateOnFirstHitEXT,
                              0xFF, vec3(originXY, 0.0), 0.0, dir,
                              max(sampleDist - 0.02, 0.0));
        while (rayQueryProceedEXT(rq)) {
        }
        if (rayQueryGetIntersectionTypeEXT(rq, true) ==
            gl_RayQueryCommittedIntersectionNoneEXT) {
            visible += 1.0;
        }
    }
    return visible / float(samples);
}

void main() {
    // The index comes from the per-draw push constant; nonuniformEXT marks it as
    // non-uniform so the shader uses shaderSampledImageArrayNonUniformIndexing.
    vec4 texel = texture(textures[nonuniformEXT(pc.textureIndex)], fragTexCoord);

    // Step 17: unlit UI text (font atlas glyphs). The vertex shader already
    // mapped the quad into NDC and remapped fragTexCoord into the glyph's
    // uvRect; here only the tint colour is applied - no state tint, no 2D
    // lighting and no ray queries. Normal sprites (uiFlags == 0) fall through
    // to the unchanged sprite shading path below.
    if ((pc.uiFlags & 1) != 0) {
        outColor = vec4(texel.rgb * pc.tint.rgb, texel.a * pc.tint.a);
        return;
    }

    vec3 base = texel.rgb * fragColor;

    // tint is white for the player/obstacle (identity) and a state colour for
    // enemies. Enemy textures are neutral grey, so the state colour stays clean:
    // Idle grey, Patrol blue, Chase yellow, Attack red.
    float grey = dot(base, vec3(0.299, 0.587, 0.114));
    vec3 stateColor = clamp(mix(base, vec3(grey), 0.85) * 1.35, 0.0, 1.0) * pc.tint.rgb;
    bool tinted = min(pc.tint.r, min(pc.tint.g, pc.tint.b)) < 0.99;
    vec3 rgb = tinted ? stateColor : base;

    // ---- Ray-traced 2D lighting: soft shadow rays over the light disk --------
    // The TLAS holds one unit box per entity (sprite quad extruded from
    // z = -0.06 to +scale; XY footprint/rotation/scale match the sprite quad).
    // Each shadow ray starts at this fragment's world position - inside the
    // entity's own box at z = 0 - and travels to a sample point on the light
    // disk in the z = 0 plane. CullBackFace discards the exit face of the own
    // box, so only OTHER entities between the fragment and that light sample
    // block the ray. The result is averaged over `camera.rtParams.x` samples
    // (1 = exact center ray baseline, 2/4/8 = soft over the light disk).
    const int shadowSamples = clamp(int(camera.rtParams.x + 0.5), 1, 8);
    const float rtShadow = shadowVisibility(
        fragWorldPos, camera.light.xy, camera.rtParams.z, shadowSamples,
        hash12(gl_FragCoord.xy));
    const vec2 toLight = camera.light.xy - fragWorldPos;
    const float lightDist = length(toLight);
    const vec3 lightDir = vec3(toLight / max(lightDist, 1e-4), 0.0);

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
