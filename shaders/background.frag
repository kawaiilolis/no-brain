#version 460
#extension GL_EXT_nonuniform_qualifier : enable
#extension GL_EXT_ray_query : enable

// Step 6 / 9 / 11 floor: ray-traced 2D lighting with soft shadows toward the
// orbiting light disk, plus optional glossy planar floor reflections
// (--reflections) on the z = 0 plane.
//
// TLAS geometry (write_tlas_instances.comp): every entity is a unit box whose
// XY footprint equals the sprite quad and whose Z spans [-0.06, +scale]
// (the extrusion above the floor is proportional to the sprite scale):
//   * shadow rays stay in the z = 0 plane (inside every box), so an entity's
//     own box never blocks its own shadow ray (exit face is culled) and only
//     entities between the fragment and the light sample occlude it.
//   * reflection rays start at the floor point and travel upward along
//     reflect(viewDir, +Z); they hit the extruded side walls or, when the floor
//     point lies inside a footprint, the +Z top face. Hits are shaded with the
//     bindless textures (instanceCustomIndex + barycentrics -> local position
//     -> UV; textureIndex read from the gameplay SSBO for instances 0..5 or the
//     decorative entity SSBO for instances >= 6). Misses / transparent texels
//     return a dark falloff colour.

layout(location = 0) in vec2 fragWorldPos;
layout(location = 1) in vec3 fragViewDir;  // normalized camera view ray (eye -> floor)
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform CameraUBO {
    mat4 viewProj;
    vec4 light;      // xy = orbiting light, z = intensity, w = time
    vec4 rtParams;   // x = rt samples, y = reflections, z = light disk radius, w = time
    vec4 reflParams; // x = reflection decimation (1/2/4), y/z/w = reserved
} camera;

layout(set = 0, binding = 1) uniform sampler2D textures[];
layout(set = 0, binding = 3) uniform accelerationStructureEXT tlas;

struct EntityGPU {
    vec2 pos;
    vec2 vel;
    float rot;
    float rotSpeed;
    float scale;
    uint textureIndex;
    uint flags;
    uint pad[7];
};

layout(std430, set = 0, binding = 4) readonly buffer EntityBuffer {
    EntityGPU entities[];
} entityBuffer;

layout(std430, set = 0, binding = 7) readonly buffer GameplayEntityBuffer {
    EntityGPU gameplayEntities[];
} gameplayBuffer;

const uint kGameplayEntityCount = 6u;  // player + 4 enemies + object (kRtEntityInstanceCount)
const float kReflectionTMax = 16.0;
const float kBlurRoughness = 0.055;

// Unit box from main.cpp (kRtBoxVertices / kRtBoxIndices) in the exact BLAS order:
// reflection hits reconstruct the object-space hit position from the committed
// primitive + barycentrics to derive the texture coordinates.
const vec3 kBoxVerts[24] = vec3[24](
    // +X face
    vec3(0.5, -0.5, -0.5), vec3(0.5, 0.5, -0.5), vec3(0.5, 0.5, 0.5), vec3(0.5, -0.5, 0.5),
    // -X face
    vec3(-0.5, -0.5, 0.5), vec3(-0.5, 0.5, 0.5), vec3(-0.5, 0.5, -0.5), vec3(-0.5, -0.5, -0.5),
    // +Y face
    vec3(-0.5, 0.5, -0.5), vec3(-0.5, 0.5, 0.5), vec3(0.5, 0.5, 0.5), vec3(0.5, 0.5, -0.5),
    // -Y face
    vec3(-0.5, -0.5, 0.5), vec3(-0.5, -0.5, -0.5), vec3(0.5, -0.5, -0.5), vec3(0.5, -0.5, 0.5),
    // +Z face
    vec3(-0.5, -0.5, 0.5), vec3(0.5, -0.5, 0.5), vec3(0.5, 0.5, 0.5), vec3(-0.5, 0.5, 0.5),
    // -Z face
    vec3(0.5, -0.5, -0.5), vec3(-0.5, -0.5, -0.5), vec3(-0.5, 0.5, -0.5), vec3(0.5, 0.5, -0.5));

const uint kBoxIndices[36] = uint[36](
    0u, 1u, 2u, 0u, 2u, 3u,      // +X
    4u, 5u, 6u, 4u, 6u, 7u,      // -X
    8u, 9u, 10u, 8u, 10u, 11u,   // +Y
    12u, 13u, 14u, 12u, 14u, 15u, // -Y
    16u, 17u, 18u, 16u, 18u, 19u, // +Z
    20u, 21u, 22u, 20u, 22u, 23u  // -Z
);

// Fixed per-pixel hash (no temporal noise): rotates the shadow sample set and
// the reflection blur pattern.
float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

// Same decorative tint hash as entity.mesh so reflections match the sprites.
float hash11(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    state = (word >> 22u) ^ word;
    return float(state & 0x00FFFFFFu) / float(0x01000000u);
}

vec3 hsv2rgb(vec3 c) {
    const vec3 p = abs(fract(c.xxx + vec3(1.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0);
    return c.z * mix(vec3(1.0), clamp(p - 1.0, 0.0, 1.0), c.y);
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

// Dark cool background seen by reflection rays that miss every sprite box, with
// distance falloff (hitT = kReflectionTMax for a miss, actual hit distance for
// a transparent texel).
vec3 reflectionBackground(float hitT) {
    return vec3(0.012, 0.018, 0.040) / (1.0 + 0.15 * hitT);
}

// Traces one planar reflection ray from the floor and returns its radiance.
vec3 traceReflectionRay(vec3 origin, vec3 dir, float spriteShade) {
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, tlas,
                          gl_RayFlagsOpaqueEXT | gl_RayFlagsCullBackFacingTrianglesEXT |
                              gl_RayFlagsTerminateOnFirstHitEXT,
                          0xFF, origin, 0.0, dir, kReflectionTMax);
    while (rayQueryProceedEXT(rq)) {
    }
    if (rayQueryGetIntersectionTypeEXT(rq, true) ==
        gl_RayQueryCommittedIntersectionNoneEXT) {
        return reflectionBackground(kReflectionTMax);
    }

    const uint instanceIndex =
        uint(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true));
    const uint prim = uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, true));
    const vec2 bary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
    const float hitT = rayQueryGetIntersectionTEXT(rq, true);

    // Object-space hit position on the unit cube:
    // P = (1 - b.x - b.y) * v0 + b.x * v1 + b.y * v2.
    const uint i0 = kBoxIndices[prim * 3u];
    const uint i1 = kBoxIndices[prim * 3u + 1u];
    const uint i2 = kBoxIndices[prim * 3u + 2u];
    const vec3 local = kBoxVerts[i0] * (1.0 - bary.x - bary.y) +
                       kBoxVerts[i1] * bary.x + kBoxVerts[i2] * bary.y;

    // Resolve the bindless texture slot (and decorative tint) from the instance.
    uint textureIndex = 0u;
    bool tinted = false;
    vec3 tint = vec3(1.0);
    if (instanceIndex < kGameplayEntityCount) {
        textureIndex = gameplayBuffer.gameplayEntities[instanceIndex].textureIndex & 3u;
    } else {
        const uint decorativeIndex = instanceIndex - kGameplayEntityCount;
        const EntityGPU e = entityBuffer.entities[decorativeIndex];
        textureIndex = e.textureIndex & 3u;
        if ((e.flags & 1u) != 0u) {
            tinted = true;
            tint = hsv2rgb(vec3(hash11(decorativeIndex), 0.72, 1.0));
        }
    }

    // Face-aware UV:
    //   * +Z/-Z caps: direct billboard mapping (u = x + 0.5, v = 0.5 - y).
    //   * Side walls: tangent coordinate across the wall and world height above
    //     the floor as v (floor z = 0 -> v = 1 = texture bottom, box top ->
    //     v = 0 = texture top), so the wall carries a vertically mirrored copy
    //     of the billboard texture. Faces seen from outside are un-mirrored in u.
    const float absX = abs(local.x);
    const float absY = abs(local.y);
    const float absZ = abs(local.z);
    vec2 uv;
    if (absZ > 0.49 && absZ >= absX && absZ >= absY) {
        uv = vec2(local.x + 0.5, 0.5 - local.y);
    } else {
        // Object-to-world Z row: worldZ = zScale * local.z + zOffset; the box
        // top (local.z = +0.5) is the extrusion height of this entity.
        const mat4x3 o2w = rayQueryGetIntersectionObjectToWorldEXT(rq, true);
        const float zScale = o2w[2].z;
        const float zOffset = o2w[3].z;
        const float wallTop = max(zScale * 0.5 + zOffset, 1e-4);
        const float worldZ = zScale * local.z + zOffset;
        const float v = 1.0 - clamp(worldZ / wallTop, 0.0, 1.0);
        if (absX >= absY) {
            const float u = local.x > 0.0 ? (local.y + 0.5) : (0.5 - local.y);
            uv = vec2(u, v);
        } else {
            const float u = local.y > 0.0 ? (0.5 - local.x) : (local.x + 0.5);
            uv = vec2(u, v);
        }
    }

    const vec4 texel = texture(textures[nonuniformEXT(int(textureIndex))], uv);
    vec3 base = texel.rgb;
    if (tinted) {
        const float grey = dot(base, vec3(0.299, 0.587, 0.114));
        base = clamp(mix(base, vec3(grey), 0.85) * 1.35, 0.0, 1.0) * tint;
    }
    const float coverage = smoothstep(0.02, 0.60, texel.a);
    return mix(reflectionBackground(hitT), base * spriteShade, coverage);
}

void main() {
    const float intensity = max(camera.light.z, 0.0);
    const float pixelHash = hash12(gl_FragCoord.xy);
    const int shadowSamples = clamp(int(camera.rtParams.x + 0.5), 1, 8);
    const float rtShadow = shadowVisibility(
        fragWorldPos, camera.light.xy, camera.rtParams.z, shadowSamples, pixelHash);
    const vec2 toLight = camera.light.xy - fragWorldPos;
    const float lightDist = length(toLight);

    // Subtle checker on the dark floor so shadows and the light pool read clearly.
    // Linear values are kept low because the swapchain is sRGB (~0.008 linear is
    // already a dark charcoal on screen).
    const vec2 cell = floor(fragWorldPos * 4.0);
    const float checker = mod(cell.x + cell.y, 2.0);
    const vec3 floorColor = mix(vec3(0.005, 0.007, 0.016), vec3(0.010, 0.013, 0.027), checker);

    // Warm light pool around the orbiting light. Where an entity blocks the
    // shadow rays (rtShadow = 0), only a small ambient term survives -> a soft
    // ray-traced shadow wedge stretching away from the light across the floor.
    const float pool = 1.0 / (1.0 + 1.6 * lightDist * lightDist);
    const vec3 lightColor = vec3(1.00, 0.72, 0.38);
    const float shadowVisibility = mix(0.07, 1.0, rtShadow);
    vec3 rgb = floorColor + lightColor * (pool * shadowVisibility * intensity * 0.28);

    // ---- Step 11: optional planar floor reflections (--reflections) -----------
    if (camera.rtParams.y > 0.5) {
        const vec3 viewDir = normalize(fragViewDir);
        // Reflect the camera view ray off the z = 0 floor (+Z normal) so it
        // climbs into the extruded sprite boxes.
        const vec3 mirrorDir = reflect(viewDir, vec3(0.0, 0.0, 1.0));
        const int extraRays = shadowSamples <= 1 ? 2 : (shadowSamples == 2 ? 1 : 0);
        const int reflectionSamples = 1 + extraRays;

        // Step 15: Reflection decimation (1=full, 2=checkerboard, 4=2x2 block).
        // Only a subset of pixels trace the expensive reflection rays.
        const uint reflDecimation = uint(camera.reflParams.x + 0.5);
        bool traceReflection = true;
        if (reflDecimation > 1u) {
            // Checkerboard pattern for 2x, 2x2 block pattern for 4x.
            // Use pixel coordinates + hash for stable pattern across frames.
            vec2 pixelCoord = gl_FragCoord.xy;
            if (reflDecimation == 2u) {
                // Checkerboard: (x+y) % 2 == 0 traces, others skip
                traceReflection = (mod(pixelCoord.x + pixelCoord.y, 2.0) < 1.0);
            } else if (reflDecimation >= 4u) {
                // 2x2 block: only 1 in 4 pixels traces (top-left of each 2x2)
                traceReflection = (mod(pixelCoord.x, 2.0) < 1.0) && (mod(pixelCoord.y, 2.0) < 1.0);
            }
        }

        vec3 reflColor = vec3(0.0);
        if (traceReflection) {
            const vec3 viewDir = normalize(fragViewDir);
            // Reflect the camera view ray off the z = 0 floor (+Z normal) so it
            // climbs into the extruded sprite boxes.
            const vec3 mirrorDir = reflect(viewDir, vec3(0.0, 0.0, 1.0));
            const int extraRays = shadowSamples <= 1 ? 2 : (shadowSamples == 2 ? 1 : 0);
            const int reflectionSamples = 1 + extraRays;

            // Sprites in the light pool reflect brighter; far from it they dim.
            const float spriteShade = 0.45 + 0.65 * clamp(pool * intensity, 0.0, 1.0);
            const vec3 origin = vec3(fragWorldPos, 0.0);

            vec3 reflSum = traceReflectionRay(origin, mirrorDir, spriteShade);
            if (extraRays > 0) {
                // Fixed-roughness glossy blur: extra rays on a small cone around the
                // mirror direction (golden-angle pattern rotated by the pixel hash).
                const float kGoldenAngle = 2.399963229728653;
                const vec3 tangent = normalize(cross(mirrorDir, vec3(1.0, 0.0, 0.0)));
                const vec3 bitangent = cross(mirrorDir, tangent);
                for (int i = 1; i < reflectionSamples; ++i) {
                    const float fi = float(i);
                    const float theta = fi * kGoldenAngle + pixelHash * 6.28318530718;
                    const float radius = kBlurRoughness * sqrt(fi / float(extraRays));
                    const vec3 blurDir = normalize(
                        mirrorDir + radius * (cos(theta) * tangent + sin(theta) * bitangent));
                    reflSum += traceReflectionRay(origin, blurDir, spriteShade);
                }
            }
            reflColor = reflSum / float(reflectionSamples);
        } else {
            // Decimated pixel: use a cheaper approximation.
            // Blend between floor color and a dark reflection fallback.
            const vec3 viewDir = normalize(fragViewDir);
            const float grazing = 1.0 - clamp(-viewDir.z, 0.0, 1.0);
            const float gloss = 0.34 + 0.35 * grazing;
            reflColor = vec3(0.02, 0.02, 0.03) * (0.5 + 0.5 * pool * intensity);
        }

        // Glossy floor: blend toward the reflection with a mild grazing boost.
        const float grazing = 1.0 - clamp(-viewDir.z, 0.0, 1.0);
        const float gloss = 0.34 + 0.35 * grazing;
        rgb = mix(rgb, reflColor, gloss);
    }

    outColor = vec4(rgb, 1.0);
}
