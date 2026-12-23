#version 460
#extension GL_EXT_nonuniform_qualifier : enable
#extension GL_EXT_ray_query : enable

// Step 9 (GPU-driven entities): fragment shader for the GPU-driven decorative
// entities emitted by entity.mesh. Same look and N-sample 2D lighting /
// ray-traced shadow as sprite.frag, except the per-entity tint, texture index
// and rotation arrive from the mesh shader as per-vertex outputs instead of
// push constants (there is a single indirect mesh draw for all entities).

layout(location = 0) flat in vec4 fragTint;
layout(location = 1) in vec2 fragTexCoord;
layout(location = 2) in vec2 fragLocalPos;
layout(location = 3) in vec2 fragWorldPos;
layout(location = 4) flat in uint fragTextureIndex;
layout(location = 5) flat in float fragRot;

layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform CameraUBO {
    mat4 viewProj;
    vec4 light;     // xy = orbiting light, z = intensity, w = time
    vec4 rtParams;  // x = rt samples, y = reflections, z = light disk radius, w = time
} camera;

layout(set = 0, binding = 1) uniform sampler2D textures[];
layout(set = 0, binding = 3) uniform accelerationStructureEXT tlas;

// Fixed per-pixel hash (no temporal noise): rotates the shadow sample set.
float hash12(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

// Step 11 soft shadow: average visibility over `samples` shadow rays toward
// points on the light disk (1 = exact center-sample 1-ray baseline).
float entityShadowVisibility(vec2 originXY, vec2 lightCenter, float diskRadius,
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
    vec4 texel = texture(textures[nonuniformEXT(int(fragTextureIndex))], fragTexCoord);
    // Fully transparent texels contribute nothing: skip tinting + the ray query.
    if (texel.a <= 0.004) {
        discard;
    }

    vec3 base = texel.rgb;
    float grey = dot(base, vec3(0.299, 0.587, 0.114));
    vec3 stateColor = clamp(mix(base, vec3(grey), 0.85) * 1.35, 0.0, 1.0) * fragTint.rgb;
    bool tinted = min(fragTint.r, min(fragTint.g, fragTint.b)) < 0.99;
    vec3 rgb = tinted ? stateColor : base;

    // ---- Ray-traced 2D lighting: soft shadow rays over the light disk --------
    // The TLAS holds the 6 gameplay + entityCount decorative unit boxes (sprite
    // footprint extruded from z = -0.06 to +scale). Each shadow ray goes from
    // this fragment to a sample on the light disk; the visibility is averaged
    // over `camera.rtParams.x` samples (1 = center ray baseline, 2/4/8 = soft).
    const int shadowSamples = clamp(int(camera.rtParams.x + 0.5), 1, 8);
    const float rtShadow = entityShadowVisibility(
        fragWorldPos, camera.light.xy, camera.rtParams.z, shadowSamples,
        hash12(gl_FragCoord.xy));
    const vec2 toLight = camera.light.xy - fragWorldPos;
    const float lightDist = length(toLight);
    const vec3 lightDir = vec3(toLight / max(lightDist, 1e-4), 0.0);

    // Local light direction = normalize(transpose(mat3(model)) * lightDir).
    // model = Rz(rot) * S(scale), so after normalization this is Rz(-rot) * lightDir.
    const float c = cos(fragRot);
    const float s = sin(fragRot);
    const vec3 toLightLocal =
        normalize(vec3(c * lightDir.x + s * lightDir.y, -s * lightDir.x + c * lightDir.y, 0.0));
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
    outColor = vec4(rgb, texel.a * fragTint.a);
}
