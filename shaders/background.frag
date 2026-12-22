#version 460
#extension GL_EXT_ray_query : enable

// Ray-traced 2D floor: one shadow ray per pixel toward the orbiting light.
// Where a sprite box (BLAS instanced in the TLAS) lies between the floor point
// and the light, the warm light pool is blocked -> a crisp ray-traced shadow
// stretching away from the light.

layout(location = 0) in vec2 fragWorldPos;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform CameraUBO {
    mat4 viewProj;
    vec4 light;
} camera;

layout(set = 0, binding = 3) uniform accelerationStructureEXT tlas;

void main() {
    const float intensity = max(camera.light.z, 0.0);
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

    // Subtle checker on the dark floor so shadows and the light pool read clearly.
    // Linear values are kept low because the swapchain is sRGB (~0.008 linear is
    // already a dark charcoal on screen).
    const vec2 cell = floor(fragWorldPos * 4.0);
    const float checker = mod(cell.x + cell.y, 2.0);
    const vec3 floorColor = mix(vec3(0.005, 0.007, 0.016), vec3(0.010, 0.013, 0.027), checker);

    // Warm light pool around the orbiting light. Where a sprite box blocks the
    // shadow ray (rtShadow = 0), only a small ambient term survives -> a crisp
    // ray-traced shadow wedge stretching away from the light across the floor.
    const float pool = 1.0 / (1.0 + 1.6 * lightDist * lightDist);
    const vec3 lightColor = vec3(1.00, 0.72, 0.38);
    const float shadowVisibility = mix(0.07, 1.0, rtShadow);
    const vec3 rgb = floorColor +
                     lightColor * (pool * shadowVisibility * intensity * 0.28);
    outColor = vec4(rgb, 1.0);
}
