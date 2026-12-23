#version 450

// Full-screen "floor" pass drawn before the sprites. No vertex buffer: a single
// oversized triangle is built from gl_VertexIndex. Each vertex is unprojected
// through the camera (inverse viewProj) and intersected with the z = 0 gameplay
// plane, so the fragment shader receives the true world XY of the floor point
// under the pixel (the origin of its ray query).

layout(location = 0) out vec2 fragWorldPos;
layout(location = 1) out vec3 fragViewDir;  // normalized camera view ray (eye -> floor)

layout(set = 0, binding = 0) uniform CameraUBO {
    mat4 viewProj;
    vec4 light;
    vec4 rtParams;  // x = rt samples, y = reflections, z = light disk radius, w = time
} camera;

void main() {
    // 0 -> (-1,-1), 1 -> (3,-1), 2 -> (-1,3) in NDC.
    const vec2 ndc = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2)) * 2.0 - 1.0;
    gl_Position = vec4(ndc, 0.0, 1.0);

    // Unproject the near and far points of the pixel's view ray, then intersect
    // that ray with the gameplay plane z = 0 (perspective-correct for any camera).
    const mat4 invViewProj = inverse(camera.viewProj);
    const vec4 nearH = invViewProj * vec4(ndc, 0.0, 1.0);
    const vec4 farH = invViewProj * vec4(ndc, 1.0, 1.0);
    const vec3 nearPoint = nearH.xyz / nearH.w;
    const vec3 farPoint = farH.xyz / farH.w;
    const vec3 ray = farPoint - nearPoint;
    const float t = -nearPoint.z / ray.z;
    fragWorldPos = (nearPoint + t * ray).xy;
    fragViewDir = normalize(ray);
}
