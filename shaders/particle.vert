// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
//
// Particles are drawn as camera-facing quads (instanced triangle strip, 4
// vertices per particle) shaded as spheres in the fragment shader. Unlike
// gl_PointSize sprites this has no implementation-defined size limit and scales
// correctly with perspective when zooming.
//
// Position and velocity come from the particle buffer bound as a per-instance
// vertex buffer (stride 32): GLES 3.1 does not guarantee SSBO access in vertex
// shaders (GL_MAX_VERTEX_SHADER_STORAGE_BLOCKS may be 0).

#ifdef VULKAN
#define VERTEX_ID gl_VertexIndex
#else
#define VERTEX_ID gl_VertexID
#endif

layout(location = 0) in vec4 in_position;
layout(location = 1) in vec4 in_velocity;

layout(std140, binding = 2) uniform frame_params
{
    mat4 view;
    mat4 projection;
    vec4 box_size; // xyz: container extents
    vec4 style;    // x: sphere radius [m], y: 1 / speed that maps to the brightest colour
}
frame;

layout(location = 0) out vec2 out_uv;
layout(location = 1) out vec3 out_color;

void main()
{
    vec2 corner = vec2(float(VERTEX_ID & 1), float((VERTEX_ID >> 1) & 1)) * 2.0 - 1.0;
    vec4 view_position = frame.view * vec4(in_position.xyz, 1.0);
    view_position.xy += corner * frame.style.x;
    gl_Position = frame.projection * view_position;
    out_uv = corner;

    float t = clamp(length(in_velocity.xyz) * frame.style.y, 0.0, 1.0);
    vec3 deep = vec3(0.04, 0.22, 0.62);
    vec3 mid = vec3(0.18, 0.62, 0.95);
    vec3 foam = vec3(0.92, 0.97, 1.0);
    out_color = t < 0.5 ? mix(deep, mid, t * 2.0) : mix(mid, foam, t * 2.0 - 1.0);
}
