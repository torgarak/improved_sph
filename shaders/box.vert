// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
//
// The 12 edges of the container, drawn as a 24-vertex line list without any
// vertex buffer: the corner is decoded from a constant index table.

#ifdef VULKAN
#define VERTEX_ID gl_VertexIndex
#else
#define VERTEX_ID gl_VertexID
#endif

layout(std140, binding = 2) uniform frame_params
{
    mat4 view;
    mat4 projection;
    vec4 box_size;
    vec4 style;
}
frame;

// clang-format off
const int edges[24] = int[24](
    0, 1, 2, 3, 4, 5, 6, 7,  // along x
    0, 2, 1, 3, 4, 6, 5, 7,  // along y
    0, 4, 1, 5, 2, 6, 3, 7); // along z
// clang-format on

void main()
{
    int corner = edges[VERTEX_ID];
    vec3 unit = vec3(float(corner & 1), float((corner >> 1) & 1), float((corner >> 2) & 1));
    gl_Position = frame.projection * frame.view * vec4(unit * frame.box_size.xyz, 1.0);
}
