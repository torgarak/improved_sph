// Copyright (c) 2017-2026, Samuel Ivan Gunadi. MIT License.
//
// Sphere impostor: discard outside the unit disc, light with the reconstructed
// view-space normal.

layout(location = 0) in vec2 in_uv;
layout(location = 1) in vec3 in_color;

layout(location = 0) out vec4 out_color;

void main()
{
    float r2 = dot(in_uv, in_uv);
    if (r2 > 1.0) {
        discard;
    }
    vec3 normal = vec3(in_uv, sqrt(1.0 - r2));
    vec3 light = normalize(vec3(0.35, 0.6, 0.7));
    float diffuse = max(dot(normal, light), 0.0);
    vec3 half_vector = normalize(light + vec3(0.0, 0.0, 1.0));
    float specular = pow(max(dot(normal, half_vector), 0.0), 48.0);
    out_color = vec4(in_color * (0.3 + 0.7 * diffuse) + vec3(0.35 * specular), 1.0);
}
