// blood_render main shader module.
//
// Phase A (forward): instanced PBR forward pass with one directional light.
// Phase B (visibility buffer): a cheap id-only depth pass writes (instance, triangle)
// per pixel, then a fullscreen resolve pass fetches the triangle attributes from the
// storage buffers and shades each visible pixel once.

const PI: f32 = 3.141592653589793;

struct Frame {
    view_proj: mat4x4<f32>,
    eye: vec4<f32>,
    light_dir: vec4<f32>,   // xyz = direction toward the light, w = intensity
    light_color: vec4<f32>,
    ambient: vec4<f32>,
    screen: vec4<f32>,      // width, height, 1/width, 1/height
    frustum: array<vec4<f32>, 6>,
    counts: vec4<u32>,      // instance count, mesh count, mode, 0
    shadow_vp: mat4x4<f32>,
    shadow_params: vec4<f32>, // x = bias, y = normal bias, z = strength, w = enabled
};

// 64 bytes: four aligned vec4 lanes per vertex.
struct GpuVertex {
    p: vec4<f32>,           // xyz = position, w = 1
    n: vec4<f32>,           // xyz = normal
    t: vec4<f32>,           // xyz = tangent, w = handedness
    uv: vec4<f32>,          // xy = texcoord
};

// 160 bytes: two matrices of normal rows avoid per-vertex inverse math.
struct GpuInstance {
    model: mat4x4<f32>,
    normal0: vec4<f32>,
    normal1: vec4<f32>,
    normal2: vec4<f32>,
    tint: vec4<f32>,
    sphere: vec4<f32>,      // xyz = world center, w = radius
    mesh_mat: vec4<u32>,    // x = mesh index, y = material index, z/w = 0
};

// 64 bytes.
struct GpuMaterial {
    base_color: vec4<f32>,
    params: vec4<f32>,      // x = metallic factor, y = roughness factor, z = normal scale, w = occlusion
    layers: vec4<u32>,      // x = base layer, y = normal layer, z = metallic-roughness layer
    emissive: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> vertices: array<GpuVertex>;
@group(0) @binding(2) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(3) var<storage, read> materials: array<GpuMaterial>;
@group(0) @binding(4) var base_tex: texture_2d_array<f32>;
@group(0) @binding(5) var normal_tex: texture_2d_array<f32>;
@group(0) @binding(6) var mr_tex: texture_2d_array<f32>;
@group(0) @binding(7) var samp: sampler;
@group(0) @binding(8) var<storage, read> joint_matrices: array<mat4x4<f32>>;
@group(0) @binding(9) var<storage, read> skin_joints: array<vec4<u32>>;
@group(0) @binding(10) var<storage, read> skin_weights: array<vec4<f32>>;
@group(0) @binding(11) var shadow_tex: texture_depth_2d;

// Group 1 is used by the visibility-buffer resolve pass only.
@group(1) @binding(0) var vis_tex: texture_2d<u32>;

fn apply_normal(inst: GpuInstance, n: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(inst.normal0.xyz, n),
        dot(inst.normal1.xyz, n),
        dot(inst.normal2.xyz, n),
    );
}

struct WorldVertex {
    p: vec3<f32>,
    n: vec3<f32>,
    t: vec4<f32>,
};

// Transforms one vertex to world space. Skinned instances (mesh_mat.w > 0) blend up
// to four joint matrices stored at mesh_mat.z; other instances use the model matrix.
fn world_vertex(inst: GpuInstance, vid: u32, v: GpuVertex) -> WorldVertex {
    var o: WorldVertex;
    if (inst.mesh_mat.w == 0u) {
        o.p = (inst.model * vec4<f32>(v.p.xyz, 1.0)).xyz;
        o.n = apply_normal(inst, v.n.xyz);
        o.t = vec4<f32>(apply_normal(inst, v.t.xyz), v.t.w);
        return o;
    }
    let j = skin_joints[vid];
    let w = skin_weights[vid];
    let base = inst.mesh_mat.z;
    let last = arrayLength(&joint_matrices) - 1u;
    var m = mat4x4<f32>(vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0), vec4<f32>(0.0));
    var wsum = 0.0;
    for (var i = 0u; i < 4u; i = i + 1u) {
        let wi = w[i];
        if (wi > 0.0) {
            let idx = min(base + j[i], last);
            m = m + joint_matrices[idx] * wi;
            wsum = wsum + wi;
        }
    }
    o.p = v.p.xyz;
    o.n = v.n.xyz;
    o.t = v.t;
    if (wsum > 1e-6) {
        let inv = 1.0 / wsum;
        o.p = (m * vec4<f32>(v.p.xyz, 1.0)).xyz * inv;
        o.n = (m * vec4<f32>(v.n.xyz, 0.0)).xyz * inv;
        o.t = vec4<f32>((m * vec4<f32>(v.t.xyz, 0.0)).xyz * inv, v.t.w);
    }
    return o;
}

const SHADOW_SIZE: f32 = 1024.0;

// Single-cascade directional shadow: 3x3 PCF against the shadow depth map.
fn shadow_factor(world_pos: vec3<f32>, geom_n: vec3<f32>, l: vec3<f32>) -> f32 {
    if (frame.shadow_params.w <= 0.0) {
        return 1.0;
    }
    let biased = world_pos + geom_n * frame.shadow_params.y + l * frame.shadow_params.x;
    let clip = frame.shadow_vp * vec4<f32>(biased, 1.0);
    let ndc = clip.xyz / max(clip.w, 1e-6);
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, ndc.y * 0.5 + 0.5);
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }
    let base = vec2<i32>(floor(uv * SHADOW_SIZE));
    var lit = 0.0;
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            let p = clamp(base + vec2<i32>(x, y), vec2<i32>(0), vec2<i32>(1023));
            let d = textureLoad(shadow_tex, p, 0);
            lit = lit + select(0.0, 1.0, ndc.z - frame.shadow_params.x <= d);
        }
    }
    return mix(1.0, lit / 9.0, clamp(frame.shadow_params.z, 0.0, 1.0));
}

fn tonemap(c: vec3<f32>) -> vec3<f32> {
    let x = c * 0.7;
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Cook-Torrance metallic-roughness direct light plus a small ambient term.
fn shade(material_index: u32, world_pos: vec3<f32>, n_in: vec3<f32>, uv: vec2<f32>, tangent_in: vec4<f32>, tint: vec4<f32>) -> vec3<f32> {
    let m = materials[material_index];

    let base_sample = textureSampleLevel(base_tex, samp, uv, i32(m.layers.x), 0.0);
    let mr_sample = textureSampleLevel(mr_tex, samp, uv, i32(m.layers.z), 0.0);
    let n_sample = textureSampleLevel(normal_tex, samp, uv, i32(m.layers.y), 0.0);

    let base_color = base_sample.rgb * m.base_color.rgb * tint.rgb;
    let metallic = clamp(mr_sample.b * m.params.x, 0.0, 1.0);
    let roughness = clamp(mr_sample.g * m.params.y, 0.04, 1.0);

    let n_geom = normalize(n_in);
    let t_in = tangent_in.xyz - n_geom * dot(n_geom, tangent_in.xyz);
    let t_len = length(t_in);
    let t = select(vec3<f32>(1.0, 0.0, 0.0), t_in / max(t_len, 1e-5), t_len > 1e-5);
    let b = cross(n_geom, t) * select(1.0, -1.0, tangent_in.w < 0.0);
    let nm = n_sample.xyz * 2.0 - vec3<f32>(1.0);
    let n = normalize(t * (nm.x * m.params.z) + b * (nm.y * m.params.z) + n_geom * nm.z);

    let v = normalize(frame.eye.xyz - world_pos);
    let l = normalize(frame.light_dir.xyz);
    let h = normalize(v + l);

    let n_dot_l = max(dot(n, l), 0.0);
    let n_dot_v = max(dot(n, v), 1e-4);
    let n_dot_h = max(dot(n, h), 0.0);
    let v_dot_h = max(dot(v, h), 0.0);

    let f0 = mix(vec3<f32>(0.04), base_color, vec3<f32>(metallic));
    let fresnel = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - v_dot_h, 5.0);

    let a = roughness * roughness;
    let a2 = a * a;
    let denom = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    let distribution = a2 / (PI * denom * denom + 1e-7);

    let k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
    let g_v = n_dot_v / (n_dot_v * (1.0 - k) + k);
    let g_l = n_dot_l / (n_dot_l * (1.0 - k) + k);
    let specular = distribution * g_v * g_l / (4.0 * n_dot_v * max(n_dot_l, 1e-4) + 1e-4);

    let kd = (vec3<f32>(1.0) - fresnel) * (1.0 - metallic);
    let radiance = frame.light_color.rgb * frame.light_dir.w;
    let shadow = shadow_factor(world_pos, n_geom, l);
    let direct = (kd * base_color / PI + fresnel * specular) * radiance * n_dot_l * shadow;

    let ao = mix(1.0, mr_sample.r, m.params.w);
    let ambient = frame.ambient.rgb * (base_color * (1.0 - metallic) + f0 * metallic * 0.5) * ao;

    return direct + ambient + m.emissive.rgb;
}

// ---------------------------------------------------------------------------
// Phase A: forward instanced PBR
// ---------------------------------------------------------------------------

struct ForwardOut {
    @builtin(position) position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tangent: vec4<f32>,
    @location(4) tint: vec4<f32>,
    @location(5) @interpolate(flat) material_index: u32,
};

@vertex
fn vs_forward(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> ForwardOut {
    let v = vertices[vid];
    let inst = instances[iid];
    let sv = world_vertex(inst, vid, v);
    let wp = vec4<f32>(sv.p, 1.0);
    var o: ForwardOut;
    o.position = frame.view_proj * wp;
    o.world_pos = sv.p;
    o.normal = sv.n;
    o.tangent = sv.t;
    o.uv = v.uv.xy;
    o.tint = inst.tint;
    o.material_index = inst.mesh_mat.y;
    return o;
}

@fragment
fn fs_forward(in: ForwardOut) -> @location(0) vec4<f32> {
    let c = shade(in.material_index, in.world_pos, in.normal, in.uv, in.tangent, in.tint);
    return vec4<f32>(tonemap(c), 1.0);
}

// ---------------------------------------------------------------------------
// Phase B pass 1: visibility buffer (ids only, no shading)
// ---------------------------------------------------------------------------

struct VisOut {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) ids: vec2<u32>,
};

@vertex
fn vs_shadow(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> @builtin(position) vec4<f32> {
    let v = vertices[vid];
    let inst = instances[iid];
    let sv = world_vertex(inst, vid, v);
    return frame.shadow_vp * vec4<f32>(sv.p, 1.0);
}

@vertex
fn vs_vis(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VisOut {
    let v = vertices[vid];
    let inst = instances[iid];
    let sv = world_vertex(inst, vid, v);
    let wp = vec4<f32>(sv.p, 1.0);
    var o: VisOut;
    o.position = frame.view_proj * wp;
    o.ids = vec2<u32>(iid + 1u, vid / 3u);
    return o;
}

@fragment
fn fs_vis(in: VisOut) -> @location(0) vec2<u32> {
    return in.ids;
}

// ---------------------------------------------------------------------------
// Phase B pass 2: resolve visibility buffer, shade visible pixels only
// ---------------------------------------------------------------------------

struct ResolveOut {
    @builtin(position) position: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_resolve(@builtin(vertex_index) vid: u32) -> ResolveOut {
    var corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = corners[vid];
    var o: ResolveOut;
    o.position = vec4<f32>(p, 0.0, 1.0);
    o.ndc = p;
    return o;
}

fn project_to_pixel(world: vec3<f32>, w_clip: f32) -> vec2<f32> {
    let c = frame.view_proj * vec4<f32>(world, 1.0);
    let inv_w = 1.0 / max(w_clip, 1e-6);
    let ndc = c.xyz * inv_w;
    return vec2<f32>(
        (ndc.x * 0.5 + 0.5) * frame.screen.x,
        (0.5 - ndc.y * 0.5) * frame.screen.y,
    );
}

@fragment
fn fs_resolve(in: ResolveOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.position.xy);
    let ids = textureLoad(vis_tex, px, 0);
    if (ids.x == 0u) {
        return vec4<f32>(0.02, 0.025, 0.035, 1.0);
    }

    let inst = instances[ids.x - 1u];
    let tri = ids.y;
    let v0 = vertices[tri * 3u + 0u];
    let v1 = vertices[tri * 3u + 1u];
    let v2 = vertices[tri * 3u + 2u];

    let a0 = world_vertex(inst, tri * 3u + 0u, v0);
    let a1 = world_vertex(inst, tri * 3u + 1u, v1);
    let a2 = world_vertex(inst, tri * 3u + 2u, v2);
    let w0 = vec4<f32>(a0.p, 1.0);
    let w1 = vec4<f32>(a1.p, 1.0);
    let w2 = vec4<f32>(a2.p, 1.0);

    let c0 = frame.view_proj * w0;
    let c1 = frame.view_proj * w1;
    let c2 = frame.view_proj * w2;
    let s0 = project_to_pixel(w0.xyz, c0.w);
    let s1 = project_to_pixel(w1.xyz, c1.w);
    let s2 = project_to_pixel(w2.xyz, c2.w);

    let p = in.position.xy;
    let denom = (s1.y - s2.y) * (s0.x - s2.x) + (s2.x - s1.x) * (s0.y - s2.y);
    let safe_denom = select(1.0, denom, abs(denom) > 1e-12);
    var b0 = ((s1.y - s2.y) * (p.x - s2.x) + (s2.x - s1.x) * (p.y - s2.y)) / safe_denom;
    var b1 = ((s2.y - s0.y) * (p.x - s2.x) + (s0.x - s2.x) * (p.y - s2.y)) / safe_denom;
    var b2 = 1.0 - b0 - b1;
    b0 = max(b0, 0.0);
    b1 = max(b1, 0.0);
    b2 = max(b2, 0.0);

    // Perspective-correct weights.
    let q0 = b0 / max(c0.w, 1e-6);
    let q1 = b1 / max(c1.w, 1e-6);
    let q2 = b2 / max(c2.w, 1e-6);
    let q_sum = max(q0 + q1 + q2, 1e-12);
    let i0 = q0 / q_sum;
    let i1 = q1 / q_sum;
    let i2 = q2 / q_sum;

    let world_pos = w0.xyz * i0 + w1.xyz * i1 + w2.xyz * i2;
    let normal = a0.n * i0 + a1.n * i1 + a2.n * i2;
    let tangent = vec4<f32>(a0.t.xyz * i0 + a1.t.xyz * i1 + a2.t.xyz * i2, a0.t.w);
    let uv = v0.uv.xy * i0 + v1.uv.xy * i1 + v2.uv.xy * i2;

    let c = shade(inst.mesh_mat.y, world_pos, normal, uv, tangent, inst.tint);
    return vec4<f32>(tonemap(c), 1.0);
}
