// blood_render compute pass: GPU frustum culling.
//
// One invocation per instance tests the instance's world-space bounding sphere against
// the six frustum planes and writes one DrawIndexedIndirect argument block. Hidden
// instances get instance_count = 0 so the indirect draw skips them without CPU readback.

struct Frame {
    view_proj: mat4x4<f32>,
    eye: vec4<f32>,
    light_dir: vec4<f32>,
    light_color: vec4<f32>,
    ambient: vec4<f32>,
    screen: vec4<f32>,
    frustum: array<vec4<f32>, 6>,
    counts: vec4<u32>,      // x = instance count
    shadow_vp: mat4x4<f32>,
    shadow_params: vec4<f32>,
};

struct GpuInstance {
    model: mat4x4<f32>,
    normal0: vec4<f32>,
    normal1: vec4<f32>,
    normal2: vec4<f32>,
    tint: vec4<f32>,
    sphere: vec4<f32>,
    mesh_mat: vec4<u32>,
};

struct MeshMeta {
    first_index: u32,
    index_count: u32,
    material: u32,
    pad: u32,
};

struct DrawArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: u32,
    first_instance: u32,
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(2) var<storage, read> meshes: array<MeshMeta>;
@group(0) @binding(3) var<storage, read_write> commands: array<DrawArgs>;

@compute @workgroup_size(64)
fn cs_cull(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= frame.counts.x) {
        return;
    }
    let inst = instances[i];
    var visible = inst.sphere.w >= 0.0;
    for (var p = 0u; p < 6u; p = p + 1u) {
        let plane = frame.frustum[p];
        if (dot(plane.xyz, inst.sphere.xyz) + plane.w < -inst.sphere.w) {
            visible = false;
        }
    }
    var cmd: DrawArgs;
    cmd.index_count = 0u;
    cmd.instance_count = 0u;
    cmd.first_index = 0u;
    cmd.base_vertex = 0u;
    cmd.first_instance = 0u;
    if (visible) {
        let mesh_info = meshes[inst.mesh_mat.x];
        cmd.index_count = mesh_info.index_count;
        cmd.instance_count = 1u;
        cmd.first_index = mesh_info.first_index;
        cmd.first_instance = i;
    }
    commands[i] = cmd;
}
