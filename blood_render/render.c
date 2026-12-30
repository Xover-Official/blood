// blood_render: wgpu-native (Vulkan) 3D renderer wrapper for Blood.
//
// Reuses the Linux wgpu-native setup from pkg/ui: wgpu-native v29 headers and library
// (include/webgpu/webgpu.h + wgpu.h, libwgpu_native.so), Vulkan backend only, C23.
//
// Phase A: XCB window (or headless offscreen target), glTF/GLB mesh + PBR material data
//          uploaded from Blood, instanced forward PBR draws with one directional light.
// Phase B: compute-shader frustum culling writes DrawIndexedIndirect args, a visibility
//          pass writes (instance, triangle) ids, and a resolve pass shades only visible pixels.
#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <math.h>
#include <poll.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <xcb/xcb.h>
#include <webgpu/webgpu.h>
#include <webgpu/wgpu.h>

// .inc files are tracked as header dependencies by Blood's native object cache.
static const char br_shaders_wgsl[] = {
#embed "shaders.wgsl.inc" suffix(,)
    0
};
static const char br_cull_wgsl[] = {
#embed "cull.wgsl.inc" suffix(,)
    0
};

// ---------------------------------------------------------------------------
// GPU layouts (must match shaders.wgsl.inc and cull.wgsl.inc)
// ---------------------------------------------------------------------------

typedef struct {
    float p[4];   // xyz = position, w = 1
    float n[4];   // xyz = normal
    float t[4];   // xyz = tangent, w = handedness
    float uv[4];  // xy = texcoord
} GpuVertex;      // 64 bytes

typedef struct {
    float model[16];
    float normal0[4];
    float normal1[4];
    float normal2[4];
    float tint[4];
    float sphere[4];     // xyz = world center, w = radius
    uint32_t mesh_mat[4]; // x = mesh index, y = material index
} GpuInstance;          // 160 bytes

typedef struct {
    float base_color[4];
    float params[4];   // metallic, roughness, normal scale, occlusion strength
    uint32_t layers[4]; // base, normal, metallic-roughness, pad
    float emissive[4];
} GpuMaterial;         // 64 bytes

typedef struct {
    uint32_t first_index;
    uint32_t index_count;
    uint32_t material;
    uint32_t pad;
} GpuMeshMeta;         // 16 bytes

typedef struct {
    float view_proj[16];
    float eye[4];
    float light_dir[4];    // xyz = toward light, w = intensity
    float light_color[4];
    float ambient[4];
    float screen[4];       // width, height, 1/width, 1/height
    float frustum[6][4];   // xyz = normal, w = d
    uint32_t counts[4];    // instance count, mesh count, mode, 0
    float shadow_vp[16];   // directional light view-projection (orthographic)
    float shadow_params[4]; // x = bias, y = normal bias, z = strength, w = enabled
} FrameGpu;                // 336 bytes

_Static_assert(sizeof(GpuVertex) == 64, "GpuVertex must be 64 bytes");
_Static_assert(sizeof(GpuInstance) == 160, "GpuInstance must be 160 bytes");
_Static_assert(sizeof(GpuMaterial) == 64, "GpuMaterial must be 64 bytes");
_Static_assert(sizeof(GpuMeshMeta) == 16, "GpuMeshMeta must be 16 bytes");
_Static_assert(sizeof(FrameGpu) == 336, "FrameGpu must be 336 bytes");

typedef struct {
    uint32_t index_count;
    uint32_t instance_count;
    uint32_t first_index;
    uint32_t base_vertex;
    uint32_t first_instance;
} DrawArgs; // 20 bytes, matches DrawIndexedIndirect

#define BR_MAX_INSTANCES (1u << 20)
#define BR_MAX_MESHES (1u << 16)
#define BR_MAX_MATERIALS (1u << 12)
#define BR_MAX_LAYERS 256u

typedef struct {
    xcb_connection_t *conn;
    xcb_window_t win;
    xcb_atom_t wm_protocols;
    xcb_atom_t wm_delete;
    uint32_t key_esc;
    uint32_t key_v;
} BrWindow;

typedef struct {
    WGPUInstance instance;
    WGPUAdapter adapter;
    WGPUDevice device;
    WGPUQueue queue;
    bool headless;
    bool lost;
    bool configured;

    BrWindow win;
    WGPUSurface surface;
    WGPUTextureFormat target_format;
    WGPUPresentMode present_mode;
    WGPUCompositeAlphaMode alpha_mode;

    uint32_t width;
    uint32_t height;
    uint32_t target_w;
    uint32_t target_h;

    // Targets (headless render target, depth, visibility buffer)
    WGPUTexture target_tex;
    WGPUTextureView target_view;
    WGPUTexture depth_tex;
    WGPUTextureView depth_view;
    WGPUTexture vis_tex;
    WGPUTextureView vis_view;
    WGPUTexture shadow_tex;
    WGPUTextureView shadow_view;

    // Buffers
    WGPUBuffer vertex_buf;
    WGPUBuffer index_buf;
    WGPUBuffer instance_buf;
    WGPUBuffer material_buf;
    WGPUBuffer mesh_buf;
    WGPUBuffer indirect_buf;
    WGPUBuffer uniform_buf;
    WGPUBuffer joint_buf;
    WGPUBuffer skin_joints_buf;
    WGPUBuffer skin_weights_buf;
    uint64_t joint_capacity;
    uint32_t n_joints;
    uint32_t n_vertices;
    uint32_t n_indices;
    uint32_t n_instances;
    uint32_t n_meshes;
    uint32_t n_materials;

    // CPU copies of mesh and instance data
    GpuMeshMeta *mesh_meta;
    uint32_t *mesh_group_first;
    uint32_t *mesh_group_count;
    uint32_t *inst_mesh;
    uint32_t *inst_sorted_of_original;
    GpuInstance *instances_cpu;

    // Textures: kind 0 = baseColor (sRGB), 1 = normal, 2 = metallicRoughness
    WGPUTexture tex[3];
    WGPUTextureView tex_view[3];
    uint32_t tex_layers[3];
    WGPUSampler sampler;

    // Layouts, pipelines, bind groups
    WGPUBindGroupLayout render_bgl;
    WGPUBindGroupLayout shadow_bgl;
    WGPUBindGroupLayout compute_bgl;
    WGPUBindGroupLayout vis_bgl;
    WGPUPipelineLayout forward_pl;
    WGPUPipelineLayout vis_pl;
    WGPUPipelineLayout resolve_pl;
    WGPUPipelineLayout shadow_pl;
    WGPUPipelineLayout compute_pl;
    WGPUShaderModule sh_main;
    WGPUShaderModule sh_cull;
    WGPURenderPipeline forward_pipe;
    WGPURenderPipeline shadow_pipe;
    WGPURenderPipeline vis_pipe;
    WGPURenderPipeline resolve_pipe;
    WGPUComputePipeline cull_pipe;
    WGPUBindGroup render_bg;
    WGPUBindGroup shadow_bg;
    WGPUBindGroup compute_bg;
    WGPUBindGroup vis_bg;
    bool bindings_dirty;

    // Camera / light
    float view_proj[16];
    float eye[3];
    float light_dir[3];
    float light_color[4];
    float ambient[3];
    bool camera_set;
    float shadow_vp[16];
    float shadow_params[4];

    // Readback
    WGPUBuffer readback_buf;
    uint64_t readback_size;
    uint32_t readback_bpr;
    WGPUBuffer debug_buf;
    uint64_t debug_size;
    uint32_t last_visible;
    uint32_t last_triangles;
} BRenderer;

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

static void br_sleep_ms(uint32_t ms) {
    struct timespec ts = { (time_t)(ms / 1000u), (long)((ms % 1000u) * 1000000u) };
    nanosleep(&ts, NULL);
}

static WGPUStringView br_sv(const char *s) {
    return (WGPUStringView){ .data = s, .length = s ? strlen(s) : 0 };
}


static void br_release_buffer(WGPUBuffer *b) {
    if (*b) { wgpuBufferRelease(*b); *b = NULL; }
}

static void br_release_texture(WGPUTexture *t, WGPUTextureView *v) {
    if (*v) { wgpuTextureViewRelease(*v); *v = NULL; }
    if (*t) { wgpuTextureRelease(*t); *t = NULL; }
}

static void br_release_bind_groups(BRenderer *r) {
    if (r->render_bg) { wgpuBindGroupRelease(r->render_bg); r->render_bg = NULL; }
    if (r->shadow_bg) { wgpuBindGroupRelease(r->shadow_bg); r->shadow_bg = NULL; }
    if (r->compute_bg) { wgpuBindGroupRelease(r->compute_bg); r->compute_bg = NULL; }
    if (r->vis_bg) { wgpuBindGroupRelease(r->vis_bg); r->vis_bg = NULL; }
}

static WGPUBuffer br_make_buffer(BRenderer *r, WGPUBufferUsage usage, uint64_t size, const char *label) {
    if (size == 0u) size = 4u;
    WGPUBufferDescriptor bd = WGPU_BUFFER_DESCRIPTOR_INIT;
    bd.label = br_sv(label);
    bd.usage = usage | WGPUBufferUsage_CopyDst;
    bd.size = size;
    bd.mappedAtCreation = WGPU_FALSE;
    return wgpuDeviceCreateBuffer(r->device, &bd);
}

// ---------------------------------------------------------------------------
// Async callback waits (compiled with wgpu-native v29 callback API)
// ---------------------------------------------------------------------------

typedef struct {
    bool done;
    WGPUAdapter adapter;
    WGPUDevice device;
    WGPUMapAsyncStatus map_status;
} BrWait;

static void on_adapter(WGPURequestAdapterStatus status, WGPUAdapter adapter, WGPUStringView message, void *u1, void *u2) {
    (void)u2;
    BrWait *w = (BrWait *)u1;
    if (status == WGPURequestAdapterStatus_Success) w->adapter = adapter;
    else if (message.data) fprintf(stderr, "blood_render: adapter request failed: %.*s\n", (int)message.length, message.data);
    w->done = true;
}

static void on_device(WGPURequestDeviceStatus status, WGPUDevice device, WGPUStringView message, void *u1, void *u2) {
    (void)u2;
    BrWait *w = (BrWait *)u1;
    if (status == WGPURequestDeviceStatus_Success) w->device = device;
    else if (message.data) fprintf(stderr, "blood_render: device request failed: %.*s\n", (int)message.length, message.data);
    w->done = true;
}

static void on_map(WGPUMapAsyncStatus status, WGPUStringView message, void *u1, void *u2) {
    (void)u2;
    BrWait *w = (BrWait *)u1;
    w->map_status = status;
    if (status != WGPUMapAsyncStatus_Success && message.data) {
        fprintf(stderr, "blood_render: buffer map failed: %.*s\n", (int)message.length, message.data);
    }
    w->done = true;
}

static void on_device_lost(WGPUDevice const *device, WGPUDeviceLostReason reason, WGPUStringView message, void *u1, void *u2) {
    (void)device; (void)u2;
    BRenderer *r = (BRenderer *)u1;
    if (r) r->lost = true;
    if (reason != WGPUDeviceLostReason_Destroyed && message.data) {
        fprintf(stderr, "blood_render: device lost: %.*s\n", (int)message.length, message.data);
    }
}

static void on_error(WGPUDevice const *device, WGPUErrorType type, WGPUStringView message, void *u1, void *u2) {
    (void)device; (void)u1; (void)u2;
    if (message.data) {
        fprintf(stderr, "blood_render: wgpu error (%d): %.*s\n", (int)type, (int)message.length, message.data);
    }
}

// ---------------------------------------------------------------------------
// XCB window
// ---------------------------------------------------------------------------

static uint32_t br_keysym_to_keycode(xcb_connection_t *conn, xcb_keysym_t sym) {
    const xcb_setup_t *setup = xcb_get_setup(conn);
    xcb_keycode_t min_kc = setup->min_keycode;
    xcb_keycode_t max_kc = setup->max_keycode;
    xcb_get_keyboard_mapping_cookie_t cookie = xcb_get_keyboard_mapping(conn, min_kc, (uint8_t)(max_kc - min_kc + 1));
    xcb_get_keyboard_mapping_reply_t *reply = xcb_get_keyboard_mapping_reply(conn, cookie, NULL);
    if (!reply) return 0u;
    uint32_t result = 0u;
    int per = reply->keysyms_per_keycode;
    xcb_keysym_t *syms = xcb_get_keyboard_mapping_keysyms(reply);
    for (int k = 0; per > 0 && k <= (int)(max_kc - min_kc) && result == 0u; k++) {
        for (int j = 0; j < per; j++) {
            if (syms[k * per + j] == sym) { result = (uint32_t)(min_kc + k); break; }
        }
    }
    free(reply);
    return result;
}

static bool br_window_open(BRenderer *r, const char *title, uint32_t w, uint32_t h) {
    int screen_index = 0;
    xcb_connection_t *conn = xcb_connect(NULL, &screen_index);
    if (!conn || xcb_connection_has_error(conn)) {
        if (conn) xcb_disconnect(conn);
        return false;
    }
    const xcb_setup_t *setup = xcb_get_setup(conn);
    xcb_screen_iterator_t it = xcb_setup_roots_iterator(setup);
    for (int i = 0; i < screen_index && it.rem; i++) xcb_screen_next(&it);
    if (!it.rem) { xcb_disconnect(conn); return false; }
    xcb_screen_t *screen = it.data;

    xcb_window_t win = xcb_generate_id(conn);
    uint32_t mask = XCB_CW_BACK_PIXEL | XCB_CW_EVENT_MASK;
    uint32_t values[2] = {
        screen->black_pixel,
        XCB_EVENT_MASK_EXPOSURE | XCB_EVENT_MASK_STRUCTURE_NOTIFY | XCB_EVENT_MASK_KEY_PRESS,
    };
    xcb_create_window(conn, XCB_COPY_FROM_PARENT, win, screen->root, 0, 0, (uint16_t)w, (uint16_t)h, 0,
                      XCB_WINDOW_CLASS_INPUT_OUTPUT, screen->root_visual, mask, values);

    xcb_change_property(conn, XCB_PROP_MODE_REPLACE, win, XCB_ATOM_WM_NAME, XCB_ATOM_STRING, 8,
                        (uint32_t)strlen(title), title);

    xcb_intern_atom_cookie_t p_c = xcb_intern_atom(conn, 0, 12, "WM_PROTOCOLS");
    xcb_intern_atom_cookie_t d_c = xcb_intern_atom(conn, 0, 16, "WM_DELETE_WINDOW");
    xcb_intern_atom_reply_t *p_r = xcb_intern_atom_reply(conn, p_c, NULL);
    xcb_intern_atom_reply_t *d_r = xcb_intern_atom_reply(conn, d_c, NULL);
    if (p_r && d_r) {
        r->win.wm_protocols = p_r->atom;
        r->win.wm_delete = d_r->atom;
        xcb_change_property(conn, XCB_PROP_MODE_REPLACE, win, p_r->atom, XCB_ATOM_ATOM, 32, 1, &d_r->atom);
    }
    free(p_r);
    free(d_r);

    xcb_map_window(conn, win);
    xcb_flush(conn);

    r->win.conn = conn;
    r->win.win = win;
    r->win.key_esc = br_keysym_to_keycode(conn, 0xff1bu); // Escape
    r->win.key_v = br_keysym_to_keycode(conn, 0x0076u);   // 'v'
    r->width = w;
    r->height = h;
    return true;
}

static void br_window_close(BRenderer *r) {
    if (r->win.conn) {
        xcb_disconnect(r->win.conn);
        r->win.conn = NULL;
        r->win.win = 0u;
    }
}

// ---------------------------------------------------------------------------
// Target management
// ---------------------------------------------------------------------------

static void br_destroy_targets(BRenderer *r) {
    br_release_texture(&r->target_tex, &r->target_view);
    br_release_texture(&r->depth_tex, &r->depth_view);
    br_release_texture(&r->vis_tex, &r->vis_view);
    if (r->vis_bg) { wgpuBindGroupRelease(r->vis_bg); r->vis_bg = NULL; }
    r->target_w = 0u;
    r->target_h = 0u;
}

static bool br_make_targets(BRenderer *r, uint32_t w, uint32_t h) {
    if (w == 0u || h == 0u) return false;
    if (r->target_w == w && r->target_h == h && r->depth_view && r->vis_view && r->vis_bg) return true;
    br_destroy_targets(r);

    if (r->headless) {
        WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
        td.label = br_sv("target");
        td.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc;
        td.dimension = WGPUTextureDimension_2D;
        td.size = (WGPUExtent3D){ w, h, 1u };
        td.format = r->target_format;
        td.mipLevelCount = 1u;
        td.sampleCount = 1u;
        r->target_tex = wgpuDeviceCreateTexture(r->device, &td);
        r->target_view = r->target_tex ? wgpuTextureCreateView(r->target_tex, NULL) : NULL;
        if (!r->target_view) return false;
    }

    WGPUTextureDescriptor dd = WGPU_TEXTURE_DESCRIPTOR_INIT;
    dd.label = br_sv("depth");
    dd.usage = WGPUTextureUsage_RenderAttachment;
    dd.dimension = WGPUTextureDimension_2D;
    dd.size = (WGPUExtent3D){ w, h, 1u };
    dd.format = WGPUTextureFormat_Depth32Float;
    dd.mipLevelCount = 1u;
    dd.sampleCount = 1u;
    r->depth_tex = wgpuDeviceCreateTexture(r->device, &dd);
    r->depth_view = r->depth_tex ? wgpuTextureCreateView(r->depth_tex, NULL) : NULL;
    if (!r->depth_view) return false;

    WGPUTextureDescriptor vd = WGPU_TEXTURE_DESCRIPTOR_INIT;
    vd.label = br_sv("visibility");
    vd.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding;
    vd.dimension = WGPUTextureDimension_2D;
    vd.size = (WGPUExtent3D){ w, h, 1u };
    vd.format = WGPUTextureFormat_RG32Uint;
    vd.mipLevelCount = 1u;
    vd.sampleCount = 1u;
    r->vis_tex = wgpuDeviceCreateTexture(r->device, &vd);
    r->vis_view = r->vis_tex ? wgpuTextureCreateView(r->vis_tex, NULL) : NULL;
    if (!r->vis_view) return false;

    if (r->vis_bgl) {
        WGPUBindGroupEntry e = WGPU_BIND_GROUP_ENTRY_INIT;
        e.binding = 0u;
        e.textureView = r->vis_view;
        WGPUBindGroupDescriptor bgd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
        bgd.layout = r->vis_bgl;
        bgd.entryCount = 1u;
        bgd.entries = &e;
        r->vis_bg = wgpuDeviceCreateBindGroup(r->device, &bgd);
        if (!r->vis_bg) return false;
    }

    r->target_w = w;
    r->target_h = h;
    return true;
}

static bool br_configure_surface(BRenderer *r, uint32_t w, uint32_t h) {
    if (!r->surface || w == 0u || h == 0u) return false;
    WGPUSurfaceConfiguration cfg = WGPU_SURFACE_CONFIGURATION_INIT;
    cfg.device = r->device;
    cfg.format = r->target_format;
    cfg.usage = WGPUTextureUsage_RenderAttachment;
    cfg.width = w;
    cfg.height = h;
    cfg.presentMode = r->present_mode;
    cfg.alphaMode = r->alpha_mode;
    wgpuSurfaceConfigure(r->surface, &cfg);
    r->width = w;
    r->height = h;
    r->configured = true;
    return true;
}

// ---------------------------------------------------------------------------
// Pipelines and bind group layouts
// ---------------------------------------------------------------------------

static bool br_make_layouts(BRenderer *r) {
    WGPUBindGroupLayoutEntry e[12];
    memset(e, 0, sizeof(e));
    // Group 0, render passes: uniform, vertices, instances, materials, 3 texture arrays,
    // sampler, joint matrices, skin joints, skin weights, shadow map.
    e[0].binding = 0u;
    e[0].visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
    e[0].buffer.type = WGPUBufferBindingType_Uniform;
    e[1].binding = 1u;
    e[1].visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
    e[1].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
    e[2].binding = 2u;
    e[2].visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
    e[2].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
    e[3].binding = 3u;
    e[3].visibility = WGPUShaderStage_Fragment;
    e[3].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
    for (uint32_t b = 4u; b <= 6u; b++) {
        e[b].binding = b;
        e[b].visibility = WGPUShaderStage_Fragment;
        e[b].texture.sampleType = WGPUTextureSampleType_Float;
        e[b].texture.viewDimension = WGPUTextureViewDimension_2DArray;
    }
    e[7].binding = 7u;
    e[7].visibility = WGPUShaderStage_Fragment;
    e[7].sampler.type = WGPUSamplerBindingType_Filtering;
    for (uint32_t b = 8u; b <= 10u; b++) {
        e[b].binding = b;
        e[b].visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
        e[b].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
    }
    e[11].binding = 11u;
    e[11].visibility = WGPUShaderStage_Fragment;
    e[11].texture.sampleType = WGPUTextureSampleType_Depth;
    e[11].texture.viewDimension = WGPUTextureViewDimension_2D;

    WGPUBindGroupLayoutDescriptor ld = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
    ld.label = br_sv("render_bgl");
    ld.entryCount = 12u;
    ld.entries = e;
    r->render_bgl = wgpuDeviceCreateBindGroupLayout(r->device, &ld);
    if (!r->render_bgl) return false;

    // Shadow depth pass uses the same group 0 minus the shadow texture itself.
    ld.label = br_sv("shadow_bgl");
    ld.entryCount = 11u;
    r->shadow_bgl = wgpuDeviceCreateBindGroupLayout(r->device, &ld);
    if (!r->shadow_bgl) return false;

    // Group 0, compute culling: uniform, instances, mesh meta, indirect commands (read-write).
    WGPUBindGroupLayoutEntry ce[4];
    memset(ce, 0, sizeof(ce));
    ce[0].binding = 0u;
    ce[0].visibility = WGPUShaderStage_Compute;
    ce[0].buffer.type = WGPUBufferBindingType_Uniform;
    ce[1].binding = 1u;
    ce[1].visibility = WGPUShaderStage_Compute;
    ce[1].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
    ce[2].binding = 2u;
    ce[2].visibility = WGPUShaderStage_Compute;
    ce[2].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
    ce[3].binding = 3u;
    ce[3].visibility = WGPUShaderStage_Compute;
    ce[3].buffer.type = WGPUBufferBindingType_Storage;

    WGPUBindGroupLayoutDescriptor cd = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
    cd.label = br_sv("compute_bgl");
    cd.entryCount = 4u;
    cd.entries = ce;
    r->compute_bgl = wgpuDeviceCreateBindGroupLayout(r->device, &cd);
    if (!r->compute_bgl) return false;

    // Group 1, resolve: the visibility texture.
    WGPUBindGroupLayoutEntry ve[1];
    memset(ve, 0, sizeof(ve));
    ve[0].binding = 0u;
    ve[0].visibility = WGPUShaderStage_Fragment;
    ve[0].texture.sampleType = WGPUTextureSampleType_Uint;
    ve[0].texture.viewDimension = WGPUTextureViewDimension_2D;
    WGPUBindGroupLayoutDescriptor vdl = WGPU_BIND_GROUP_LAYOUT_DESCRIPTOR_INIT;
    vdl.label = br_sv("vis_bgl");
    vdl.entryCount = 1u;
    vdl.entries = ve;
    r->vis_bgl = wgpuDeviceCreateBindGroupLayout(r->device, &vdl);
    if (!r->vis_bgl) return false;

    WGPUFuture future = { 0 };
    (void)future;

    WGPUPipelineLayoutDescriptor pld = WGPU_PIPELINE_LAYOUT_DESCRIPTOR_INIT;
    pld.bindGroupLayoutCount = 1u;
    pld.bindGroupLayouts = &r->render_bgl;
    r->forward_pl = wgpuDeviceCreatePipelineLayout(r->device, &pld);
    r->vis_pl = wgpuDeviceCreatePipelineLayout(r->device, &pld);
    if (!r->forward_pl || !r->vis_pl) return false;

    WGPUBindGroupLayout resolve_layouts[2] = { r->render_bgl, r->vis_bgl };
    pld.bindGroupLayoutCount = 2u;
    pld.bindGroupLayouts = resolve_layouts;
    r->resolve_pl = wgpuDeviceCreatePipelineLayout(r->device, &pld);
    if (!r->resolve_pl) return false;

    pld.bindGroupLayoutCount = 1u;
    pld.bindGroupLayouts = &r->shadow_bgl;
    r->shadow_pl = wgpuDeviceCreatePipelineLayout(r->device, &pld);
    if (!r->shadow_pl) return false;
    pld.bindGroupLayouts = &r->compute_bgl;
    r->compute_pl = wgpuDeviceCreatePipelineLayout(r->device, &pld);
    if (!r->compute_pl) return false;
    return true;
}

static bool br_make_pipelines(BRenderer *r) {
    {
        WGPUShaderSourceWGSL wgsl = WGPU_SHADER_SOURCE_WGSL_INIT;
        wgsl.code = (WGPUStringView){ .data = br_shaders_wgsl, .length = sizeof(br_shaders_wgsl) - 1u };
        WGPUShaderModuleDescriptor smd = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
        smd.label = br_sv("main_shader");
        smd.nextInChain = &wgsl.chain;
        r->sh_main = wgpuDeviceCreateShaderModule(r->device, &smd);
        if (!r->sh_main) return false;
    }
    {
        WGPUShaderSourceWGSL wgsl = WGPU_SHADER_SOURCE_WGSL_INIT;
        wgsl.code = (WGPUStringView){ .data = br_cull_wgsl, .length = sizeof(br_cull_wgsl) - 1u };
        WGPUShaderModuleDescriptor smd = WGPU_SHADER_MODULE_DESCRIPTOR_INIT;
        smd.label = br_sv("cull_shader");
        smd.nextInChain = &wgsl.chain;
        r->sh_cull = wgpuDeviceCreateShaderModule(r->device, &smd);
        if (!r->sh_cull) return false;
    }

    WGPUDepthStencilState ds = WGPU_DEPTH_STENCIL_STATE_INIT;
    ds.format = WGPUTextureFormat_Depth32Float;
    ds.depthWriteEnabled = WGPUOptionalBool_True;
    ds.depthCompare = WGPUCompareFunction_Less;

    WGPUPrimitiveState prim = WGPU_PRIMITIVE_STATE_INIT;
    prim.topology = WGPUPrimitiveTopology_TriangleList;
    prim.frontFace = WGPUFrontFace_CCW;
    prim.cullMode = WGPUCullMode_Back;

    WGPUMultisampleState ms = WGPU_MULTISAMPLE_STATE_INIT;
    ms.count = 1u;

    // Forward pipeline
    {
        WGPUColorTargetState target = WGPU_COLOR_TARGET_STATE_INIT;
        target.format = r->target_format;
        WGPUFragmentState frag = WGPU_FRAGMENT_STATE_INIT;
        frag.module = r->sh_main;
        frag.entryPoint = br_sv("fs_forward");
        frag.targetCount = 1u;
        frag.targets = &target;
        WGPURenderPipelineDescriptor pd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
        pd.label = br_sv("forward_pipeline");
        pd.layout = r->forward_pl;
        pd.vertex.module = r->sh_main;
        pd.vertex.entryPoint = br_sv("vs_forward");
        pd.primitive = prim;
        pd.depthStencil = &ds;
        pd.multisample = ms;
        pd.fragment = &frag;
        r->forward_pipe = wgpuDeviceCreateRenderPipeline(r->device, &pd);
        if (!r->forward_pipe) return false;
    }

    // Visibility pipeline (no shading, writes rg32uint ids)
    {
        WGPUColorTargetState target = WGPU_COLOR_TARGET_STATE_INIT;
        target.format = WGPUTextureFormat_RG32Uint;
        target.writeMask = WGPUColorWriteMask_All;
        WGPUFragmentState frag = WGPU_FRAGMENT_STATE_INIT;
        frag.module = r->sh_main;
        frag.entryPoint = br_sv("fs_vis");
        frag.targetCount = 1u;
        frag.targets = &target;
        WGPURenderPipelineDescriptor pd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
        pd.label = br_sv("visibility_pipeline");
        pd.layout = r->vis_pl;
        pd.vertex.module = r->sh_main;
        pd.vertex.entryPoint = br_sv("vs_vis");
        pd.primitive = prim;
        pd.depthStencil = &ds;
        pd.multisample = ms;
        pd.fragment = &frag;
        r->vis_pipe = wgpuDeviceCreateRenderPipeline(r->device, &pd);
        if (!r->vis_pipe) return false;
    }

    // Shadow depth pipeline (directional light, depth only)
    {
        WGPURenderPipelineDescriptor pd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
        pd.label = br_sv("shadow_pipeline");
        pd.layout = r->shadow_pl;
        pd.vertex.module = r->sh_main;
        pd.vertex.entryPoint = br_sv("vs_shadow");
        pd.primitive = prim;
        pd.depthStencil = &ds;
        pd.multisample = ms;
        r->shadow_pipe = wgpuDeviceCreateRenderPipeline(r->device, &pd);
        if (!r->shadow_pipe) return false;
    }

    // Resolve pipeline (fullscreen triangle, shades visible pixels)
    {
        WGPUColorTargetState target = WGPU_COLOR_TARGET_STATE_INIT;
        target.format = r->target_format;
        WGPUFragmentState frag = WGPU_FRAGMENT_STATE_INIT;
        frag.module = r->sh_main;
        frag.entryPoint = br_sv("fs_resolve");
        frag.targetCount = 1u;
        frag.targets = &target;
        WGPUPrimitiveState rprim = prim;
        rprim.cullMode = WGPUCullMode_None;
        WGPURenderPipelineDescriptor pd = WGPU_RENDER_PIPELINE_DESCRIPTOR_INIT;
        pd.label = br_sv("resolve_pipeline");
        pd.layout = r->resolve_pl;
        pd.vertex.module = r->sh_main;
        pd.vertex.entryPoint = br_sv("vs_resolve");
        pd.primitive = rprim;
        pd.multisample = ms;
        pd.fragment = &frag;
        r->resolve_pipe = wgpuDeviceCreateRenderPipeline(r->device, &pd);
        if (!r->resolve_pipe) return false;
    }

    // Compute culling pipeline
    {
        WGPUComputePipelineDescriptor cd = WGPU_COMPUTE_PIPELINE_DESCRIPTOR_INIT;
        cd.label = br_sv("cull_pipeline");
        cd.layout = r->compute_pl;
        cd.compute.module = r->sh_cull;
        cd.compute.entryPoint = br_sv("cs_cull");
        r->cull_pipe = wgpuDeviceCreateComputePipeline(r->device, &cd);
        if (!r->cull_pipe) return false;
    }

    WGPUSamplerDescriptor sd = WGPU_SAMPLER_DESCRIPTOR_INIT;
    sd.addressModeU = WGPUAddressMode_Repeat;
    sd.addressModeV = WGPUAddressMode_Repeat;
    sd.addressModeW = WGPUAddressMode_Repeat;
    sd.magFilter = WGPUFilterMode_Linear;
    sd.minFilter = WGPUFilterMode_Linear;
    sd.mipmapFilter = WGPUMipmapFilterMode_Linear;
    sd.maxAnisotropy = 1u;
    r->sampler = wgpuDeviceCreateSampler(r->device, &sd);
    return r->sampler != NULL;
}

// ---------------------------------------------------------------------------
// Bind groups
// ---------------------------------------------------------------------------

static bool br_rebuild_render_bg(BRenderer *r) {
    if (!r->render_bgl || !r->uniform_buf) return false;
    if (r->render_bg) { wgpuBindGroupRelease(r->render_bg); r->render_bg = NULL; }
    WGPUBindGroupEntry e[12];
    memset(e, 0, sizeof(e));
    e[0].binding = 0u; e[0].buffer = r->uniform_buf; e[0].offset = 0u; e[0].size = sizeof(FrameGpu);
    e[1].binding = 1u; e[1].buffer = r->vertex_buf;   e[1].offset = 0u; e[1].size = WGPU_WHOLE_SIZE;
    e[2].binding = 2u; e[2].buffer = r->instance_buf; e[2].offset = 0u; e[2].size = WGPU_WHOLE_SIZE;
    e[3].binding = 3u; e[3].buffer = r->material_buf; e[3].offset = 0u; e[3].size = WGPU_WHOLE_SIZE;
    for (uint32_t t = 0u; t < 3u; t++) {
        e[4u + t].binding = 4u + t;
        e[4u + t].textureView = r->tex_view[t];
    }
    e[7].binding = 7u; e[7].sampler = r->sampler;
    e[8].binding = 8u; e[8].buffer = r->joint_buf; e[8].offset = 0u; e[8].size = WGPU_WHOLE_SIZE;
    e[9].binding = 9u; e[9].buffer = r->skin_joints_buf; e[9].offset = 0u; e[9].size = WGPU_WHOLE_SIZE;
    e[10].binding = 10u; e[10].buffer = r->skin_weights_buf; e[10].offset = 0u; e[10].size = WGPU_WHOLE_SIZE;
    e[11].binding = 11u; e[11].textureView = r->shadow_view;
    WGPUBindGroupDescriptor bgd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    bgd.label = br_sv("render_bg");
    bgd.layout = r->render_bgl;
    bgd.entryCount = 12u;
    bgd.entries = e;
    r->render_bg = wgpuDeviceCreateBindGroup(r->device, &bgd);
    if (!r->render_bg) return false;
    if (r->shadow_bg) { wgpuBindGroupRelease(r->shadow_bg); r->shadow_bg = NULL; }
    bgd.label = br_sv("shadow_bg");
    bgd.layout = r->shadow_bgl;
    bgd.entryCount = 11u;
    r->shadow_bg = wgpuDeviceCreateBindGroup(r->device, &bgd);
    return r->shadow_bg != NULL;
}

static bool br_rebuild_compute_bg(BRenderer *r) {
    if (!r->compute_bgl || !r->uniform_buf) return false;
    if (r->compute_bg) { wgpuBindGroupRelease(r->compute_bg); r->compute_bg = NULL; }
    WGPUBindGroupEntry e[4];
    memset(e, 0, sizeof(e));
    e[0].binding = 0u; e[0].buffer = r->uniform_buf; e[0].offset = 0u; e[0].size = sizeof(FrameGpu);
    e[1].binding = 1u; e[1].buffer = r->instance_buf; e[1].offset = 0u; e[1].size = WGPU_WHOLE_SIZE;
    e[2].binding = 2u; e[2].buffer = r->mesh_buf;     e[2].offset = 0u; e[2].size = WGPU_WHOLE_SIZE;
    e[3].binding = 3u; e[3].buffer = r->indirect_buf; e[3].offset = 0u; e[3].size = WGPU_WHOLE_SIZE;
    WGPUBindGroupDescriptor bgd = WGPU_BIND_GROUP_DESCRIPTOR_INIT;
    bgd.label = br_sv("compute_bg");
    bgd.layout = r->compute_bgl;
    bgd.entryCount = 4u;
    bgd.entries = e;
    r->compute_bg = wgpuDeviceCreateBindGroup(r->device, &bgd);
    return r->compute_bg != NULL;
}

// ---------------------------------------------------------------------------
// Frustum extraction from a column-major view-projection matrix ([0, 1] depth)
// ---------------------------------------------------------------------------

static void br_extract_frustum(const float m[16], float planes[6][4]) {
    float rows[4][4];
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 4; c++) rows[r][c] = m[c * 4 + r];
    }
    const int src_a[6] = { 3, 3, 3, 3, 2, 3 };
    const int src_b[6] = { 0, 0, 1, 1, 0, 2 };
    const float sign[6] = { 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f };
    for (int p = 0; p < 6; p++) {
        float a[4], b[4];
        // left = r3 + r0, right = r3 - r0, bottom = r3 + r1, top = r3 - r1, near = r2, far = r3 - r2
        if (p == 4) {
            for (int i = 0; i < 4; i++) { a[i] = rows[2][i]; b[i] = 0.0f; }
            planes[p][0] = a[0]; planes[p][1] = a[1]; planes[p][2] = a[2]; planes[p][3] = a[3];
        } else {
            for (int i = 0; i < 4; i++) { a[i] = rows[src_a[p]][i]; b[i] = rows[src_b[p]][i]; }
            for (int i = 0; i < 4; i++) planes[p][i] = a[i] + sign[p] * b[i];
        }
        float len = sqrtf(planes[p][0] * planes[p][0] + planes[p][1] * planes[p][1] + planes[p][2] * planes[p][2]);
        if (len > 1e-8f) {
            for (int i = 0; i < 4; i++) planes[p][i] /= len;
        }
    }
}

// ---------------------------------------------------------------------------
// Public C API
// ---------------------------------------------------------------------------

static BRenderer *br_from_handle(uint64_t h) { return (BRenderer *)(uintptr_t)h; }

void blood_render_close(uint64_t handle);

uint64_t blood_render_open(uint32_t width, uint32_t height, int32_t headless, const uint8_t *title, size_t title_len) {
    BRenderer *r = (BRenderer *)calloc(1u, sizeof(BRenderer));
    if (!r) return 0u;
    r->headless = headless != 0;
    r->width = width > 0u ? width : 1u;
    r->height = height > 0u ? height : 1u;
    r->target_format = WGPUTextureFormat_RGBA8UnormSrgb;
    r->present_mode = WGPUPresentMode_Fifo;
    r->alpha_mode = WGPUCompositeAlphaMode_Auto;

    // Window must exist before the surface is created.
    if (!r->headless) {
        char tbuf[256];
        size_t n = title_len < sizeof(tbuf) - 1u ? title_len : sizeof(tbuf) - 1u;
        if (n > 0u && title) memcpy(tbuf, title, n);
        tbuf[n] = '\0';
        if (!br_window_open(r, n > 0u ? tbuf : "blood_render", r->width, r->height)) {
            free(r);
            return 0u;
        }
    }

    WGPUInstanceDescriptor idesc = WGPU_INSTANCE_DESCRIPTOR_INIT;
    r->instance = wgpuCreateInstance(&idesc);
    if (!r->instance) { blood_render_close((uint64_t)(uintptr_t)r); return 0u; }

    if (!r->headless) {
        WGPUInstanceEnumerateAdapterOptions eo = { .nextInChain = NULL, .backends = WGPUInstanceBackend_Vulkan };
        if (wgpuInstanceEnumerateAdapters(r->instance, &eo, NULL) == 0u) {
            fprintf(stderr, "blood_render: no Vulkan adapter found\n");
            blood_render_close((uint64_t)(uintptr_t)r);
            return 0u;
        }
        WGPUSurfaceSourceXCBWindow src = WGPU_SURFACE_SOURCE_XCB_WINDOW_INIT;
        src.connection = r->win.conn;
        src.window = (uint32_t)r->win.win;
        WGPUSurfaceDescriptor sd = WGPU_SURFACE_DESCRIPTOR_INIT;
        sd.label = br_sv("blood_render_surface");
        sd.nextInChain = &src.chain;
        r->surface = wgpuInstanceCreateSurface(r->instance, &sd);
        if (!r->surface) {
            fprintf(stderr, "blood_render: could not create XCB surface\n");
            blood_render_close((uint64_t)(uintptr_t)r);
            return 0u;
        }
    }

    // Adapter
    BrWait wait;
    memset(&wait, 0, sizeof(wait));
    WGPURequestAdapterOptions ao = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
    ao.backendType = WGPUBackendType_Vulkan;
    ao.compatibleSurface = r->surface;
    ao.powerPreference = WGPUPowerPreference_HighPerformance;
    WGPURequestAdapterCallbackInfo aci = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
    aci.mode = WGPUCallbackMode_AllowSpontaneous;
    aci.callback = on_adapter;
    aci.userdata1 = &wait;
    wgpuInstanceRequestAdapter(r->instance, &ao, aci);
    for (int i = 0; i < 5000 && !wait.done; i++) {
        wgpuInstanceProcessEvents(r->instance);
        if (!wait.done) br_sleep_ms(1u);
    }
    r->adapter = wait.adapter;
    if (!r->adapter) { blood_render_close((uint64_t)(uintptr_t)r); return 0u; }

    if (r->surface) {
        WGPUSurfaceCapabilities caps = WGPU_SURFACE_CAPABILITIES_INIT;
        if (wgpuSurfaceGetCapabilities(r->surface, r->adapter, &caps) != WGPUStatus_Success || caps.formatCount == 0u) {
            fprintf(stderr, "blood_render: surface capabilities unavailable\n");
            blood_render_close((uint64_t)(uintptr_t)r);
            return 0u;
        }
        WGPUTextureFormat chosen = caps.formats[0];
        for (size_t i = 0; i < caps.formatCount; i++) {
            if (caps.formats[i] == WGPUTextureFormat_BGRA8UnormSrgb || caps.formats[i] == WGPUTextureFormat_RGBA8UnormSrgb) {
                chosen = caps.formats[i];
                break;
            }
        }
        r->target_format = chosen;
        r->present_mode = caps.presentModeCount > 0u ? caps.presentModes[0] : WGPUPresentMode_Fifo;
        for (size_t i = 0; i < caps.presentModeCount; i++) {
            if (caps.presentModes[i] == WGPUPresentMode_Fifo) { r->present_mode = WGPUPresentMode_Fifo; break; }
        }
        r->alpha_mode = caps.alphaModeCount > 0u ? caps.alphaModes[0] : WGPUCompositeAlphaMode_Auto;
        for (size_t i = 0; i < caps.alphaModeCount; i++) {
            if (caps.alphaModes[i] == WGPUCompositeAlphaMode_Opaque) { r->alpha_mode = WGPUCompositeAlphaMode_Opaque; break; }
        }
        wgpuSurfaceCapabilitiesFreeMembers(caps);
    }

    // Device
    memset(&wait, 0, sizeof(wait));
    WGPUDeviceDescriptor dd = WGPU_DEVICE_DESCRIPTOR_INIT;
    dd.label = br_sv("blood_render_device");
    dd.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowSpontaneous;
    dd.deviceLostCallbackInfo.callback = on_device_lost;
    dd.deviceLostCallbackInfo.userdata1 = r;
    dd.uncapturedErrorCallbackInfo.callback = on_error;
    // Indirect draws use `firstInstance` to select the culled instance per command.
    WGPUFeatureName req_feature = WGPUFeatureName_IndirectFirstInstance;
    if (wgpuAdapterHasFeature(r->adapter, req_feature) == WGPU_TRUE) {
        dd.requiredFeatures = &req_feature;
        dd.requiredFeatureCount = 1u;
    } else {
        fprintf(stderr, "blood_render: adapter lacks IndirectFirstInstance feature\n");
    }
    WGPURequestDeviceCallbackInfo dci = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
    dci.mode = WGPUCallbackMode_AllowSpontaneous;
    dci.callback = on_device;
    dci.userdata1 = &wait;
    wgpuAdapterRequestDevice(r->adapter, &dd, dci);
    for (int i = 0; i < 5000 && !wait.done; i++) {
        wgpuInstanceProcessEvents(r->instance);
        if (!wait.done) br_sleep_ms(1u);
    }
    r->device = wait.device;
    if (!r->device) { blood_render_close((uint64_t)(uintptr_t)r); return 0u; }
    r->queue = wgpuDeviceGetQueue(r->device);
    if (!r->queue) { blood_render_close((uint64_t)(uintptr_t)r); return 0u; }

    // Default textures (layer 0): baseColor white, normal flat, metallic-roughness rough/non-metal.
    static const uint8_t def_base[4] = { 255u, 255u, 255u, 255u };
    static const uint8_t def_normal[4] = { 128u, 128u, 255u, 255u };
    static const uint8_t def_mr[4] = { 255u, 255u, 0u, 255u };
    const WGPUTextureFormat tex_formats[3] = {
        WGPUTextureFormat_RGBA8UnormSrgb, WGPUTextureFormat_RGBA8Unorm, WGPUTextureFormat_RGBA8Unorm,
    };
    const uint8_t *defaults[3] = { def_base, def_normal, def_mr };
    for (int k = 0; k < 3; k++) {
        WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
        td.label = br_sv("default_2d_array");
        td.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst;
        td.dimension = WGPUTextureDimension_2D;
        td.size = (WGPUExtent3D){ 1u, 1u, 1u };
        td.format = tex_formats[k];
        td.mipLevelCount = 1u;
        td.sampleCount = 1u;
        r->tex[k] = wgpuDeviceCreateTexture(r->device, &td);
        if (!r->tex[k]) { blood_render_close((uint64_t)(uintptr_t)r); return 0u; }
        WGPUTextureViewDescriptor vd = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
        vd.format = tex_formats[k];
        vd.dimension = WGPUTextureViewDimension_2DArray;
        vd.mipLevelCount = 1u;
        vd.arrayLayerCount = 1u;
        r->tex_view[k] = wgpuTextureCreateView(r->tex[k], &vd);
        if (!r->tex_view[k]) { blood_render_close((uint64_t)(uintptr_t)r); return 0u; }
        r->tex_layers[k] = 1u;
        WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
        dst.texture = r->tex[k];
        WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
        layout.bytesPerRow = 4u;
        layout.rowsPerImage = 1u;
        WGPUExtent3D size = { 1u, 1u, 1u };
        wgpuQueueWriteTexture(r->queue, &dst, defaults[k], 4u, &layout, &size);
    }

    // Shadow map: one 1024x1024 directional depth cascade.
    {
        WGPUTextureDescriptor sd = WGPU_TEXTURE_DESCRIPTOR_INIT;
        sd.label = br_sv("shadow_map");
        sd.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_TextureBinding;
        sd.dimension = WGPUTextureDimension_2D;
        sd.size = (WGPUExtent3D){ 1024u, 1024u, 1u };
        sd.format = WGPUTextureFormat_Depth32Float;
        sd.mipLevelCount = 1u;
        sd.sampleCount = 1u;
        r->shadow_tex = wgpuDeviceCreateTexture(r->device, &sd);
        r->shadow_view = r->shadow_tex ? wgpuTextureCreateView(r->shadow_tex, NULL) : NULL;
        if (!r->shadow_view) { blood_render_close((uint64_t)(uintptr_t)r); return 0u; }
    }
    r->shadow_params[0] = 0.002f;
    r->shadow_params[1] = 0.05f;
    r->shadow_params[2] = 0.75f;
    r->shadow_params[3] = 0.0f;
    memset(r->shadow_vp, 0, sizeof(r->shadow_vp));
    for (int i = 0; i < 4; i++) r->shadow_vp[i * 4 + i] = 1.0f;

    r->uniform_buf = br_make_buffer(r, WGPUBufferUsage_Uniform, sizeof(FrameGpu), "uniforms");
    r->vertex_buf = br_make_buffer(r, WGPUBufferUsage_Storage, 4u, "vertices");
    r->index_buf = br_make_buffer(r, WGPUBufferUsage_Index, 4u, "indices");
    r->instance_buf = br_make_buffer(r, WGPUBufferUsage_Storage, 4u, "instances");
    r->material_buf = br_make_buffer(r, WGPUBufferUsage_Storage, 4u, "materials");
    r->mesh_buf = br_make_buffer(r, WGPUBufferUsage_Storage, 4u, "meshes");
    r->indirect_buf = br_make_buffer(r, WGPUBufferUsage_Storage | WGPUBufferUsage_Indirect | WGPUBufferUsage_CopySrc, 4u, "indirect");
    r->joint_capacity = 16384u; // 256 joint matrices up front; grows on demand.
    r->joint_buf = br_make_buffer(r, WGPUBufferUsage_Storage, r->joint_capacity, "joint_matrices");
    r->skin_joints_buf = br_make_buffer(r, WGPUBufferUsage_Storage, 16u, "skin_joints");
    r->skin_weights_buf = br_make_buffer(r, WGPUBufferUsage_Storage, 16u, "skin_weights");
    if (!r->uniform_buf || !r->vertex_buf || !r->index_buf || !r->instance_buf || !r->material_buf || !r->mesh_buf || !r->indirect_buf || !r->joint_buf || !r->skin_joints_buf || !r->skin_weights_buf) {
        blood_render_close((uint64_t)(uintptr_t)r);
        return 0u;
    }

    // Zero defaults for matrices.
    memset(r->view_proj, 0, sizeof(r->view_proj));
    for (int i = 0; i < 4; i++) r->view_proj[i * 4 + i] = 1.0f;
    r->eye[2] = 3.0f;
    r->light_dir[0] = 0.4f; r->light_dir[1] = 0.8f; r->light_dir[2] = 0.5f;
    r->light_color[0] = 1.0f; r->light_color[1] = 1.0f; r->light_color[2] = 1.0f; r->light_color[3] = 1.0f;
    r->ambient[0] = 0.12f; r->ambient[1] = 0.14f; r->ambient[2] = 0.18f;

    if (!br_make_layouts(r) || !br_make_pipelines(r)) {
        fprintf(stderr, "blood_render: renderer setup failed\n");
        blood_render_close((uint64_t)(uintptr_t)r);
        return 0u;
    }

    if (!br_make_targets(r, r->width, r->height)) {
        blood_render_close((uint64_t)(uintptr_t)r);
        return 0u;
    }
    if (r->surface && !br_configure_surface(r, r->width, r->height)) {
        blood_render_close((uint64_t)(uintptr_t)r);
        return 0u;
    }
    if (!br_rebuild_render_bg(r) || !br_rebuild_compute_bg(r)) {
        blood_render_close((uint64_t)(uintptr_t)r);
        return 0u;
    }
    r->bindings_dirty = false;
    return (uint64_t)(uintptr_t)r;
}

void blood_render_close(uint64_t handle) {
    BRenderer *r = br_from_handle(handle);
    if (!r) return;
    if (r->device) {
        wgpuDevicePoll(r->device, WGPU_TRUE, NULL);
    }
    br_release_bind_groups(r);
    if (r->forward_pipe) wgpuRenderPipelineRelease(r->forward_pipe);
    if (r->shadow_pipe) wgpuRenderPipelineRelease(r->shadow_pipe);
    if (r->vis_pipe) wgpuRenderPipelineRelease(r->vis_pipe);
    if (r->resolve_pipe) wgpuRenderPipelineRelease(r->resolve_pipe);
    if (r->cull_pipe) wgpuComputePipelineRelease(r->cull_pipe);
    if (r->forward_pl) wgpuPipelineLayoutRelease(r->forward_pl);
    if (r->vis_pl) wgpuPipelineLayoutRelease(r->vis_pl);
    if (r->resolve_pl) wgpuPipelineLayoutRelease(r->resolve_pl);
    if (r->shadow_pl) wgpuPipelineLayoutRelease(r->shadow_pl);
    if (r->compute_pl) wgpuPipelineLayoutRelease(r->compute_pl);
    if (r->sh_main) wgpuShaderModuleRelease(r->sh_main);
    if (r->sh_cull) wgpuShaderModuleRelease(r->sh_cull);
    if (r->render_bgl) wgpuBindGroupLayoutRelease(r->render_bgl);
    if (r->shadow_bgl) wgpuBindGroupLayoutRelease(r->shadow_bgl);
    if (r->compute_bgl) wgpuBindGroupLayoutRelease(r->compute_bgl);
    if (r->vis_bgl) wgpuBindGroupLayoutRelease(r->vis_bgl);
    if (r->sampler) wgpuSamplerRelease(r->sampler);
    br_destroy_targets(r);
    for (int k = 0; k < 3; k++) br_release_texture(&r->tex[k], &r->tex_view[k]);
    br_release_texture(&r->shadow_tex, &r->shadow_view);
    br_release_buffer(&r->vertex_buf);
    br_release_buffer(&r->index_buf);
    br_release_buffer(&r->instance_buf);
    br_release_buffer(&r->material_buf);
    br_release_buffer(&r->mesh_buf);
    br_release_buffer(&r->indirect_buf);
    br_release_buffer(&r->uniform_buf);
    br_release_buffer(&r->joint_buf);
    br_release_buffer(&r->skin_joints_buf);
    br_release_buffer(&r->skin_weights_buf);
    br_release_buffer(&r->readback_buf);
    br_release_buffer(&r->debug_buf);
    if (r->surface) {
        if (r->configured) wgpuSurfaceUnconfigure(r->surface);
        wgpuSurfaceRelease(r->surface);
    }
    if (r->queue) wgpuQueueRelease(r->queue);
    if (r->device) wgpuDeviceRelease(r->device);
    if (r->adapter) wgpuAdapterRelease(r->adapter);
    if (r->instance) wgpuInstanceRelease(r->instance);
    br_window_close(r);
    free(r->mesh_meta);
    free(r->mesh_group_first);
    free(r->mesh_group_count);
    free(r->inst_mesh);
    free(r->inst_sorted_of_original);
    free(r->instances_cpu);
    free(r);
}

int32_t blood_render_resize(uint64_t handle, uint32_t width, uint32_t height) {
    BRenderer *r = br_from_handle(handle);
    if (!r || width == 0u || height == 0u) return -1;
    if (r->headless) {
        if (!br_make_targets(r, width, height)) return -1;
        r->width = width;
        r->height = height;
        return 0;
    }
    return br_configure_surface(r, width, height) ? 0 : -1;
}

uint32_t blood_render_width(uint64_t handle) {
    BRenderer *r = br_from_handle(handle);
    return r ? r->width : 0u;
}

uint32_t blood_render_height(uint64_t handle) {
    BRenderer *r = br_from_handle(handle);
    return r ? r->height : 0u;
}

int32_t blood_render_poll(uint64_t handle, int32_t wait_ms) {
    BRenderer *r = br_from_handle(handle);
    if (!r || r->headless || !r->win.conn) return 0;
    int fd = xcb_get_file_descriptor(r->win.conn);
    struct pollfd pfd = { .fd = fd, .events = POLLIN, .revents = 0 };
    poll(&pfd, 1, wait_ms > 0 ? wait_ms : 0);

    int32_t events = 0;
    xcb_generic_event_t *ev;
    while ((ev = xcb_poll_for_event(r->win.conn)) != NULL) {
        uint8_t type = ev->response_type & 0x7fu;
        if (type == XCB_CONFIGURE_NOTIFY) {
            xcb_configure_notify_event_t *ce = (xcb_configure_notify_event_t *)ev;
            if (ce->width > 0u && ce->height > 0u && (ce->width != r->width || ce->height != r->height)) {
                if (br_configure_surface(r, ce->width, ce->height)) events |= 4;
            }
        } else if (type == XCB_CLIENT_MESSAGE) {
            xcb_client_message_event_t *cm = (xcb_client_message_event_t *)ev;
            if (cm->data.data32[0] == r->win.wm_delete) events |= 1;
        } else if (type == XCB_DESTROY_NOTIFY) {
            events |= 1;
        } else if (type == XCB_KEY_PRESS) {
            xcb_key_press_event_t *kp = (xcb_key_press_event_t *)ev;
            if (r->win.key_esc != 0u && kp->detail == r->win.key_esc) events |= 1;
            if (r->win.key_v != 0u && kp->detail == r->win.key_v) events |= 2;
        }
        free(ev);
    }
    return events;
}

static bool br_upload_buffer(BRenderer *r, WGPUBuffer *buf, WGPUBufferUsage usage, const void *data, uint64_t size, const char *label) {
    br_release_buffer(buf);
    *buf = br_make_buffer(r, usage, size, label);
    if (!*buf) return false;
    if (size > 0u && data) wgpuQueueWriteBuffer(r->queue, *buf, 0u, data, (size_t)size);
    return true;
}

int32_t blood_render_upload_geometry(
    uint64_t handle,
    const float *verts, size_t verts_len,
    const uint32_t *indices, size_t index_len,
    const uint32_t *mesh_first, size_t mesh_first_len,
    const uint32_t *mesh_count, size_t mesh_count_len,
    const uint32_t *mesh_mat, size_t mesh_mat_len,
    const float *mesh_sphere, size_t mesh_sphere_len
) {
    BRenderer *r = br_from_handle(handle);
    if (!r || verts_len % 16u != 0u || (indices == NULL && index_len > 0u)) return -1;
    if (mesh_first_len != mesh_count_len || mesh_first_len != mesh_mat_len) return -1;
    size_t mesh_len = mesh_first_len;
    if (mesh_sphere_len != mesh_len * 4u) return -1;
    if (mesh_len > BR_MAX_MESHES) return -1;
    (void)mesh_sphere;
    uint64_t vbytes = (uint64_t)verts_len * sizeof(float);
    uint64_t ibytes = (uint64_t)index_len * sizeof(uint32_t);
    uint64_t mbytes = (uint64_t)mesh_len * sizeof(GpuMeshMeta);
    if (!br_upload_buffer(r, &r->vertex_buf, WGPUBufferUsage_Storage, verts, vbytes, "vertices")) return -1;
    if (!br_upload_buffer(r, &r->index_buf, WGPUBufferUsage_Index, indices, ibytes, "indices")) return -1;

    GpuMeshMeta *meta = (GpuMeshMeta *)calloc(mesh_len > 0u ? mesh_len : 1u, sizeof(GpuMeshMeta));
    if (!meta) return -1;
    for (size_t i = 0; i < mesh_len; i++) {
        meta[i].first_index = mesh_first ? mesh_first[i] : 0u;
        meta[i].index_count = mesh_count ? mesh_count[i] : 0u;
        meta[i].material = mesh_mat ? mesh_mat[i] : 0u;
        meta[i].pad = 0u;
    }
    if (!br_upload_buffer(r, &r->mesh_buf, WGPUBufferUsage_Storage, meta, mbytes, "meshes")) { free(meta); return -1; }
    free(r->mesh_meta);
    free(r->mesh_group_first);
    free(r->mesh_group_count);
    r->mesh_meta = meta;
    r->mesh_group_first = (uint32_t *)calloc(mesh_len > 0u ? mesh_len : 1u, sizeof(uint32_t));
    r->mesh_group_count = (uint32_t *)calloc(mesh_len > 0u ? mesh_len : 1u, sizeof(uint32_t));
    r->n_vertices = (uint32_t)(verts_len / 16u);
    r->n_indices = (uint32_t)index_len;
    r->n_meshes = (uint32_t)mesh_len;
    r->bindings_dirty = true;

    // Rebuild forward draw groups from existing instances (if any).
    if (r->n_instances > 0u && r->inst_mesh) {
        for (uint32_t m = 0; m < r->n_meshes; m++) { r->mesh_group_first[m] = 0u; r->mesh_group_count[m] = 0u; }
        // Instances are already grouped by mesh in sorted order.
        uint32_t i = 0u;
        while (i < r->n_instances) {
            uint32_t m = r->inst_mesh[i];
            uint32_t start = i;
            while (i < r->n_instances && r->inst_mesh[i] == m) i++;
            if (m < r->n_meshes) {
                r->mesh_group_first[m] = start;
                r->mesh_group_count[m] = i - start;
            }
        }
    }
    return 0;
}

int32_t blood_render_upload_materials(
    uint64_t handle,
    const float *factors, size_t factors_len,
    const uint32_t *layers, size_t layers_len
) {
    BRenderer *r = br_from_handle(handle);
    if (!r || factors_len % 16u != 0u || layers_len != (factors_len / 16u) * 4u) return -1;
    size_t n = factors_len / 16u;
    if (n > BR_MAX_MATERIALS) return -1;
    GpuMaterial *mat = (GpuMaterial *)calloc(n > 0u ? n : 1u, sizeof(GpuMaterial));
    if (!mat) return -1;
    for (size_t i = 0; i < n; i++) {
        for (int k = 0; k < 4; k++) mat[i].base_color[k] = factors[i * 16u + k];
        for (int k = 0; k < 4; k++) mat[i].params[k] = factors[i * 16u + 4u + k];
        for (int k = 0; k < 4; k++) mat[i].layers[k] = layers[i * 4u + k];
        for (int k = 0; k < 4; k++) mat[i].emissive[k] = factors[i * 16u + 8u + k];
    }
    if (!br_upload_buffer(r, &r->material_buf, WGPUBufferUsage_Storage, mat, (uint64_t)n * sizeof(GpuMaterial), "materials")) {
        free(mat);
        return -1;
    }
    free(mat);
    r->n_materials = (uint32_t)n;
    r->bindings_dirty = true;
    return 0;
}

int32_t blood_render_upload_textures(
    uint64_t handle, uint32_t kind,
    const uint8_t *rgba, size_t bytes,
    uint32_t width, uint32_t height, uint32_t layers
) {
    BRenderer *r = br_from_handle(handle);
    if (!r || kind > 2u || width == 0u || height == 0u || layers == 0u || layers > BR_MAX_LAYERS) return -1;
    if (bytes != (uint64_t)width * height * layers * 4u) return -1;
    const WGPUTextureFormat formats[3] = {
        WGPUTextureFormat_RGBA8UnormSrgb, WGPUTextureFormat_RGBA8Unorm, WGPUTextureFormat_RGBA8Unorm,
    };
    WGPUTextureDescriptor td = WGPU_TEXTURE_DESCRIPTOR_INIT;
    td.label = br_sv("pbr_array");
    td.usage = WGPUTextureUsage_TextureBinding | WGPUTextureUsage_CopyDst;
    td.dimension = WGPUTextureDimension_2D;
    td.size = (WGPUExtent3D){ width, height, layers };
    td.format = formats[kind];
    td.mipLevelCount = 1u;
    td.sampleCount = 1u;
    WGPUTexture tex = wgpuDeviceCreateTexture(r->device, &td);
    if (!tex) return -1;
    WGPUTextureViewDescriptor vd = WGPU_TEXTURE_VIEW_DESCRIPTOR_INIT;
    vd.format = formats[kind];
    vd.dimension = WGPUTextureViewDimension_2DArray;
    vd.mipLevelCount = 1u;
    vd.arrayLayerCount = layers;
    WGPUTextureView view = wgpuTextureCreateView(tex, &vd);
    if (!view) { wgpuTextureRelease(tex); return -1; }

    WGPUTexelCopyTextureInfo dst = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
    dst.texture = tex;
    WGPUTexelCopyBufferLayout layout = WGPU_TEXEL_COPY_BUFFER_LAYOUT_INIT;
    layout.bytesPerRow = width * 4u;
    layout.rowsPerImage = height;
    WGPUExtent3D size = { width, height, layers };
    wgpuQueueWriteTexture(r->queue, &dst, rgba, (size_t)bytes, &layout, &size);

    br_release_texture(&r->tex[kind], &r->tex_view[kind]);
    r->tex[kind] = tex;
    r->tex_view[kind] = view;
    r->tex_layers[kind] = layers;
    r->bindings_dirty = true;
    return 0;
}

int32_t blood_render_upload_instances(
    uint64_t handle,
    const float *inst, size_t inst_f32_len,
    const uint32_t *inst_mesh, size_t inst_len,
    const uint32_t *inst_skin, size_t inst_skin_len
) {
    BRenderer *r = br_from_handle(handle);
    if (!r || inst_len > BR_MAX_INSTANCES) return -1;
    if (inst_f32_len != inst_len * 24u || inst_skin_len != inst_len * 2u) return -1;
    if (inst_len > 0u && (!inst || !inst_mesh || !inst_skin)) return -1;

    GpuInstance *sorted = (GpuInstance *)calloc(inst_len > 0u ? inst_len : 1u, sizeof(GpuInstance));
    uint32_t *sorted_mesh = (uint32_t *)calloc(inst_len > 0u ? inst_len : 1u, sizeof(uint32_t));
    uint32_t *sorted_of = (uint32_t *)calloc(inst_len > 0u ? inst_len : 1u, sizeof(uint32_t));
    uint32_t *counts = (uint32_t *)calloc(r->n_meshes > 0u ? r->n_meshes : 1u, sizeof(uint32_t));
    uint32_t *next = (uint32_t *)calloc(r->n_meshes > 0u ? r->n_meshes : 1u, sizeof(uint32_t));
    if (!sorted || !sorted_mesh || !sorted_of || !counts || !next) {
        free(sorted); free(sorted_mesh); free(sorted_of); free(counts); free(next);
        return -1;
    }

    // Group instances by mesh so Phase A draws one instanced draw per mesh.
    for (size_t i = 0; i < inst_len; i++) {
        uint32_t m = inst_mesh[i];
        if (m >= r->n_meshes) { free(sorted); free(sorted_mesh); free(counts); free(next); return -1; }
        counts[m]++;
    }
    uint32_t cursor = 0u;
    for (uint32_t m = 0; m < r->n_meshes; m++) {
        next[m] = cursor;
        if (r->mesh_group_first) r->mesh_group_first[m] = cursor;
        if (r->mesh_group_count) r->mesh_group_count[m] = counts[m];
        cursor += counts[m];
    }

    for (size_t i = 0; i < inst_len; i++) {
        uint32_t m = inst_mesh[i];
        uint32_t dst = next[m]++;
        const float *src = inst + i * 24u;
        GpuInstance *g = &sorted[dst];
        const float *model = src;
        for (int k = 0; k < 16; k++) g->model[k] = model[k];
        // Normal matrix: transpose(inverse(upper 3x3(model))), stored as 3 rows.
        double a00 = model[0], a01 = model[4], a02 = model[8];
        double a10 = model[1], a11 = model[5], a12 = model[9];
        double a20 = model[2], a21 = model[6], a22 = model[10];
        double c00 = a11 * a22 - a12 * a21;
        double c01 = a02 * a21 - a01 * a22;
        double c02 = a01 * a12 - a02 * a11;
        double c10 = a12 * a20 - a10 * a22;
        double c11 = a00 * a22 - a02 * a20;
        double c12 = a02 * a10 - a00 * a12;
        double c20 = a10 * a21 - a11 * a20;
        double c21 = a01 * a20 - a00 * a21;
        double c22 = a00 * a11 - a01 * a10;
        double det = a00 * c00 + a01 * c10 + a02 * c20;
        if (fabs(det) < 1e-12) det = 1.0;
        double inv = 1.0 / det;
        // Row r of (A^-1)^T = column r of A^-1 = (adj[0][r], adj[1][r], adj[2][r]) / det
        g->normal0[0] = (float)(c00 * inv); g->normal0[1] = (float)(c10 * inv); g->normal0[2] = (float)(c20 * inv); g->normal0[3] = 0.0f;
        g->normal1[0] = (float)(c01 * inv); g->normal1[1] = (float)(c11 * inv); g->normal1[2] = (float)(c21 * inv); g->normal1[3] = 0.0f;
        g->normal2[0] = (float)(c02 * inv); g->normal2[1] = (float)(c12 * inv); g->normal2[2] = (float)(c22 * inv); g->normal2[3] = 0.0f;
        for (int k = 0; k < 4; k++) g->tint[k] = src[16 + k];
        for (int k = 0; k < 4; k++) g->sphere[k] = src[20 + k];
        g->mesh_mat[0] = m;
        g->mesh_mat[1] = r->mesh_meta && m < r->n_meshes ? r->mesh_meta[m].material : 0u;
        // Skinning: z = first joint matrix, w = joint count (0 = static instance).
        g->mesh_mat[2] = inst_skin[i * 2u];
        g->mesh_mat[3] = inst_skin[i * 2u + 1u];
        sorted_mesh[dst] = m;
        sorted_of[dst] = (uint32_t)i;
    }

    bool ok = br_upload_buffer(r, &r->instance_buf, WGPUBufferUsage_Storage, sorted, (uint64_t)inst_len * sizeof(GpuInstance), "instances");
    if (ok) {
        // Indirect commands: one DrawIndexedIndirect args block per instance, zero until culling runs.
        DrawArgs *args = (DrawArgs *)calloc(inst_len > 0u ? inst_len : 1u, sizeof(DrawArgs));
        if (!args) ok = false;
        else {
            ok = br_upload_buffer(r, &r->indirect_buf,
                                  WGPUBufferUsage_Storage | WGPUBufferUsage_Indirect | WGPUBufferUsage_CopySrc,
                                  args, (uint64_t)inst_len * sizeof(DrawArgs), "indirect");
            free(args);
        }
    }
    if (ok) {
        free(r->inst_mesh);
        free(r->instances_cpu);
        free(r->inst_sorted_of_original);
        r->inst_mesh = sorted_mesh;
        r->instances_cpu = sorted;
        r->inst_sorted_of_original = sorted_of;
        r->n_instances = (uint32_t)inst_len;
        r->bindings_dirty = true;
        r->last_visible = 0u;
        r->last_triangles = 0u;
    } else {
        free(sorted);
        free(sorted_mesh);
        free(sorted_of);
    }
    free(counts);
    free(next);
    return ok ? 0 : -1;
}

/// Updates the world-space culling sphere of one scene instance (original upload order).
/// Used for skinned instances whose bounds follow the animated joints.
int32_t blood_render_update_instance_sphere(
    uint64_t handle,
    uint32_t index,
    float cx, float cy, float cz, float radius
) {
    BRenderer *r = br_from_handle(handle);
    if (!r || index >= r->n_instances || !r->inst_sorted_of_original || !r->instances_cpu || !r->instance_buf) return -1;
    uint32_t si = r->inst_sorted_of_original[index];
    if (si >= r->n_instances) return -1;
    GpuInstance *g = &r->instances_cpu[si];
    g->sphere[0] = cx; g->sphere[1] = cy; g->sphere[2] = cz; g->sphere[3] = radius;
    uint64_t offset = (uint64_t)si * sizeof(GpuInstance) + offsetof(GpuInstance, sphere);
    float sp[4] = { cx, cy, cz, radius };
    wgpuQueueWriteBuffer(r->queue, r->instance_buf, offset, sp, sizeof(sp));
    return 0;
}

int32_t blood_render_upload_skin_vertices(
    uint64_t handle,
    const uint32_t *joints, size_t joints_len,
    const float *weights, size_t weights_len,
    uint32_t vertex_count
) {
    BRenderer *r = br_from_handle(handle);
    if (!r) return -1;
    if (joints_len != (size_t)vertex_count * 4u || weights_len != (size_t)vertex_count * 4u) return -1;
    if (vertex_count == 0u) return 0;
    if (!joints || !weights) return -1;
    if (!br_upload_buffer(r, &r->skin_joints_buf, WGPUBufferUsage_Storage, joints,
                          (uint64_t)joints_len * sizeof(uint32_t), "skin_joints")) return -1;
    if (!br_upload_buffer(r, &r->skin_weights_buf, WGPUBufferUsage_Storage, weights,
                          (uint64_t)weights_len * sizeof(float), "skin_weights")) return -1;
    r->bindings_dirty = true;
    return 0;
}

int32_t blood_render_upload_joint_matrices(
    uint64_t handle,
    const float *mats, size_t mats_len
) {
    BRenderer *r = br_from_handle(handle);
    if (!r || mats_len % 16u != 0u) return -1;
    if (mats_len == 0u) return 0;
    if (!mats) return -1;
    uint64_t bytes = (uint64_t)mats_len * sizeof(float);
    if (!r->joint_buf || bytes > r->joint_capacity) {
        uint64_t cap = bytes > 16384u ? bytes : 16384u;
        br_release_buffer(&r->joint_buf);
        r->joint_buf = br_make_buffer(r, WGPUBufferUsage_Storage, cap, "joint_matrices");
        if (!r->joint_buf) { r->joint_capacity = 0u; return -1; }
        r->joint_capacity = cap;
        r->bindings_dirty = true;
    }
    wgpuQueueWriteBuffer(r->queue, r->joint_buf, 0u, mats, (size_t)bytes);
    r->n_joints = (uint32_t)(mats_len / 16u);
    return 0;
}

/// Enables the directional shadow pass with `shadow_vp` (16 column-major floats).
/// `bias` is the depth bias, `strength` blends the shadow (0..1).
int32_t blood_render_set_shadow_matrix(
    uint64_t handle,
    const float *shadow_vp, size_t vp_len,
    float bias, float strength
) {
    BRenderer *r = br_from_handle(handle);
    if (!r || !shadow_vp || vp_len != 16u) return -1;
    for (int i = 0; i < 16; i++) r->shadow_vp[i] = shadow_vp[i];
    r->shadow_params[0] = bias > 0.0f ? bias : 0.002f;
    r->shadow_params[1] = 0.05f;
    r->shadow_params[2] = strength < 0.0f ? 0.0f : (strength > 1.0f ? 1.0f : strength);
    r->shadow_params[3] = 1.0f;
    return 0;
}

void blood_render_set_camera(
    uint64_t handle,
    const float *view_proj, size_t vp_len,
    const float *eye, size_t eye_len,
    const float *light_dir, size_t dir_len,
    const float *light_color, size_t color_len,
    const float *ambient, size_t ambient_len
) {
    BRenderer *r = br_from_handle(handle);
    if (!r) return;
    if (view_proj && vp_len >= 16u) memcpy(r->view_proj, view_proj, 16u * sizeof(float));
    if (eye && eye_len >= 3u) memcpy(r->eye, eye, 3u * sizeof(float));
    if (light_dir && dir_len >= 3u) memcpy(r->light_dir, light_dir, 3u * sizeof(float));
    if (light_color && color_len >= 4u) memcpy(r->light_color, light_color, 4u * sizeof(float));
    if (ambient && ambient_len >= 3u) memcpy(r->ambient, ambient, 3u * sizeof(float));
    r->camera_set = true;
}

static bool br_wait_map(BRenderer *r, WGPUBuffer buf, uint64_t offset, size_t size) {
    BrWait wait;
    memset(&wait, 0, sizeof(wait));
    WGPUBufferMapCallbackInfo mci = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    mci.mode = WGPUCallbackMode_AllowSpontaneous;
    mci.callback = on_map;
    mci.userdata1 = &wait;
    wgpuBufferMapAsync(buf, WGPUMapMode_Read, (size_t)offset, size, mci);
    for (int i = 0; i < 5000 && !wait.done && !r->lost; i++) {
        wgpuInstanceProcessEvents(r->instance);
        if (!wait.done && !r->lost) wgpuDevicePoll(r->device, WGPU_TRUE, NULL);
        if (!wait.done && !r->lost) br_sleep_ms(1u);
    }
    return wait.done && wait.map_status == WGPUMapAsyncStatus_Success;
}

int32_t blood_render_render(uint64_t handle, uint32_t mode) {
    BRenderer *r = br_from_handle(handle);
    if (!r || r->lost) return -1;
    if (r->bindings_dirty) {
        if (!br_rebuild_render_bg(r) || !br_rebuild_compute_bg(r)) return -1;
        r->bindings_dirty = false;
    }
    if (!br_make_targets(r, r->width, r->height)) return -1;

    WGPUTextureView target_view = r->target_view;
    WGPUTexture frame_tex = NULL;
    WGPUTextureView frame_view = NULL;
    bool windowed = !r->headless;
    if (windowed) {
        WGPUSurfaceTexture st = WGPU_SURFACE_TEXTURE_INIT;
        wgpuSurfaceGetCurrentTexture(r->surface, &st);
        if (st.status != WGPUSurfaceGetCurrentTextureStatus_SuccessOptimal &&
            st.status != WGPUSurfaceGetCurrentTextureStatus_SuccessSuboptimal) {
            if (st.texture) wgpuTextureRelease(st.texture);
            if (st.status == WGPUSurfaceGetCurrentTextureStatus_Outdated || st.status == WGPUSurfaceGetCurrentTextureStatus_Lost) {
                br_configure_surface(r, r->width, r->height);
            }
            return -8;
        }
        if (!st.texture) return -8;
        frame_tex = st.texture;
        frame_view = wgpuTextureCreateView(frame_tex, NULL);
        if (!frame_view) { wgpuTextureRelease(frame_tex); return -8; }
        target_view = frame_view;
    }

    // Update frame uniforms.
    FrameGpu f;
    memset(&f, 0, sizeof(f));
    memcpy(f.view_proj, r->view_proj, 16u * sizeof(float));
    for (int i = 0; i < 3; i++) f.eye[i] = r->eye[i];
    for (int i = 0; i < 3; i++) f.light_dir[i] = r->light_dir[i];
    f.light_dir[3] = 1.0f;
    memcpy(f.light_color, r->light_color, 4u * sizeof(float));
    for (int i = 0; i < 3; i++) f.ambient[i] = r->ambient[i];
    f.ambient[3] = 1.0f;
    f.screen[0] = (float)r->target_w;
    f.screen[1] = (float)r->target_h;
    f.screen[2] = 1.0f / (float)r->target_w;
    f.screen[3] = 1.0f / (float)r->target_h;
    br_extract_frustum(r->view_proj, f.frustum);
    f.counts[0] = r->n_instances;
    f.counts[1] = r->n_meshes;
    f.counts[2] = mode;
    f.counts[3] = 0u;
    memcpy(f.shadow_vp, r->shadow_vp, 16u * sizeof(float));
    memcpy(f.shadow_params, r->shadow_params, 4u * sizeof(float));
    wgpuQueueWriteBuffer(r->queue, r->uniform_buf, 0u, &f, sizeof(f));

    WGPUCommandEncoderDescriptor ced = WGPU_COMMAND_ENCODER_DESCRIPTOR_INIT;
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(r->device, &ced);
    if (!enc) {
        if (frame_view) wgpuTextureViewRelease(frame_view);
        if (frame_tex) wgpuTextureRelease(frame_tex);
        return -1;
    }

    WGPURenderPassDepthStencilAttachment depth = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
    depth.view = r->depth_view;
    depth.depthLoadOp = WGPULoadOp_Clear;
    depth.depthStoreOp = WGPUStoreOp_Store;
    depth.depthClearValue = 1.0f;

    WGPUColor bg = { 0.02, 0.025, 0.035, 1.0 };
    bool use_visibility = mode == 1u;

    // Optional directional shadow depth pass (all instances, direct per-mesh draws).
    if (r->shadow_params[3] > 0.0f && r->shadow_pipe && r->shadow_bg && r->shadow_view && r->n_instances > 0u) {
        WGPURenderPassDepthStencilAttachment sd = WGPU_RENDER_PASS_DEPTH_STENCIL_ATTACHMENT_INIT;
        sd.view = r->shadow_view;
        sd.depthLoadOp = WGPULoadOp_Clear;
        sd.depthStoreOp = WGPUStoreOp_Store;
        sd.depthClearValue = 1.0f;
        WGPURenderPassDescriptor rpd = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
        rpd.label = br_sv("shadow_pass");
        rpd.colorAttachmentCount = 0u;
        rpd.depthStencilAttachment = &sd;
        WGPURenderPassEncoder rp = wgpuCommandEncoderBeginRenderPass(enc, &rpd);
        if (rp) {
            wgpuRenderPassEncoderSetPipeline(rp, r->shadow_pipe);
            wgpuRenderPassEncoderSetBindGroup(rp, 0u, r->shadow_bg, 0u, NULL);
            wgpuRenderPassEncoderSetIndexBuffer(rp, r->index_buf, WGPUIndexFormat_Uint32, 0u, WGPU_WHOLE_SIZE);
            for (uint32_t m = 0; m < r->n_meshes; m++) {
                uint32_t cnt = r->mesh_group_count ? r->mesh_group_count[m] : 0u;
                if (cnt == 0u || !r->mesh_meta) continue;
                wgpuRenderPassEncoderDrawIndexed(rp, r->mesh_meta[m].index_count, cnt,
                                                 r->mesh_meta[m].first_index, 0, r->mesh_group_first[m]);
            }
            wgpuRenderPassEncoderEnd(rp);
            wgpuRenderPassEncoderRelease(rp);
        }
    }

    if (use_visibility && r->n_instances > 0u) {
        // Pass 0: compute frustum culling -> indirect draw commands.
        WGPUComputePassDescriptor cpd = WGPU_COMPUTE_PASS_DESCRIPTOR_INIT;
        cpd.label = br_sv("cull_pass");
        WGPUComputePassEncoder cp = wgpuCommandEncoderBeginComputePass(enc, &cpd);
        if (cp) {
            wgpuComputePassEncoderSetPipeline(cp, r->cull_pipe);
            wgpuComputePassEncoderSetBindGroup(cp, 0u, r->compute_bg, 0u, NULL);
            uint32_t groups = (r->n_instances + 63u) / 64u;
            wgpuComputePassEncoderDispatchWorkgroups(cp, groups, 1u, 1u);
            wgpuComputePassEncoderEnd(cp);
            wgpuComputePassEncoderRelease(cp);
        }

        // Pass 1: visibility buffer (ids only).
        WGPURenderPassColorAttachment ca = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
        ca.view = r->vis_view;
        ca.loadOp = WGPULoadOp_Clear;
        ca.storeOp = WGPUStoreOp_Store;
        ca.clearValue = (WGPUColor){ 0.0, 0.0, 0.0, 0.0 };
        WGPURenderPassDescriptor rpd = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
        rpd.label = br_sv("visibility_pass");
        rpd.colorAttachmentCount = 1u;
        rpd.colorAttachments = &ca;
        rpd.depthStencilAttachment = &depth;
        WGPURenderPassEncoder rp = wgpuCommandEncoderBeginRenderPass(enc, &rpd);
        if (rp) {
            wgpuRenderPassEncoderSetPipeline(rp, r->vis_pipe);
            wgpuRenderPassEncoderSetBindGroup(rp, 0u, r->render_bg, 0u, NULL);
            wgpuRenderPassEncoderSetIndexBuffer(rp, r->index_buf, WGPUIndexFormat_Uint32, 0u, WGPU_WHOLE_SIZE);
            wgpuRenderPassEncoderMultiDrawIndexedIndirect(rp, r->indirect_buf, 0u, r->n_instances);
            wgpuRenderPassEncoderEnd(rp);
            wgpuRenderPassEncoderRelease(rp);
        }
    }

    if (!use_visibility) {
        // Phase A: forward instanced PBR.
        WGPURenderPassColorAttachment ca = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
        ca.view = target_view;
        ca.loadOp = WGPULoadOp_Clear;
        ca.storeOp = WGPUStoreOp_Store;
        ca.clearValue = bg;
        WGPURenderPassDescriptor rpd = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
        rpd.label = br_sv("forward_pass");
        rpd.colorAttachmentCount = 1u;
        rpd.colorAttachments = &ca;
        rpd.depthStencilAttachment = &depth;
        WGPURenderPassEncoder rp = wgpuCommandEncoderBeginRenderPass(enc, &rpd);
        if (rp) {
            wgpuRenderPassEncoderSetPipeline(rp, r->forward_pipe);
            wgpuRenderPassEncoderSetBindGroup(rp, 0u, r->render_bg, 0u, NULL);
            wgpuRenderPassEncoderSetIndexBuffer(rp, r->index_buf, WGPUIndexFormat_Uint32, 0u, WGPU_WHOLE_SIZE);
            for (uint32_t m = 0; m < r->n_meshes; m++) {
                uint32_t cnt = r->mesh_group_count ? r->mesh_group_count[m] : 0u;
                if (cnt == 0u || !r->mesh_meta) continue;
                wgpuRenderPassEncoderDrawIndexed(rp, r->mesh_meta[m].index_count, cnt,
                                                 r->mesh_meta[m].first_index, 0, r->mesh_group_first[m]);
            }
            wgpuRenderPassEncoderEnd(rp);
            wgpuRenderPassEncoderRelease(rp);
        }
    } else {
        // Phase B pass 2: resolve visibility buffer into the final color target.
        WGPURenderPassColorAttachment ca = WGPU_RENDER_PASS_COLOR_ATTACHMENT_INIT;
        ca.view = target_view;
        ca.loadOp = WGPULoadOp_Clear;
        ca.storeOp = WGPUStoreOp_Store;
        ca.clearValue = bg;
        WGPURenderPassDescriptor rpd = WGPU_RENDER_PASS_DESCRIPTOR_INIT;
        rpd.label = br_sv("resolve_pass");
        rpd.colorAttachmentCount = 1u;
        rpd.colorAttachments = &ca;
        WGPURenderPassEncoder rp = wgpuCommandEncoderBeginRenderPass(enc, &rpd);
        if (rp) {
            wgpuRenderPassEncoderSetPipeline(rp, r->resolve_pipe);
            wgpuRenderPassEncoderSetBindGroup(rp, 0u, r->render_bg, 0u, NULL);
            wgpuRenderPassEncoderSetBindGroup(rp, 1u, r->vis_bg, 0u, NULL);
            wgpuRenderPassEncoderDraw(rp, 3u, 1u, 0u, 0u);
            wgpuRenderPassEncoderEnd(rp);
            wgpuRenderPassEncoderRelease(rp);
        }
    }

    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, NULL);
    wgpuCommandEncoderRelease(enc);
    if (!cmd) {
        if (frame_view) wgpuTextureViewRelease(frame_view);
        if (frame_tex) wgpuTextureRelease(frame_tex);
        return -1;
    }
    wgpuQueueSubmit(r->queue, 1u, &cmd);
    wgpuCommandBufferRelease(cmd);

    if (windowed) {
        WGPUStatus status = wgpuSurfacePresent(r->surface);
        if (frame_view) wgpuTextureViewRelease(frame_view);
        if (frame_tex) wgpuTextureRelease(frame_tex);
        if (status != WGPUStatus_Success) {
            // Outdated/Lost: reconfigure on the next frame.
            return -9;
        }
        wgpuDevicePoll(r->device, WGPU_FALSE, NULL);
    } else {
        wgpuDevicePoll(r->device, WGPU_TRUE, NULL);
    }
    return 0;
}

int32_t blood_render_read_pixels(uint64_t handle, uint8_t *out, size_t out_len) {
    BRenderer *r = br_from_handle(handle);
    if (!r || !r->headless || !r->target_tex || !out) return -1;
    uint32_t w = r->target_w, h = r->target_h;
    uint32_t bpr = (w * 4u + 255u) & ~255u;
    uint64_t need = (uint64_t)bpr * h;
    if (out_len < (uint64_t)w * h * 4u) return -1;
    if (r->readback_size < need) {
        br_release_buffer(&r->readback_buf);
        r->readback_buf = br_make_buffer(r, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead, need, "readback");
        if (!r->readback_buf) return -1;
        r->readback_size = need;
    }
    r->readback_bpr = bpr;

    WGPUCommandEncoderDescriptor ced = WGPU_COMMAND_ENCODER_DESCRIPTOR_INIT;
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(r->device, &ced);
    if (!enc) return -1;
    WGPUTexelCopyTextureInfo src = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
    src.texture = r->target_tex;
    WGPUTexelCopyBufferInfo dst = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
    dst.buffer = r->readback_buf;
    dst.layout.bytesPerRow = bpr;
    dst.layout.rowsPerImage = h;
    WGPUExtent3D ext = { w, h, 1u };
    wgpuCommandEncoderCopyTextureToBuffer(enc, &src, &dst, &ext);
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, NULL);
    wgpuCommandEncoderRelease(enc);
    if (!cmd) return -1;
    wgpuQueueSubmit(r->queue, 1u, &cmd);
    wgpuCommandBufferRelease(cmd);
    wgpuDevicePoll(r->device, WGPU_TRUE, NULL);

    if (!br_wait_map(r, r->readback_buf, 0u, (size_t)need)) return -1;
    const uint8_t *mapped = (const uint8_t *)wgpuBufferGetConstMappedRange(r->readback_buf, 0u, (size_t)need);
    if (!mapped) { wgpuBufferUnmap(r->readback_buf); return -1; }
    for (uint32_t y = 0; y < h; y++) {
        memcpy(out + (size_t)y * w * 4u, mapped + (size_t)y * bpr, (size_t)w * 4u);
    }
    wgpuBufferUnmap(r->readback_buf);
    return (int32_t)((uint64_t)w * h * 4u);
}

// Reads back the indirect command buffer of the last Phase B frame and counts
// visible instances/triangles. Test/debug use only; it stalls the GPU.
uint32_t blood_render_debug_visible(uint64_t handle, uint32_t *out_triangles) {
    BRenderer *r = br_from_handle(handle);
    if (out_triangles) *out_triangles = 0u;
    if (!r || r->n_instances == 0u || r->lost) return 0u;
    uint64_t bytes = (uint64_t)r->n_instances * sizeof(DrawArgs);
    if (r->debug_size < bytes) {
        br_release_buffer(&r->debug_buf);
        r->debug_buf = br_make_buffer(r, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead, bytes, "debug_readback");
        if (!r->debug_buf) return 0u;
        r->debug_size = bytes;
    }
    WGPUCommandEncoderDescriptor ced = WGPU_COMMAND_ENCODER_DESCRIPTOR_INIT;
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(r->device, &ced);
    if (!enc) return 0u;
    wgpuCommandEncoderCopyBufferToBuffer(enc, r->indirect_buf, 0u, r->debug_buf, 0u, bytes);
    WGPUCommandBuffer cmd = wgpuCommandEncoderFinish(enc, NULL);
    wgpuCommandEncoderRelease(enc);
    if (!cmd) return 0u;
    wgpuQueueSubmit(r->queue, 1u, &cmd);
    wgpuCommandBufferRelease(cmd);
    wgpuDevicePoll(r->device, WGPU_TRUE, NULL);
    if (!br_wait_map(r, r->debug_buf, 0u, (size_t)bytes)) return 0u;
    const DrawArgs *args = (const DrawArgs *)wgpuBufferGetConstMappedRange(r->debug_buf, 0u, (size_t)bytes);
    if (!args) { wgpuBufferUnmap(r->debug_buf); return 0u; }
    uint32_t visible = 0u, triangles = 0u;
    for (uint32_t i = 0; i < r->n_instances; i++) {
        if (args[i].instance_count > 0u) {
            visible += args[i].instance_count;
            triangles += args[i].index_count / 3u;
        }
    }
    wgpuBufferUnmap(r->debug_buf);
    if (out_triangles) *out_triangles = triangles;
    r->last_visible = visible;
    r->last_triangles = triangles;
    return visible;
}
