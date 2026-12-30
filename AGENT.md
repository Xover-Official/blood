# AGENT.md — guide for AI coding agents

This file tells an AI agent (OpenCode, Claude Code, Cursor, Codex, …) everything
needed to build a 3D game or tool on this workspace on the first try. Read it
before writing code. Then use `blood map` and `blood show --sig` for more detail.

## 1. What this repository is

A Blood workspace with six packages:

| Package | Kind | Purpose |
|---|---|---|
| `blood_math` | pure Blood | `Vec2/3/4`, `Quat`, `Mat4`, `Aabb`, `Plane`, `Frustum` |
| `blood_ecs` | pure Blood | Archetype ECS: `World`, `Entity`, `Transform`, `Velocity`, `Bounds` |
| `blood_gltf` | pure Blood | glTF 2.0 binary `.glb` loader (meshes, PBR, textures, skins, animations) |
| `blood_physics` | pure Blood | Raycasts, overlaps, swept-AABB sliding collision, ECS fixed-timestep stepping |
| `blood_render` | Blood + C | wgpu-native v29 (Vulkan) renderer: forward PBR, shadows, compute culling, visibility buffer |
| `blood_render_demo` | app | Windowed viewer + headless PNG/turntable export |

Blood 0.0.27 is the pinned compiler. Run all commands from the repository root.

## 2. Environment setup (Linux)

Required: Blood 0.0.27, Clang 19+, wgpu-native v29 unpacked at
`~/.local/wgpu-native/{include,lib}`, `libxcb1-dev`, `libvulkan1`, and a Vulkan
driver (`mesa-vulkan-drivers` gives lavapipe for headless machines).

```sh
# 1. Blood (once)
curl -fsSL https://blood-lang.org/install.sh | sh -s -- --version 0.0.27
# binary lands in ~/.blood/bin/blood

# 2. wgpu-native v29 (once)
mkdir -p "$HOME/.local/wgpu-native"
curl -fsSL -o /tmp/wgpu-native.zip \
  https://github.com/gfx-rs/wgpu-native/releases/download/v29.0.1.1/wgpu-linux-x86_64-release.zip
unzip -q -o /tmp/wgpu-native.zip -d "$HOME/.local/wgpu-native"

# 3. Every shell / build: use the Clang wrapper (REQUIRED)
export BLOOD_CC="$PWD/wgpu-clang"
```

`BLOOD_CC` is mandatory. Without it the link step fails with
`unable to find library -lwgpu_native`. `wgpu-clang` runs `clang-19` with
`-DUI_LINUX_HAS_WGPU=1`, the wgpu-native include/lib paths, and an rpath.

Always verify your work with:

```sh
blood check        # typecheck + ownership; fast
blood test         # all workspace tests; needs a Vulkan device or lavapipe
```

`BLOOD_NO_VERDICT_CACHE=1` is used in CI to avoid stale verdict caches.

## 3. Blood language rules that bite

- No `var`. Use `let`, and assign to it again for mutation.
- No `+` for `str`. Use interpolation: `"${x} is ${y}"`.
- `str` is not a byte slice. For bytes: `std.bytes.of_str(s).view_of()`.
- Out parameters: pass with `mut` at the call site and in the signature.
- Mutable slice helper parameters need `mut` at the call site.
- `Vec.with_capacity` does not set length. Use `Vec.filled<T>(len, value)` when
  you need `len` elements. `Vec.new<T>()` is the empty vector.
- Helpers that read files need `needs { std.sys.Fs }` (or `.Env`, `.Stdio`).
- Anything that uses `?` must declare `fails { ... }`. Call it from a function
  that can return the error, or handle with `??`, `try/catch`.
- Output: `std.sys.Stdio.write_out("...")?` (it fails on I/O) and
  `std.sys.Stdio.eprintln("...")`. There is no `Stdio.println`.
- Arguments: `std.os.args()` returns `Vec<str>` without `argv[0]`.
- Tests: `test "name" { ... }`, `assert(...)`, `std.test.fail_msg(...)`.
  Tests that use services wrap the body in
  `provide { std.sys.SystemFs, blood_render.RenderSys } { ... }` and use `?`.
- No `(void)x`. No `u32`-suffixed hex literals such as `0x4E4F534Au32`; write
  the literal unsuffixed.
- Blood FFI slice parameters (`[T]`) pass `(pointer, length)` as two ABI words.
  A C function must accept `T *ptr, size_t len` after every Blood slice.
- Helper functions named with a dot are methods: `Type.method(value, ...)`.
  There is no `self` keyword.

Useful inspection commands:

```sh
blood map                                  # workspace tree and module outlines
blood show blood_render.Renderer --sig     # exact symbol signatures
blood guide std                            # stdlib cheat sheet
blood guide language                       # syntax reference
```

## 4. Public API reference

All namespaces match their package names (`blood_math.Vec3`, `blood_ecs.World`,
etc.).

### 4.1 `blood_math`

Column-major right-handed math. Clip depth is `0..1` (Vulkan / WebGPU).

```blood
// Vectors: Vec2 {x,y}, Vec3 {x,y,z}, Vec4 {x,y,z,w}  (fields pub, f32)
Vec3.new(x, y, z) -> Vec3          Vec3.splat(v) -> Vec3
Vec3.ZERO / ONE / X / Y / Z / NEG_X / NEG_Y / NEG_Z
Vec3.add/sub/mul/div(a, b) -> Vec3  Vec3.scale(a, s) -> Vec3  Vec3.neg(a) -> Vec3
Vec3.dot(a, b) -> f32              Vec3.cross(a, b) -> Vec3
Vec3.length_sq/length(a) -> f32    Vec3.distance(a, b) -> f32
Vec3.try_normalize(a) -> Option<Vec3>
Vec3.normalize_or_zero(a) -> Vec3  Vec3.lerp(a, b, t) -> Vec3
Vec3.abs/min/max/clamp/…
Vec3.extend(a, w) -> Vec4          Vec4.truncate(a) -> Vec3
// Vec2 and Vec4 have the same operation family (Vec2.perp, Vec4.dot, …).

// Quat {x,y,z,w}
Quat.IDENTITY
Quat.from_xyzw(x,y,z,w)            Quat.from_axis_angle(axis, angle)
Quat.from_rotation_x/y/z(angle)
Quat.mul(a, b) -> Quat             Quat.mul_vec3(q, v) -> Vec3
Quat.slerp(a, b, t) / Quat.nlerp(a, b, t) -> Quat
Quat.inverse(q) / Quat.conjugate(q) / Quat.normalize_or_identity(q)
Quat.try_normalize(q) -> Option<Quat>
Quat.to_mat4(q) -> Mat4

// Mat4 { x_axis, y_axis, z_axis, w_axis: Vec4 }  — columns, @repr(C)
Mat4.IDENTITY                      Mat4.from_cols(x, y, z, w) -> Mat4
Mat4.from_translation(t)           Mat4.from_scale(s)
Mat4.from_uniform_scale(s)         Mat4.from_axis_angle(axis, angle)
Mat4.from_rotation_x/y/z(angle)    Mat4.from_quat(q)
Mat4.from_scale_rotation_translation(scale, rotation, translation)
Mat4.mul(a, b) -> Mat4             Mat4.mul_vec4(m, v) -> Vec4
Mat4.transform_point3(m, p) -> Vec3   Mat4.transform_vector3(m, v) -> Vec3
Mat4.transpose(m) / Mat4.determinant(m) / Mat4.try_inverse(m) -> Option<Mat4>
Mat4.look_at_rh(eye, target, up) -> Mat4
Mat4.perspective_rh_zo(fov_y_rad, aspect, z_near, z_far) -> Mat4
Mat4.perspective_rh_no(fov_y_rad, aspect, z_near, z_far) -> Mat4
Mat4.orthographic_rh_zo(left, right, bottom, top, near, far) -> Mat4

// Shapes
Aabb { min: Vec3, max: Vec3 }
Aabb.EMPTY  Aabb.new(min, max)  Aabb.from_center_extents(c, e)
Aabb.from_center_half_extents(c, he)  Aabb.from_points(points)
Aabb.expand/union/contains/contains_box/intersects/center/extents/volume
Aabb.half_extents(b) -> Vec3  Aabb.transformed(b, m) -> Aabb
Plane { normal: Vec3, d: f32 }
Plane.new(normal, d)  Plane.normalized(p)  Plane.signed_distance(p, point)
Plane.flipped(p)
Frustum { left, right, bottom, top, near, far: Plane }  // move-only, not Copy
Frustum.from_view_projection(m)      // clip depth 0..1
Frustum.from_view_projection_no(m)   // clip depth -1..1
Frustum.planes(f) -> [Plane; 6]      Frustum.contains_point(f, p)
Frustum.intersects_sphere(f, center, radius) -> bool
Frustum.intersects_aabb(f, b) / Frustum.contains_aabb(f, b) -> bool
```

### 4.2 `blood_ecs`

```blood
// Components (all @derive(Copy) where noted)
Transform { position: Vec3, rotation: Vec3 (Euler XYZ radians), scale: Vec3 }
Transform.IDENTITY  Transform.at(position)
Velocity { linear: Vec3 }  Velocity.from_linear(v)
Bounds { aabb: blood_math.Aabb, half_extents: Vec3 }
Bounds.at(center, half_extents)   // sets aabb = center ± half_extents

// Spawn bundle helpers (mutate the bundle; pass it to World.spawn)
SpawnBundle.new() -> SpawnBundle
SpawnBundle.set_transform(b, t) / set_velocity(b, v) / set_bounds(b, b)

// World
World.new() -> World
World.spawn(w, bundle) -> Entity
World.spawn_empty(w) -> Entity
World.spawn_transform(w, t) -> Entity
World.spawn_tv(w, t, v) -> Entity
World.spawn_tvb(w, t, v, b) -> Entity
World.spawn_bounds_only(w, t, b) -> Entity
World.despawn(w, entity) -> bool
World.add_transform/add_velocity/add_bounds(w, e, value) -> bool
World.remove_transform/remove_velocity/remove_bounds(w, e) -> bool
World.is_alive(w, e) -> bool
World.get_transform/get_velocity/get_bounds(w, e) -> Option<…>
World.set_transform/set_velocity/set_bounds(w, e, value) -> bool
World.has_transform/has_velocity/has_bounds(w, e) -> bool
World.alive_count(w) -> u64     World.frame(w) -> u64
World.pending_commands(w) -> u64   World.archetype_count(w) -> u64

// Mutation / stepping
World.sync(w)                    // apply queued structural commands
World.run_system(w, f: fn(mut World, f32) -> (), dt)
World.integrate_velocity(w, dt)  // position += velocity * dt
World.update_bounds(w)           // bounds.aabb follows Transform

// Queries (closure-based; no allocation)
World.for_each_transform(w, |Transform| -> ())
World.for_each_transform_velocity(w, |mut Transform, Velocity| -> ())
World.for_each_entity_transform(w, |Entity, Transform| -> ())
World.for_each_entity_transform_bounds(w, |Entity, Transform, Bounds| -> ())
World.archetypes_view(w) -> [Archetype]
// Archetype rows: entity_at, transform_at, velocity_at, bounds_at,
// transforms_view/mut, velocities_view/mut, bounds_view/mut, entity_count
Entity { index: u32, generation: u32 }  Entity.INVALID
Entity.new(index, generation)
```

Structural changes (`spawn`, `despawn`, add/remove component) queue while a
system runs and apply at the next `World.sync`. Outside a system they apply
immediately. `run_system` calls `sync` at the boundary for you.

### 4.3 `blood_gltf`

```blood
load_glb(bytes: [u8]) -> GlbModel fails { GlbError }

GlbError: NotGlb | UnsupportedVersion { version } | BadChunk | BadJson
        | BadAccessor { index } | BadImage | DecodeFailed

GlbModel {
    meshes: Vec<GlbMesh>,
    materials: Vec<GlbMaterial>,
    images: Vec<image.Image>,
    instances: Vec<GlbInstance>,
    skins: Vec<GlbSkin>,
    animations: Vec<GlbAnimation>,
    name: str,
}

GlbMesh { vertices: Vec<f32>, indices: Vec<u32>, material: u64, sphere: [f32;4], name: str,
          joints: Vec<u32>, weights: Vec<f32> }
// 16 floats per vertex: pos.xyz, 1, normal.xyz, 0, tangent.xyzw, uv.xy, 0, 0
// Triangles are de-indexed: 3 unique vertices per triangle, indices are 0..count
// joints / weights have 4 entries per vertex (all zero when the mesh has no skin)
// sphere = local centre xyz + radius

GlbMaterial {
    base_color: [f32;4], metallic: f32, roughness: f32,
    normal_scale: f32, occlusion: f32, emissive: [f32;3],
    base_image/normal_image/mr_image: Option<u64>,
}

GlbInstance { mesh: u64, transform: Mat4, tint: [f32;4], skin: Option<u64> }
GlbSkin { joints: Vec<u64>, skeleton: Option<u64>, inverse_bind: Vec<f32> }
GlbAnimationChannel { node: Option<u64>, path: str, interpolation: str,
                      times: Vec<f32>, values: Vec<f32> }
GlbAnimation { name: str, channels: Vec<GlbAnimationChannel> }
GlbNode { parent: Option<u64>, children: Vec<u64>,
          translation: Vec3, rotation: Quat, scale: Vec3, matrix: Option<Mat4> }
GlbRig { nodes: Vec<GlbNode>, skins: Vec<GlbSkin>, animations: Vec<GlbAnimation> }

GlbModel.to_rig(m) -> GlbRig              // copy rig-only data (no meshes/textures)
GlbModel.skin_matrices(m, skin, anim: Option<u64>, time) -> Vec<f32>
GlbModel.animation_duration(m, anim) -> f32
rig_skin_matrices(rig, skin, anim: Option<u64>, time) -> Vec<f32>  // 16 floats per joint
rig_animation_duration(rig, anim) -> f32
```

`anim = .None` is the rest pose. Skin matrices are column-major
`jointWorld * inverseBind` and already include the joint's world placement.
LINEAR and STEP are exact; CUBICSPLINE uses the key values without tangents.

### 4.4 `blood_physics`

Pure-Blood collision queries and character/ECS motion. Boxes are
`blood_math.Aabb`.

```blood
Ray.new(origin: Vec3, dir: Vec3) -> Ray      // dir need not be normalized
Ray { origin: Vec3, dir: Vec3 }
RayHit { t: f32, point: Vec3, normal: Vec3 }
Sweep { hit: bool, time: f32, normal: Vec3 }  // time = fraction of displacement in [0, 1]
MoveResult { position: Vec3, velocity: Vec3, grounded: bool, hits: u32 }
PhysicsConfig { gravity: Vec3 = (0, -9.81, 0), fixed_dt: f32 = 1/60, max_substeps: u64 = 240,
                skin: f32 = 0.001, ground_probe: f32 = 0.02, max_slide_iterations: u32 = 4 }
StepStats { substeps: u64, bodies: u64, grounded: u64, hits: u64 }
StaticWorld { boxes: Vec<Aabb> }
StaticWorld.new() -> StaticWorld
StaticWorld.add_box(w, aabb: Aabb) -> u64
StaticWorld.box_count(w) -> u64

raycast_aabb(ray: Ray, box: Aabb) -> Option<RayHit>
raycast_sphere(ray: Ray, center: Vec3, radius: f32) -> Option<RayHit>
raycast_capsule(ray: Ray, a: Vec3, b: Vec3, radius: f32) -> Option<RayHit>
sphere_overlap(ca: Vec3, ra: f32, cb: Vec3, rb: f32) -> bool
sphere_aabb_overlap(center: Vec3, radius: f32, box: Aabb) -> bool
sphere_capsule_overlap(center: Vec3, radius: f32, a: Vec3, b: Vec3, cap_radius: f32) -> bool
closest_point_on_segment(p: Vec3, a: Vec3, b: Vec3) -> Vec3
closest_points_segments(a0, a1, b0, b1) -> (Vec3, Vec3)
capsule_overlap(a0: Vec3, a1: Vec3, ra: f32, b0: Vec3, b1: Vec3, rb: f32) -> bool
sweep_aabb_delta(mover: Aabb, delta: Vec3, obstacle: Aabb) -> Sweep
sweep_aabb(mover: Aabb, velocity: Vec3, obstacle: Aabb, dt: f32) -> Sweep
is_grounded(position: Vec3, half_extents: Vec3, statics: StaticWorld, probe: f32) -> bool
move_and_slide(position: Vec3, half_extents: Vec3, velocity: Vec3,
               statics: StaticWorld, dt: f32, cfg: PhysicsConfig) -> MoveResult
step_ecs_fixed(mut world: World, statics: StaticWorld, h: f32, cfg: PhysicsConfig) -> StepStats
step_ecs(mut world: World, statics: StaticWorld, dt: f32, cfg: PhysicsConfig) -> StepStats
```

`move_and_slide` sweeps an AABB, slides along hit normals up to
`max_slide_iterations`, and reports ground contact. `step_ecs` splits `dt` into
`fixed_dt` substeps and applies gravity + `move_and_slide` to every entity with
`Transform` + `Velocity` + `Bounds`, writing back position/velocity and updating
`Bounds`. `step_ecs_fixed` runs one explicit substep. Sweeps are continuous, so
fast movers do not tunnel through thin boxes.

### 4.5 `blood_render`

```blood
extern service RenderSys { … }   // C ABI in render.c; provided in main()
RenderMode.Forward | RenderMode.Visibility
EVENT_QUIT = 1   EVENT_TOGGLE_MODE = 2   EVENT_RESIZE = 4

Renderer { handle: u64 }
Renderer.open(title: str, width: u32, height: u32) -> Option<Renderer>
Renderer.open_headless(width: u32, height: u32) -> Option<Renderer>
Renderer.close(r)
Renderer.resize(r, width, height) -> bool
Renderer.poll(r, wait_ms: i32) -> i32      // event bitmask; returns after wait or event
Renderer.width(r) -> u32    Renderer.height(r) -> u32
Renderer.set_camera(r, view_proj: Mat4, eye: Vec3, light_dir: Vec3,
                    light_color: Vec3, intensity: f32, ambient: Vec3)
Renderer.set_shadow(r, light_vp: Mat4, bias: f32, strength: f32) -> bool
Renderer.render(r, mode: RenderMode) -> bool
Renderer.read_pixels(r) -> Vec<u8>         // headless only; RGBA8, w*h*4
Renderer.debug_visible(r) -> (u32, u32)    // (visible instances, triangles); stalls GPU
Renderer.set_joint_matrices(r, matrices: [f32]) -> bool // 16 floats per joint

Scene.new() -> Scene
Scene.add_model(s: Scene, m: GlbModel) -> ModelRef        // adds geometry + default instances
Scene.add_model_geometry(s: Scene, m: GlbModel) -> ModelRef // geometry only
Scene.add_instance(s, mesh: u64, model: Mat4, tint: [f32;4])
Scene.add_ecs(s, w: World, mesh: u64, tint: [f32;4]) -> u64  // one instance per Transform+Bounds
Scene.upload(s: Scene, r: Renderer) -> bool
Scene.mesh_count/instance_count/material_count/image_count/rig_count(s) -> u64
Scene.instance_at(s, index) -> SceneInstance
transform_matrix(t: blood_ecs.Transform) -> Mat4
Scene.update_animation(s, r, rig: u64, anim: u64, time: f32) -> bool
Scene.animation_duration(s, rig: u64, anim: u64) -> f32
ModelRef { first_mesh, mesh_count, first_instance, instance_count }
SceneInstance { mesh, model, tint, sphere: Option<[f32;4]>, skin_base: u64, skin_count: u64 }
SkinInstance { rig, skin, base, count, instance }   // internal record per animated skin

// Required provide set for any program that renders:
provide { std.sys.SystemEnv, std.sys.SystemFs, std.sys.SystemStdio, blood_render.RenderSys } { … }
```

Renderer behavior:

- `Renderer.open` creates an X11/XCB window with a Vulkan surface (windowed
  mode needs `DISPLAY`). `open_headless` renders to an offscreen RGBA8 target
  and needs no display.
- Call `Scene.upload(r)` once after building the scene and before the first
  `render`.
- Call `set_camera` before `render`. `view_proj = proj * view`, column-major
  with clip depth 0..1. `light_dir` points from the scene toward the light.
- Shadows are off by default. `set_shadow(light_vp, bias, strength)` enables one
  1024x1024 single-cascade directional shadow map. `light_vp` is an orthographic
  light view-projection (column-major, clip depth 0..1), for example
  `Mat4.mul(Mat4.orthographic_rh_zo(-6, 6, -6, 6, 0.1, 40), Mat4.look_at_rh(light_pos, center, Vec3.Y))`.
  Both render modes use 3x3 PCF against that map.
- In windowed mode call `poll` each frame. `EVENT_QUIT` means close.
  `EVENT_TOGGLE_MODE` is set when the user presses `V`; toggle your own
  `RenderMode` and call `set_camera` + `render` again. The C layer does not
  change the mode for you.
- `render` presents only in windowed mode. Headless pixels come from
  `read_pixels` after `render`.
- Use `image.Image { w, h, pixels }` + `image.png_encode(img)?` +
  `std.sys.Fs.write(path, png)?` to save a headless frame.
- Standard instances are a snapshot after `upload`. Skinned instances are the
  exception: `Scene.add_model` stores the rig and rest-pose joint matrices, and
  `Scene.update_animation(r, rig, anim, time)` resamples the clip, uploads
  new joint matrices, and recomputes each skinned instance's culling sphere from
  the joint matrices and the rest mesh bounds so animated characters are not
  culled early.
- `Scene.add_model_geometry` does not store a rig; use `Scene.add_model` for
  animated skinned models or call `GlbModel.skin_matrices` yourself and
  `Renderer.set_joint_matrices` with a scene whose instance skin base/count you
  control.

## 5. Standard recipes

### Open a window and draw an ECS-driven GLB grid

See `blood_render_demo/demo.blood` for the full working example. Minimal flow:

```blood
let bytes = std.sys.Fs.read(glb_path)?
let model = blood_gltf.load_glb(bytes.view_of())?
let scene = blood_render.Scene.new()
let ref = scene.add_model_geometry(move model)

let world = blood_ecs.World.new()
let pos = blood_math.Vec3.new(0.0, 0.0, 0.0)
let bundle = blood_ecs.SpawnBundle {}
bundle.set_transform(blood_ecs.Transform.at(pos))
bundle.set_bounds(blood_ecs.Bounds.at(pos, blood_math.Vec3.splat(0.5)))
let _ = world.spawn(bundle)
let _ = scene.add_ecs(mut world, ref.first_mesh, [1.0, 1.0, 1.0, 1.0])

let r = blood_render.Renderer.open("game", 960u32, 600u32) ?? blood_render.Renderer {}
if r.handle == 0u64 { return 1u8 }
defer r.close()
if !scene.upload(r) { return 1u8 }

let eye = blood_math.Vec3.new(7.0, 5.5, 7.5)
let view = blood_math.Mat4.look_at_rh(eye, blood_math.Vec3.ZERO, blood_math.Vec3.Y)
let proj = blood_math.Mat4.perspective_rh_zo(0.7853982, 960.0 / 600.0, 0.1, 100.0)
let vp = blood_math.Mat4.mul(proj, view)
let light = blood_math.Vec3.new(0.4, 0.8, 0.5)
r.set_camera(vp, eye, light, blood_math.Vec3.new(1.0, 1.0, 1.0), 2.5,
             blood_math.Vec3.new(0.15, 0.17, 0.2))

let running = true
while running {
    let ev = r.poll(16i32)
    if (ev & blood_render.EVENT_QUIT) != 0i32 { running = false }
    let w = r.width()
    let h = r.height()
    if w > 0u32 && h > 0u32 {
        let aspect = w.to_f32() / h.to_f32()
        let vp = blood_math.Mat4.mul(
            blood_math.Mat4.perspective_rh_zo(0.7853982, aspect, 0.1, 100.0),
            blood_math.Mat4.look_at_rh(eye, blood_math.Vec3.ZERO, blood_math.Vec3.Y))
        r.set_camera(vp, eye, light, blood_math.Vec3.new(1.0, 1.0, 1.0), 2.5,
                     blood_math.Vec3.new(0.15, 0.17, 0.2))
        if !r.render(blood_render.RenderMode.Visibility) { running = false }
    }
}
```

### Headless PNG export (works over SSH / CI)

```blood
let r = blood_render.Renderer.open_headless(960u32, 600u32) ?? blood_render.Renderer {}
if r.handle == 0u64 { return 1u8 }
defer r.close()
_ = scene.upload(r)
r.set_camera(vp, eye, light_dir, light_color, 2.5, ambient)
_ = r.render(blood_render.RenderMode.Visibility)
let px = r.read_pixels()
let img = image.Image { w: r.width(), h: r.height(), pixels: px }
let png = image.png_encode(img)?
std.sys.Fs.write("out.png", png)?
```

### Play a skeletal animation clip

```blood
let bytes = std.sys.Fs.read("character.glb")?
let model = blood_gltf.load_glb(bytes.view_of())?
let scene = blood_render.Scene.new()
let _ = scene.add_model(move model)     // stores rig 0 with rest pose

let r = blood_render.Renderer.open("game", 960u32, 600u32) ?? blood_render.Renderer {}
if r.handle == 0u64 { return 1u8 }
defer r.close()
if !scene.upload(r) { return 1u8 }

let t = 0.0f32
while (r.poll(16i32) & blood_render.EVENT_QUIT) == 0i32 {
    t += 0.016
    let dur = scene.animation_duration(0u64, 0u64)
    let phase = if dur > 0.0 { t % dur } else { 0.0 }
    let _ = scene.update_animation(r, 0u64, 0u64, phase)
    // set_camera + render
}
```

`Scene.update_animation` returns `false` for an invalid rig index. Loop all
clips with `scene.rig_count()` / `model.animations.len()`. Skinned instances
ignore their model matrix; joint matrices already place vertices in world space.

### Move an entity (ECS)

```blood
let bundle = blood_ecs.SpawnBundle {}
bundle.set_transform(blood_ecs.Transform.at(pos))
bundle.set_velocity(blood_ecs.Velocity.from_linear(vel))
let e = world.spawn(bundle)
// Each frame:
world.integrate_velocity(dt)
world.update_bounds()
```

Note: `Scene` snapshots transforms at `add_ecs` time. To animate moving
entities on screen, re-add instances or re-create the scene and re-upload.

### Mutable query pattern

```blood
blood_ecs.World.for_each_transform(mut world, { mut t =>
    t.position.y += 0.1
})
```

### Test pattern for renderer code

```blood
test "renders something" {
    provide { std.sys.SystemFs, blood_render.RenderSys } {
        let r = blood_render.Renderer.open_headless(64u32, 64u32) ?? blood_render.Renderer {}
        if r.handle == 0u64 {
            std.test.fail_msg("headless renderer unavailable")
            return
        }
        defer r.close()
        // … build scene, upload, render, assert on read_pixels or debug_visible
    }
}
```

## 6. Build, run and package commands

```sh
export BLOOD_CC="$PWD/wgpu-clang"

blood check
blood test
blood build blood_render_demo -o /tmp/blood_render_demo
/tmp/blood_render_demo --headless --out /tmp/demo.png
blood run blood_render_demo -- --headless --out /tmp/demo.png
blood run blood_render_demo        # requires DISPLAY
```

Demo flags: `--headless`, `--out <png>`, `--forward` (Phase A),
`--glb <path>`, `--angle <deg>` (orbit the camera around the grid).

Packages from git tag `v0.3.0` (siblings resolve automatically):

```sh
blood pkg add github:Xover-Official/blood@v0.3.0 --path blood_math
blood pkg add github:Xover-Official/blood@v0.3.0 --path blood_ecs
blood pkg add github:Xover-Official/blood@v0.3.0 --path blood_gltf
blood pkg add github:Xover-Official/blood@v0.3.0 --path blood_physics
blood pkg add github:Xover-Official/blood@v0.3.0 --path blood_render --allow-ffi
```

`blood_render_demo` needs `caps: [.Fs, .Env, .Stdio]` and `allow_ffi: true` on
its `blood_render` dep (see `blood_render_demo/package.blood`). The
`blood_render` package declares `caps: []` and `test_caps: [.Fs, .Stdio, .Env]`.

## 7. Where to add code

- New math type: `blood_math/*.blood` in namespace `blood_math`; add tests to
  `blood_math/math_tests.blood`.
- New component: `blood_ecs/components.blood` + signature bit in
  `blood_ecs/components.blood` (`COMP_*`) and archetype column wiring in
  `blood_ecs/archetype.blood`/`world.blood`. Add tests to
  `blood_ecs/ecs_tests.blood`.
- New glTF feature: `blood_gltf/glb.blood`; tests in
  `blood_gltf/gltf_tests.blood`.
- New physics feature: `blood_physics/physics.blood`; tests in
  `blood_physics/physics_tests.blood`.
- New GPU feature: C side in `blood_render/render.c`, WGSL in
  `blood_render/shaders.wgsl.inc` / `cull.wgsl.inc`, Blood bindings in
  `blood_render/render.blood`, scene packing in `blood_render/scene.blood`;
  tests in `blood_render/render_tests.blood`.
- New app: create a workspace member directory with `package.blood` (and
  `entry: "pkg.main"`), add it to `workspace.blood` members, and add tests as
  `*_tests.blood`.

## 8. Current limits (do not assume these work)

- Skinning: up to 4 joint influences per vertex, LINEAR / STEP keys (CUBICSPLINE
  uses key values only). `Scene.update_animation` rebuilds conservative culling
  spheres from joint matrices; if you call `Renderer.set_joint_matrices` directly
  the bounds stay at the rest mesh sphere.
- Shadows: one 1024x1024 orthographic cascade, fixed depth/normal bias, 3x3 PCF,
  disabled until `Renderer.set_shadow` is called. No cascades or IBL.
- No mipmaps, no MSAA.
- One directional light. Forward and visibility paths share one shader module.
- `IndirectFirstInstance` device feature is required for Phase B; the C layer
  requests it at device creation.
- Windowed mode is X11/XCB only. CI runs headless only.
- Scene instances are a static snapshot after `Scene.upload`.
- `blood_physics` has no rigid-body dynamics, joints or friction model; it covers
  raycasts, overlaps, swept-AABB sliding motion, ground checks and ECS stepping.
- No `blood_audio` package yet.
- Fixed 3 texture arrays (base color sRGB, normal, metallic-roughness) with one
  shared size per array; textures are resampled during upload.
