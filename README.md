# blood_render

**A low-overhead 3D renderer, ECS, and glTF 2.0 asset pipeline written in [Blood](https://blood-lang.org).**

[![CI](https://github.com/Xover-Official/blood/actions/workflows/ci.yml/badge.svg)](https://github.com/Xover-Official/blood/actions/workflows/ci.yml)
[![Tag](https://img.shields.io/github/v/tag/Xover-Official/blood?color=blue)](https://github.com/Xover-Official/blood/tags)
[![Language: Blood](https://img.shields.io/badge/language-Blood-8b0000)](https://blood-lang.org)
[![Backend: wgpu-native v29 / Vulkan](https://img.shields.io/badge/backend-wgpu--native%20v29%20%2F%20Vulkan-4b8bbe)](https://github.com/gfx-rs/wgpu-native)

![Animated turntable of a 5x5 grid of PBR cubes rendered by blood_render](docs/media/demo.gif)

*30 frames rendered by `blood_render_demo` headless on Vulkan. A 5x5 grid of
`blood_ecs` entities with `Transform` + `Bounds`, textured PBR cubes loaded from
`.glb`, GPU frustum culling, indirect draws, and a visibility-buffer resolve pass.*

![Static render of the cube grid](docs/media/hero.png)

## Highlights

- **Pure-Blood, zero runtime glue** — game loop, scene packing, ECS and `.glb`
  loading are Blood code. Only the GPU layer is C (`render.c`) behind a Blood
  `extern service`. No Python or JavaScript runs at runtime.
- **glTF 2.0 / `.glb` loader (`blood_gltf`)** — meshes (triangle-expanded),
  normals, tangents, UVs, metallic-roughness PBR materials, decoded PNG/JPEG
  textures, scene-node instances, skins (joints + inverse bind matrices) and
  animation channels.
- **Skeletal animation on the GPU** — `JOINTS_0` / `WEIGHTS_0` and node
  hierarchies feed linear-blend skinning in the vertex and resolve shaders.
  `Scene.update_animation` samples a clip (translation, rotation, scale) and
  uploads joint matrices for the next frame. Culling spheres follow the animated
  joint matrices so moving skinned characters are not culled early.
- **Directional shadow map (`blood_render`)** — a single-cascade 1024x1024
  `Depth32Float` shadow map rendered depth-only before the main pass, sampled
  with 3x3 PCF in both the forward and visibility resolve shaders.
  `Renderer.set_shadow(r, light_vp, bias, strength)` enables it.
- **Physics (`blood_physics`)** — pure-Blood AABB, sphere and capsule raycasts,
  overlap tests, swept-AABB sliding collision (no tunneling), ground checks and
  fixed-timestep ECS stepping with gravity.
- **Two render paths (`blood_render`)**
  - **Phase A — Forward:** instanced Cook-Torrance PBR draws with one directional
    light, packed 2D-array textures, and one shared material bind group.
  - **Phase B — Visibility Buffer:** a compute shader culls instances against
    the `blood_math` frustum and writes `DrawIndexedIndirect` arguments; a
    visibility pass rasterizes into an `rg32uint` target with
    `MultiDrawIndexedIndirect`; a resolve pass shades only visible pixels.
- **ECS-driven rendering (`blood_ecs`)** — every entity with `Transform` +
  `Bounds` becomes a GPU instance; `Bounds` becomes the culling sphere.
- **Headless and windowed** — render to a PNG with no display, or open an X11
  window with XCB and toggle render modes live.
- **Tested** — unit, property-based, and real-GPU render tests run headlessly in
  CI on every push.

## Repository layout

```
blood_math/          Vec2/3/4, Quat, Mat4, Aabb, Plane, Frustum       (pure Blood)
blood_ecs/           archetype World, Transform/Velocity/Bounds       (pure Blood)
blood_gltf/          .glb / glTF 2.0 binary loader                    (pure Blood)
blood_physics/       raycasts, overlaps, swept AABB, ECS stepping     (pure Blood)
blood_render/        wgpu-native renderer, scene upload, WGSL shaders (Blood + C)
blood_render_demo/   windowed viewer + headless image/turntable export
docs/media/          README images and animation frames
workspace.blood      workspace member list
wgpu-clang           Clang wrapper that adds the wgpu-native search paths
```

## Requirements (Linux)

| Dependency | Why | Notes |
|---|---|---|
| **Blood 0.0.27** | Compiler and package manager | `curl -fsSL https://blood-lang.org/install.sh \| sh -s -- --version 0.0.27` |
| **Clang 19+** | C23 build (`#embed`, `-std=c23`) | `clang-19` on Ubuntu 24.04; the wrapper also sets `-DUI_LINUX_HAS_WGPU=1` |
| **wgpu-native v29** | Vulkan bindings and library | Unpacked at `~/.local/wgpu-native/{include,lib}` |
| **Vulkan loader + driver** | GPU or software rasterizer | `libvulkan1` + `mesa-vulkan-drivers` (lavapipe) for headless runs |
| **XCB headers** | Windowed mode | `libxcb1-dev` |

### Install wgpu-native v29

```sh
mkdir -p "$HOME/.local/wgpu-native"
curl -fsSL -o /tmp/wgpu-native.zip \
  https://github.com/gfx-rs/wgpu-native/releases/download/v29.0.1.1/wgpu-linux-x86_64-release.zip
unzip -q -o /tmp/wgpu-native.zip -d "$HOME/.local/wgpu-native"
```

The repository's [`wgpu-clang`](wgpu-clang) wrapper points `clang-19` at
`~/.local/wgpu-native`. Blood clears `CPATH`, so set `BLOOD_CC` to the wrapper:

```sh
export BLOOD_CC="$PWD/wgpu-clang"
```

`wgpu-native` is expected in `$HOME/.local/wgpu-native`. If yours is elsewhere,
edit the `prefix` variable in `wgpu-clang`.

## Quick start

Run these commands from the repository root.

```sh
export BLOOD_CC="$PWD/wgpu-clang"

# Typecheck and run the whole workspace (55 tests: math, ECS, glTF, physics, render)
blood check
blood test

# Interactive viewer: V toggles Forward / Visibility Buffer, Esc quits
blood run blood_render_demo

# Headless render to PNG (no DISPLAY or window needed)
blood run blood_render_demo -- --headless --out /tmp/demo.png

# Options
#   --forward         Phase A forward render (default is Phase B visibility buffer)
#   --glb <path>      Use another .glb (default: blood_render/assets/cube_pbr.glb)
#   --angle <deg>     Orbit the camera around the grid (headless turntable export)
#   --out <png>       Write the headless frame to a PNG file
```

The demo prints culling counts, for example:

```
demo: mode=RenderMode.Visibility visible_instances=25 triangles=300
```

## Use the packages in your own project

The workspace packages can be fetched from this repository at tag `v0.3.0`.
`blood pkg add` resolves the sibling packages (`blood_math`, `blood_ecs`,
`blood_gltf`, `blood_physics`) automatically from the same tag.

```sh
blood pkg add github:Xover-Official/blood@v0.3.0 --path blood_math
blood pkg add github:Xover-Official/blood@v0.3.0 --path blood_ecs
blood pkg add github:Xover-Official/blood@v0.3.0 --path blood_gltf
blood pkg add github:Xover-Official/blood@v0.3.0 --path blood_physics
blood pkg add github:Xover-Official/blood@v0.3.0 --path blood_render --allow-ffi
```

`blood_render` compiles native C and links `wgpu_native` and `xcb`, so it needs
`--allow-ffi` and the `BLOOD_CC` wrapper described above. Add a package only
when you use its namespace directly. For example, a project that only uses
`blood_math` needs only the first line.

> Tag-pinned fetch is the stable path. `.Blood` dependencies (`image`, `verify`)
> pin to the compiler's release tag as usual.

## Minimal program

```blood
namespace game

pub fn main() -> u8 {
    provide { std.sys.SystemEnv, std.sys.SystemFs, std.sys.SystemStdio, blood_render.RenderSys } {
        app() ?? 1u8
    }
}

priv fn app() -> u8 needs { std.sys.Env, std.sys.Fs, std.sys.Stdio, blood_render.RenderSys }
    fails { std.sys.IoError, blood_gltf.GlbError, image.Error } {
    let bytes = std.sys.Fs.read("model.glb")?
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

    let eye = blood_math.Vec3.new(4.0, 3.0, 4.0)
    let view = blood_math.Mat4.look_at_rh(eye, blood_math.Vec3.new(0.0, 0.0, 0.0), blood_math.Vec3.Y)
    let proj = blood_math.Mat4.perspective_rh_zo(0.7853982, 960.0 / 600.0, 0.1, 100.0)
    let vp = blood_math.Mat4.mul(proj, view)

    let light = blood_math.Vec3.new(0.4, 0.8, 0.5)
    r.set_camera(vp, eye, light, blood_math.Vec3.new(1.0, 1.0, 1.0), 2.5, blood_math.Vec3.new(0.15, 0.17, 0.2))
    while (r.poll(16i32) & blood_render.EVENT_QUIT) == 0i32 {
        if !r.render(blood_render.RenderMode.Visibility) { break }
    }
    0u8
}
```

## Architecture

```
                 .glb file
                    │
                    ▼
             blood_gltf.load_glb
   meshes · materials · textures · instances · skins · animations
                    │
                    ▼
        blood_render.Scene  ◄──── Scene.add_ecs ◄──── blood_ecs.World
   mesh/material/image/instance lists                 Transform + Bounds
                    │
                    ▼  Scene.upload(r)
 ┌──────────────────────────────────────────────────────────────┐
 │ render.c (wgpu-native v29 / Vulkan)                          │
 │  vertex + instance + material + texture-array buffers        │
 │                                                              │
 │  Phase A (Forward)          Phase B (Visibility Buffer)      │
 │  draw_indexed per mesh      cull.wgsl compute → indirect     │
 │  Cook-Torrance PBR          visibility pass (rg32uint)       │
 │                             resolve pass (fullscreen tri)    │
 └──────────────────────────────────────────────────────────────┘
                    │
                    ▼
        swapchain (X11/XCB)  or  offscreen RGBA8 target
```

### Render passes

| Pass | Shader | Target | Purpose |
|---|---|---|---|
| Cull (compute) | `cull.wgsl.inc` | indirect draw buffer | One invocation per instance; sphere vs. 6 frustum planes; writes `instance_count` 0 or 1 |
| Forward | `shaders.wgsl.inc` | swapchain / RGBA8 | Instanced PBR with base color, normal, metallic-roughness textures |
| Visibility | `shaders.wgsl.inc` | `rg32uint` | `(instance + 1, triangle id)` with de-indexed triangles |
| Resolve | `shaders.wgsl.inc` | swapchain / RGBA8 | Fullscreen triangle; shades only pixels with a visible triangle |

The device enables `IndirectFirstInstance` when the adapter supports it. Phase B
needs it because each indirect command selects its instance with `firstInstance`.

## API overview

Full signatures, invariants and code patterns for AI agents are in
[`AGENT.md`](AGENT.md). Short version:

- **`blood_math`** — `Vec2/3/4`, `Quat`, `Mat4` (column-major, right-handed,
  clip depth 0..1), `Aabb`, `Plane`, `Frustum`.
- **`blood_ecs`** — `World` (archetype storage, deferred structural commands,
  `sync`), `Transform`, `Velocity`, `Bounds`, `SpawnBundle`, `Entity`, queries.
- **`blood_gltf`** — `load_glb(bytes) -> GlbModel fails { GlbError }` with
  `GlbMesh`, `GlbMaterial`, `GlbInstance`, `GlbSkin`, `GlbAnimation`,
  `GlbNode`, `GlbRig`, `rig_skin_matrices`, `rig_animation_duration`.
- **`blood_physics`** — `Ray`, `RayHit`, `Sweep`, `MoveResult`, `PhysicsConfig`,
  `StepStats`, `StaticWorld`; `raycast_aabb/sphere/capsule`, overlap tests,
  `sweep_aabb_delta`, `sweep_aabb`, `is_grounded`, `move_and_slide`,
  `step_ecs_fixed`, `step_ecs`.
- **`blood_render`** — `Renderer` (`open`, `open_headless`, `close`, `resize`,
  `poll`, `width`, `height`, `set_camera`, `set_shadow`, `render`, `read_pixels`,
  `debug_visible`, `set_joint_matrices`), `RenderMode.{Forward, Visibility}`,
  `Scene` (`new`, `add_model`, `add_model_geometry`, `add_instance`,
  `add_ecs`, `upload`, `update_animation`, `animation_duration`, `rig_count`).

## Testing and CI

- `blood check` typechecks the workspace.
- `blood test` runs 55 tests: 17 `blood_math`, 21 `blood_ecs`, 1 `blood_gltf`,
  6 `blood_physics`, 10 `blood_render` (including GPU renders on headless Vulkan).
- `.github/workflows/ci.yml` installs Blood 0.0.27, Clang 19, XCB headers,
  wgpu-native v29 and lavapipe on Ubuntu 24.04, then runs `blood check`,
  `blood test` (with `BLOOD_NO_VERDICT_CACHE=1`) and a headless demo render.

## Status and roadmap

| Area | Status |
|---|---|
| `blood_math` vectors, quaternions, matrices, shapes | ✅ tested |
| `blood_ecs` archetype world, components, queries | ✅ tested |
| `blood_gltf` `.glb` meshes, PBR, textures, skins, animations | ✅ tested |
| Forward instanced PBR renderer | ✅ tested headless + windowed path compiles |
| GPU frustum culling + indirect draws + visibility buffer | ✅ tested |
| GPU skeletal skinning and animation playback | ✅ tested (4 weights/vertex, TRS clips, dynamic bounds) |
| Single-cascade directional shadow map (3x3 PCF) | ✅ tested headless |
| Image-based lighting | ⬜ not yet |
| `blood_physics` raycasts, overlaps, swept AABB, ECS stepping | ✅ tested |
| `blood_audio` (miniaudio wrapper) | ⬜ planned |
| Playable showcase game | ⬜ planned |

### Known limits

- Window creation supports X11/XCB only. The windowed loop is not exercised in
  CI (no X server), but it compiles and links.
- Skinning supports up to 4 joint influences per vertex and LINEAR / STEP keys
  (CUBICSPLINE is sampled through its key values, tangents are ignored).
- Skinned instances use identity model matrices; joint matrices carry world
  placement. `Scene.update_animation` recomputes a conservative world-space
  culling sphere from the joint matrices and the rest mesh bounds.
- Shadows use one 1024x1024 orthographic cascade with 3x3 PCF and a fixed depth
  bias; there are no cascades or per-light settings.
- No mipmaps, no IBL, one directional light, no MSAA, single color target.
- `blood_ecs.Bounds` uses `blood_math.Aabb` internally; GPU culling uses the
  world-space bounding sphere derived from the transform and half extents.
- Texture arrays share one size and one bind group. All textures are resampled
  to a common size during `Scene.upload`.

## Package documentation

- [`blood_render/README.md`](blood_render/README.md) — renderer internals and limits.
- [`AGENT.md`](AGENT.md) — machine-oriented guide with exact public APIs, build
  commands and Blood language traps.
