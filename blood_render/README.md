# blood_render

A small 3D renderer in Blood over wgpu-native v29 (Vulkan). It reuses the Linux
Vulkan setup from Anomaly's `pkg/ui` (`webgpu.h`, XCB surface, callback polling) and
keeps all GPU work in `render.c` behind the `RenderSys` extern service. Shaders are
WGSL embedded with C23 `#embed`; no Python/JS is used at runtime.

## Packages

- `blood_render` — renderer + scene packing + C wrapper.
- `blood_gltf` — pure-Blood glTF 2.0 binary loader: triangle-expanded meshes, normals,
  tangents, UVs, PBR materials, decoded PNG/JPEG textures, node instances, skins
  (joints + inverse bind matrices) and animation channels.
- `blood_render_demo` — windowed viewer with a headless image export mode.
- `blood_ecs` / `blood_math` — Transform/Bounds archetypes and math types.
- `blood_physics` — pure-Blood raycasts, overlaps, swept-AABB sliding collision and
  ECS fixed-timestep stepping.

## Build requirements

- wgpu-native v29 headers and library at `~/.local/wgpu-native/{include,lib}`.
- A clang wrapper that adds those include/lib paths, and run Blood with it:

```sh
BLOOD_CC=$HOME/was/wgpu-clang blood test blood_render
BLOOD_CC=$HOME/was/wgpu-clang blood run blood_render_demo -- --headless --out /tmp/demo.png
```

## Phase A (forward)

- `Scene.add_model(model)` adds a GLB's meshes, PBR materials, textures and node
  instances. `Scene.add_model_geometry(model)` adds geometry only when instances come
  from the ECS or from `Scene.add_instance`.
- Textures are packed into three 2D-array textures (baseColor sRGB, normal,
  metallic/roughness) with layer 0 defaults, so every material uses one bind group.
- Instances are grouped by mesh on upload; Phase A draws one `draw_indexed` per mesh
  with Cook-Torrance PBR + one directional light (no IBL, no mipmaps).
- An optional depth-only shadow pass renders all instances into a single 1024x1024
  `Depth32Float` map before Phase A/B using `Renderer.set_shadow(r, light_vp, bias,
  strength)`. The forward and resolve shaders sample it with 3x3 PCF and scale the
  direct light term. Shadows are off until `set_shadow` is called.

## Phase B (compute culling + visibility buffer)

- `cull.wgsl` runs one invocation per instance, tests its world-space bounding sphere
  against the six frustum planes (`Frame.frustum`, built from `blood_math`), and writes
  one `DrawIndexedIndirect` block per instance (`instance_count` 0 or 1).
- The visibility pass uses `MultiDrawIndexedIndirect` into an `rg32uint` target:
  `(instance + 1, triangle id)` where triangles are de-indexed (3 unique vertices each).
- The resolve pass draws one fullscreen triangle and shades only pixels with a visible
  triangle, reconstructing perspective-correct barycentrics from the storage buffers.
- Device requires the `IndirectFirstInstance` adapter feature (used to select the
  instance per indirect command).

## ECS integration

`Scene.add_ecs(world, mesh, tint)` calls
`blood_ecs.World.for_each_entity_transform_bounds`: every entity with `Transform` +
`Bounds` becomes an instance. `Transform` (position, Euler XYZ rotation, scale) becomes
the model matrix; `Bounds` becomes the world-space culling sphere.

## Demo

```sh
# windowed: V toggles forward/visibility mode, Esc quits
BLOOD_CC=$HOME/was/wgpu-clang blood run blood_render_demo
# headless export (no DISPLAY needed)
BLOOD_CC=$HOME/was/wgpu-clang blood run blood_render_demo -- --headless --out /tmp/demo.png [--forward] [--glb path] [--angle deg]
```

## Skeletal animation

`blood_gltf` parses `JOINTS_0` / `WEIGHTS_0`, node hierarchies, skins and TRS
animation clips. `Scene.add_model` stores the rig and assigns joint-matrix ranges
to skinned instances; `Scene.update_animation(r, rig, anim, time)` samples the
clip and uploads the joint matrices. Vertex and resolve shaders run linear-blend
skinning with up to 4 influences per vertex. Because joint matrices carry the world
placement, `Scene.update_animation` also recomputes each skinned instance's culling
sphere from the joint matrices applied to the rest mesh AABB corners.

## Known limits

- Window creation supports X11/XCB only (same as `pkg/ui` Linux baseline).
- Skinning: 4 weights per vertex, LINEAR / STEP keys (CUBICSPLINE tangents ignored),
  skinned instances ignore `model`; culling spheres are rebuilt from joint matrices
  when `Scene.update_animation` runs.
- Shadows: one 1024x1024 orthographic cascade, fixed depth/normal bias, 3x3 PCF;
  no cascades or soft shadow filter.
- No mipmaps, no IBL, one directional light, no MSAA, single color target.
