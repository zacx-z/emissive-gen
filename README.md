# emissive-gen — Automated Emissive Texture Map Generator

A zero-touch CLI pipeline that takes an arbitrary 3D asset (`.fbx`, `.obj`, `.glb/.gltf`, `.blend`, …)
and produces a production-ready **emissive (glow) texture map** with a pure black baseline,
UV-seam-safe bleed and 16-bit / HDR export.

It is a hybrid of two engines (see [`docs/design.md`](docs/design.md)):

| Stage | Engine | What happens |
| --- | --- | --- |
| 1. Render rig | Blender (`bpy`) | Normalise asset → unit box, Smart-UV fallback, tight multi-view camera rig (6 axis + adaptive diagonals), unlit passes: albedo, depth (EXR), normals, object/material ID |
| 2. Graph synthesis | Python | Per-view ComfyUI API graph: img2img from the albedo view, depth ControlNet, optional normal ControlNet, IP-Adapter style reference, optional GroundingDINO+SAM |
| 3. Extraction | numpy/OpenCV | `D = max(0, gen − α·base)`, soft-knee black clamping (§5.3), SAM masking → per-view emissive images |
| 4. Bake | Blender (Cycles) | Camera reprojection with depth-buffer occlusion culling + angle-weighted multi-view blending, baked to the asset's UV map (`type='EMIT'`) |
| 5. Post | numpy/OpenCV | UV-island masking, gutter bleed (jump-flood dilation), 16-bit PNG + 32-bit EXR export, QA metrics & `result.json` |

```
+------------------+     render passes      +----------------------+
|  Blender (bpy)   | ---------------------> |  ComfyUI API server  |
| camera rig, bake | <--------------------- |  ControlNet, SAM,    |
|                  |   isolated emissive    |  diffusion sampling  |
+------------------+      views             +----------------------+
```

## Installation

```bash
# Python 3.10+ and Blender 4.2+ on your machine (or BLENDER_PATH=/path/to/blender)
pip install -e .                 # or: uv pip install -e .
emissive doctor                  # checks Blender, Python deps, ComfyUI, nodes & model files
```

Optional: run `python -m ComfyUI` locally (default `http://127.0.0.1:8188`) with an SDXL checkpoint, a
depth ControlNet and, optionally, IP-Adapter Plus (ComfyUI_IPAdapter_plus) and SAM/GroundingDINO models.
`emissive doctor --checkpoint ... --controlnet ...` validates that the files exist on the server.

## Quick start

```bash
emissive run assets/mech.glb --output-dir out/mech \
    --prompt "cyberpunk luminescent circuit panels, neon cyan LED conduits, glowing warning runes" \
    --style-ref styles/neon_cyber_reference.png \
    --texture-resolution 4096 --views 10
```

Outputs (`out/mech/output/`): `mech_emissive.png` (16-bit), `mech_emissive.exr` (32-bit linear),
`mech_emissive_preview.png`, and `result.json`:

```json
{
  "asset_id": "mech", "status": "success", "execution_time_seconds": 114.5,
  "outputs": {
    "emissive_map": ".../mech_emissive.png", "emissive_exr_hdr": ".../mech_emissive.exr",
    "metadata": {"dimensions": [4096, 4096], "bit_depth": 16, "channels": "RGB",
                 "non_zero_pixel_percentage": 14.8, "max_luminance_normalized": 1.0}
  },
  "qa": {"mech": {"black_fraction": 0.93, "seam_variance": 0.04, "warnings": []}}
}
```

Batch mode runs every design-§6.1 spec file in a directory: `emissive batch specs/ --work-root batch_out`.

### Stages can be run separately

```bash
emissive render  asset.glb --work-dir work --views auto --view-res 1024   # -> work/rig.json, work/views/*
emissive generate            --work-dir work --prompt "bioluminescent alien veins" --sam
emissive bake                --work-dir work --texture-resolution 4096
emissive post                --work-dir work --bleed 16 --normalize
```

`emissive graph --view front --validate` prints the exact ComfyUI graph and checks it against the server.

### Hosted Gemini models instead of ComfyUI ("Nano Banana")

If you don't want to run ComfyUI or download models, use Google's hosted image models with an API key:

```bash
export GEMINI_API_KEY=...            # or --gemini-api-key / --gemini-key-file .gemini_key (also read automatically from ./.gemini_key)
emissive doctor --backend gemini     # lists the image models your key can use
emissive run assets/mech.glb --backend gemini --gemini-model gemini-3.1-flash-image \
    --prompt "cyberpunk cyan circuitry" --density sparse --output-dir out/mech
```

Models seen on a typical key: `gemini-3-pro-image-preview` (Nano Banana Pro, best detail, ~2 min/view),
`gemini-3.1-flash-image` / `-preview` and `gemini-2.5-flash-image` (much faster, ~30-60 s/view).

Each view sends the unlit albedo + depth + normal passes (plus the `--style-ref` image, if any) to the
model with an instruction. Two modes:

* `--gemini-mode emissive` (default): the model paints **only the glowing elements on pure black** in the
  exact framing of the albedo view. No difference extraction is needed; the result is clamped, masked to the
  object silhouette and baked.
* `--gemini-mode repaint`: the model re-renders the object with glow added; the glow is then isolated by
  differencing against the albedo like the ComfyUI path.

Because hosted models have no ControlNet lock, the backend checks every returned image against the depth
silhouette (fraction of glow outside the object / silhouette IoU) and automatically retries once with a
stricter instruction quoting the measured drift (`--max-spill`, default 0.15; `--min-iou`, default 0.6).
After the first view, its emissive pass is sent as an extra reference image so the remaining views keep the
same palette and motifs (`--no-consistency` disables that). `--gemini-inputs color,depth` trims the
reference images for models that accept fewer inputs; `--gemini-image-size 2K|4K` requests higher output on
Nano Banana Pro.

Hosted models tend to be generous with glow: `--density sparse` produces the most selective, most
"emissive-like" maps (mostly black with targeted light); `moderate`/`dense` add circuitry over more of the
surface. The model also likes rim-lighting the silhouette edge, which after reprojection reads as glowing
edges on the mesh.

**Per-view planning** (`--no-view-plan` disables it): before generating a view, a cheap vision model
(`--gemini-planner-model`, default `gemini-3.5-flash-lite`) is asked what in *that view* should emit light
("glowing screen in the upper centre, backlit buttons on the shelf below"). Its answer goes into the image
prompt, and a view it calls `NONE` — a blank back panel, a plain underside — is skipped entirely (emissive
pass = black, no image call). The small model is noisy on borderline views, so each view is planned
`--gemini-plan-votes` times (default 5) and the majority wins; the calls are cheap (≈1¢ per asset).
This is what keeps hosted models from decorating plain surfaces, and it cuts most of the cost on assets with
only one or two interesting sides. If a view's glow still does not fit inside the silhouette after the
retry, the view is discarded instead of baking a clipped rim (`--gemini-drop-misaligned` is on by default).

**Cost.** Each call's `usageMetadata` is summed into `gen/generation.json` (`usage`,
`estimated_cost_usd` for models in `GEMINI_PRICING`) and `result.json` (`generation`). Typical 1K-view
prices on the paid tier are ≈ US$0.04–0.07 per generated view for Flash-image models and ≈ US$0.13 for
Nano Banana Pro, plus cents for the planning calls.

### GLB in, GLB out (`emissive glb`)

The one-shot form for asset → asset with the emissive map baked in; the standalone map is optional:

```bash
# GLB with the emissive map attached + the map saved next to it (8-bit sRGB PNG)
emissive glb asset.glb -o out/asset_emissive.glb --map-out out/asset_emissive.png

# 16-bit master PNG, or linear EXR
emissive glb asset.glb -o out/asset.glb --map-out out/asset_16.png --map-format png16
emissive glb asset.glb -o out/asset.glb --map-out out/asset.exr

# only the GLB, with a stronger emissive and the temp work dir kept
emissive glb asset.glb -o out/asset.glb --emission-strength 5 --keep-work
```

Options specific to `glb`: `-o/--output` (default `./<asset>_emissive.glb`), `--map-out PATH`,
`--map-format png8|png16|exr`, `--preview-out PATH`, `--emission-strength` (default 3.0), `--keep-work`
(default: intermediates live in a temp dir and are deleted). It accepts every generation/bake/post option
(`--backend`, `--gemini-model`, `--prompt`, `--view-res`, `--texture-resolution`, `--views`, ...) and any
3D input format Blender imports (`.glb/.gltf/.fbx/.obj/.blend`).

The other two ways to get a GLB are `emissive run ... --glb-output out/asset.glb` and, on existing
outputs, `emissive export-glb asset.glb --emissive map.png --output out.glb --strength 3` (without
`--emissive` it re-attaches the maps of the last run in `--work-dir`; `--object-maps maps.json` takes a
hand-written `{object: png}` mapping).

The source asset is imported and every material's Principled BSDF gets the emissive map wired into Emission
Color with `KHR_materials_emissive_strength`, and all textures are embedded so the GLB is self-contained.
The 16-bit pipeline PNG is down-converted to 8-bit sRGB for the glTF `emissiveTexture`.

**Multi-object assets.** The bake produces one map per mesh object (each object has its own UV
layout), so the GLB carries one embedded emissive texture per object, wired through a UV Map node for
the layer it was baked to. A material shared by several objects cannot carry two different glows, so it
is duplicated per object (`Hull` → `Hull_Pod_Hull`, `Hull_Pod_Fin`, ...); objects that share one map keep
sharing. `--map-out` / `--preview-out` then write one file per object, `<stem>_<object><ext>` (e.g.
`--map-out out/pod.png` → `out/pod_Pod_Hull.png`, ...), and the `--json` summary lists them under `maps` /
`previews` (`map` / `preview` stay the single path for one-object assets). Want a single texture instead?
Join the mesh into one object first (one UV layout → one map).

**External maps / keeping the source GLB intact (`--external-maps`).** The default GLB export is a
Blender round-trip: the asset is re-imported and re-exported, so nodes are renamed (`Mesh_0`),
vertices re-split and every texture embedded. If a downstream cooker keys off the *source* GLB (one
`.mesh` per node, material names, external texture URIs + `.meta` sidecars), that is the wrong tool.
`--external-maps` (on `glb`, `run --glb-output`, `export-glb`) edits only the source GLB's **JSON
chunk** — stdlib, no Blender — so the BIN chunk stays byte-for-byte identical and node names, meshes,
accessors and existing images are untouched. The map(s) are written as 8-bit PNG files to `--map-dir`
(default: next to the output GLB, e.g. a sibling `textures/` dir) and referenced with a URI relative
to the GLB (`../textures/<name>.png`); each mapped mesh gets `emissiveTexture` on its own material,
`emissiveFactor: [1,1,1]` and `KHR_materials_emissive_strength` (materials or meshes shared between
objects with different maps are duplicated as JSON entries, buffers still shared; objects without a
map are untouched). Options: `--map-dir DIR`, `--map-name TEMPLATE` (`{asset}`/`{object}`, default
`{asset}_emissive` or `{asset}_{object}_emissive` for multi-object assets), `--texcoord N` (force the
UV set; default inferred from the bake's UV layer name, else 0). `.glb` input only — other formats
still use the Blender export. Note this edits the JSON the way any glTF tool would; the pipeline
never writes to the input file, it writes a new GLB next to the maps.

```bash
# maps next to the GLB, existing external textures + node names kept, BIN chunk byte-identical
emissive glb asset.glb -o out/models/asset.glb --external-maps --map-dir out/textures

# maps in a sibling textures/ dir, referenced as ../textures/<asset>_<object>_emissive.png
emissive glb Prop_X.glb -o assets/models/Prop_X.glb --external-maps --map-dir assets/textures
```

### No GPU? Try the mock backend

`--backend mock` paints synthetic neon strokes on the albedo views instead of calling ComfyUI, so the
whole Blender/bake/post chain can be exercised offline:

```bash
emissive run examples/assets/test_pod.glb --backend mock --view-res 512 --texture-resolution 1024 --output-dir /tmp/pod
```

## Agent skill

`skills/emissive-glb/` is a drop-in agent skill (SKILL.md + a stdlib GLB verifier) that wraps the GLB→GLB
workflow: install, run `emissive glb NO_EMISSIVE.glb -o OUT.glb --map-out OUT.png`, verify, report cost/QA,
plus the prompt recipes and known limits. Install it for an agent with:

```bash
cp -R skills/emissive-glb ~/.pi/agent/skills/     # pi
cp -R skills/emissive-glb ~/.agents/skills/       # other agents
python3 skills/emissive-glb/scripts/check_glb_emissive.py out/asset_emissive.glb --expect-strength 3
```

## Key options

| Option | Default | Description |
| --- | --- | --- |
| `--views auto\|6\|10\|14` | `auto` | Axis views; `auto` adds diagonals until ray-cast surface coverage ≥ `--min-coverage` (only if they gain ≥ `--coverage-gain`, so enclosed geometry never triggers extra views) |
| `--projection ortho\|perspective` | `ortho` | Camera type of the rig |
| `--view-res` / `--gen-res` | 1024 | View render size / diffusion size |
| `--uv-mode keep\|smart\|force` | `smart` | Smart UV Project when UVs are missing (`force`: always); rig.json records the mode and the bake + GLB export re-create the same layout
| `--backend comfy\|gemini\|mock` | `comfy` | Generation backend (`gemini` = hosted Nano Banana models, needs `GEMINI_API_KEY`) |
| `--gemini-model`, `--gemini-mode emissive\|repaint`, `--gemini-inputs` | gemini-3-pro-image-preview, emissive, color,depth,normal | Gemini backend |
| `--no-view-plan`, `--gemini-planner-model` | plan on, gemini-3.5-flash-lite | Per-view "what emits light here" planning call (skips views with nothing to light) |
| `--max-spill`, `--min-iou`, `--no-consistency`, `--no-silhouette-mask` | 0.15, 0.6, consistency on, mask on | Framing check / retry, cross-view style reference |
| `--glb-output PATH`, `--emission-strength` | –, 3.0 | Also export a GLB with the emissive map(s) attached (one per mesh object) |
| `--external-maps`, `--map-dir`, `--map-name`, `--texcoord` | off, next to the GLB, `{asset}[_{object}]_emissive`, inferred | Reference the maps as external PNG files, editing only the source GLB's JSON chunk (BIN chunk, node names and existing images untouched; `.glb` input only) |
| `--comfy-url` | `http://127.0.0.1:8188` | ComfyUI API |
| `--checkpoint`, `--controlnet`, `--model-family sdxl\|flux` | SDXL defaults | Model files present on the server |
| `--controlnet-strength` | 0.85 | Depth ControlNet strength |
| `--secondary-controlnet` | – | Optional normal/lineart ControlNet using the normal pass |
| `--style-ref IMG` | – | IP-Adapter style reference |
| `--sam` | off | GroundingDINO + SAM mask of "glowing lights" (`--sam-prompt`, `--sam-threshold`) |
| `--denoise`, `--steps`, `--cfg`, `--seed` | 0.65, 25, 7.0, 42 | Sampler |
| `--clamp-mode knee\|hard`, `--tau-low`, `--tau-high` | knee, 0.05, 0.12 | Black-level clamping of the extracted glow |
| `--texture-resolution` | 2048 | Final map size (4096 for production) |
| `--gamma` | 2.0 | Grazing-angle weight exponent for multi-view blending |
| `--depth-epsilon` | 0.01 | Occlusion tolerance (fraction of the camera clip range) |
| `--bleed` | 16 px | UV gutter dilation |
| `--normalize`, `--png-encoding srgb\|linear`, `--formats png16,exr` | off, srgb, both | Export |
| `--seam-blend R` | 0 | Feather glowing UV seams (pull both sides toward their mean) when `seam_variance` is high |
| `--spec spec.json` | – | Load the design §6.1 input specification; flags override it |

Subcommands: `doctor`, `glb`, `run`, `render`, `generate`, `bake`, `post`, `export-glb`, `graph`, `batch`.

Environment: `BLENDER_PATH` (Blender executable), `COMFY_URL` (default ComfyUI URL), `GEMINI_API_KEY` (or `GOOGLE_API_KEY`). Requests to a
loopback ComfyUI bypass system HTTP proxies; set `EMISSIVE_TRUST_ENV=1` to force proxy use.

Run `emissive run --help` for the full list.

## How the bake works (Stage 4)

For every view *i* a shader node group projects the surface point into that camera's image using the
exact camera matrix/FOV recorded in `rig.json`. A fragment receives view *i*'s emissive colour with weight

```
W_i = visible_i · max(0, n · to_camera_i)^γ
visible_i = depth_fragment ≤ depth_buffer_i(u, v) + ε   (depth-buffer occlusion test; background pixels count as hidden)
color     = Σ W_i · emissive_i(u_i, v_i) / Σ W_i
```

Back faces and anything behind the visible surface from a camera get zero weight, so glow never bleeds
through walls or onto the reverse side of panels, and overlapping views blend smoothly by grazing angle.

## QA (design §7)

`result.json` reports per object: `black_fraction` (should be ≥ 70%), `non_zero_pixel_percentage`,
`faint_fraction` (haze below τ), `seam_variance` (mean relative luminance difference across UV seams that
carry glow) and `zero_coverage_fraction` (texels no camera can see). Thresholds are configurable and
violations appear in `warnings`.

## Project layout

```
src/emissive_gen/
  cli.py               argparse CLI (doctor / run / render / generate / bake / post / export-glb / graph / batch)
  config.py            PipelineConfig + §6.1 spec loading
  pipeline.py          orchestrator (stage sequencing, working-directory contracts, result.json)
  blender.py           locates Blender, runs the bpy scripts headless with streamed logs
  blender/render_rig.py   Stage 1 (bpy)      blender/bake_engine.py  Stage 4 (bpy)
  blender/_bl_common.py   shared bpy helpers  blender/make_test_asset.py  sample asset
  blender/export_glb.py   --glb-output: emissive map(s) onto the materials (per object, shared materials split), KHR_materials_emissive_strength
  glb_attach.py        --external-maps: JSON-chunk-only GLB edit (external image URIs, BIN chunk untouched; stdlib, no Blender)
  gemini.py            hosted Gemini ("Nano Banana") backend: requests, per-view planning, framing retry, cost
  comfy/client.py      ComfyUI REST + WebSocket client (upload, queue, progress, history, download)
  comfy/graph_builder.py  graph synthesis + validation against /object_info
  comfy/backends.py    ComfyBackend, MockBackend (offline)
  extract.py           Stage 3 maths      postprocess.py  Stage 5      imageio.py  PNG/EXR/numpy
```

## Development

```bash
uv venv .venv --python 3.13 && uv pip install --python .venv/bin/python -e .[dev]
.venv/bin/pytest -m "not blender"     # fast unit tests
.venv/bin/pytest                      # includes end-to-end tests (needs Blender)
```

The Blender-side scripts live in `src/emissive_gen/blender/` and can be run directly:
`blender --background --factory-startup --python src/emissive_gen/blender/render_rig.py -- --input x.glb --output-dir work`.

## Docker

`Dockerfile` builds a CUDA runtime image with Blender and the CLI (mount ComfyUI's model directory, or run
ComfyUI as a separate container and point `--comfy-url` at it).
