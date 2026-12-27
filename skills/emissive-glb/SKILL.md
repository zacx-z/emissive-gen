---
name: emissive-glb
description: 'Generate an emissive (glow) texture map for a 3D model and deliver it as a self-contained GLB with the emissive map baked into the materials — input GLB in, GLB with emissive out, optionally plus the standalone map (8-bit PNG, 16-bit PNG or EXR). Uses headless Blender to render views and bake the UV texture, and a generative image backend (Gemini "Nano Banana" image models by default; ComfyUI or an offline mock also available). Use whenever an asset has no emissive map and needs screens/LEDs/signs/lights to glow, or when a GLB needs an emissive texture attached.'
---

# GLB → GLB with an emissive map

One command does the whole thing: render the asset from around it in Blender, ask an image model to
paint the emissive pass per view (only what should glow, on black), reproject and Cycles-bake the
views onto the asset's UVs with depth-buffer occlusion, clean/gutter-fill the map, then write the
map back onto the asset's materials and export a self-contained GLB.

The tool is the `emissive` CLI from the `texture-generation` repo. Everything below is verified on a
real prop (`Prop_ArcadeCabinet_01.glb`: 2048² map, 2 image calls, 3.6 min, ≈ US$0.20).

## Install (once per machine)

```bash
# the CLI (Python ≥3.10; Blender ≥4.2 must be installed — Blender 5.2 was used for the numbers here)
cd /path/to/texture-generation
uv venv .venv --python 3.13 && uv pip install -e .     # or: python3 -m pip install -e .
.venv/bin/emissive --version

# hosted image backend needs a Gemini API key
export GEMINI_API_KEY=...        # or GOOGLE_API_KEY, or --gemini-api-key, or a gitignored ./.gemini_key
.venv/bin/emissive doctor --backend gemini   # checks Blender/deps, key, and lists usable image models
```

No key / offline: `--backend mock --mock-direct` runs the whole chain with synthetic strokes (good for
smoke tests). `--backend comfy` uses a local ComfyUI + SDXL/ControlNet server instead.

## Run it

```bash
emissive glb INPUT.glb -o OUTPUT.glb [--map-out MAP] [options]
```

| Option | Default | Notes |
|---|---|---|
| `-o`, `--output OUT.glb` | `./<asset>_emissive.glb` | output GLB; all textures embedded, `KHR_materials_emissive_strength` on every material that got the map |
| `--map-out PATH` | none | also write the standalone map: `.png` → 8-bit sRGB, `.exr` → linear float. Multi-object assets: one file per mesh object, `<stem>_<object><ext>` |
| `--map-format png8\|png16\|exr` | from extension, else `png8` | `png16` = 16-bit sRGB master |
| `--preview-out PATH` | none | 8-bit sRGB copy of the map (one file per mesh object for multi-object assets) |
| `--emission-strength F` | `3.0` | glTF emissive strength (1 = plain map, 2–5 for visible glow in engine) |
| `--external-maps` (+ `--map-dir DIR`, `--map-name T`, `--texcoord N`) | off | Write the map(s) as external PNGs referenced from the GLB (`../textures/...`) instead of embedding them, editing only the source GLB's JSON chunk: BIN chunk byte-identical, node/material names and existing images untouched (no Blender round-trip). `.glb` input only |
| `--gemini-model ID` | `gemini-3-pro-image-preview` | **use `gemini-3.1-flash-image`** for normal work: ~5× faster, ~3× cheaper per view |
| `--gemini-mode emissive\|repaint` | `emissive` | `emissive` = model paints only the glow on black (best); `repaint` = re-render + difference |
| `--density sparse\|moderate\|dense` | `moderate` | authored lights (screens, signs, buttons) → `moderate`; want just a few accents → `sparse` |
| `--prompt TEXT` | – | describe the asset and the lights it should have |
| `--view-res N` | `1024` | render/generation view size (square) |
| `--texture-resolution N` | `2048` | final map size (`4096` for hero assets) |
| `--views auto\|6\|10\|14\|front,top,...` | `auto` | `auto` = 6 axis views, adds diagonals only if coverage is low |
| `--no-view-plan`, `--gemini-plan-votes N` | plan on, 5 | per-view planning vote: decides which views have anything to light, skips the rest (saves calls). `--no-view-plan` skips all planning calls (every view is generated) |
| `--keep-work`, `--work-dir DIR` | temp dir deleted | keep intermediates (`views/`, `gen/`, `bake/`, `result.json`, logs) |
| `--json` | off | print a JSON summary (glb, map/maps, strength, views, qa, usage; `objects` lists the mesh objects) |

Typical calls:

```bash
# plain asset, 2048², fast model, GLB + 16-bit master + 8-bit copy
emissive glb asset.glb -o out/asset_emissive.glb \
    --map-out out/asset_emissive.png --map-format png16 \
    --preview-out out/asset_emissive_8bit.png \
    --backend gemini --gemini-model gemini-3.1-flash-image \
    --prompt "sci-fi crate: recessed slot LEDs, small indicator lights, glowing seam trim" \
    --density moderate --view-res 1024 --texture-resolution 2048

# 4096² hero asset, highest-quality model (≈0.13 USD per generated view)
emissive glb hero.glb -o out/hero_emissive.glb --map-out out/hero.exr \
    --backend gemini --gemini-model gemini-3-pro-image-preview --gemini-image-size 2K \
    --view-res 1024 --texture-resolution 4096 --emission-strength 4 \
    --prompt "arcade cabinet: glowing CRT game screen with its game graphics, backlit marquee sign, backlit buttons and joystick, lit coin slots"

# offline smoke test (no key, synthetic glow)
emissive glb test.glb -o /tmp/t.glb --map-out /tmp/t.png --backend mock --mock-direct --view-res 256 --texture-resolution 512
```

Prompt tips: name the asset and list the concrete lights you expect ("CRT screen", "backlit marquee",
"indicator LEDs", "glowing vents", "headlights"). `--density sparse` gives the most selective
"mostly black" maps; do not add "rim light", "glow everywhere" or vague moods — hosted models will
then paint generic halo on every edge.

## Verify before reporting

```bash
# 1. the GLB really carries an emissive map with the intended strength
python3 <skill_dir>/scripts/check_glb_emissive.py out/asset_emissive.glb --expect-strength 3
#    -> "material 'Material_0': emissiveTexture -> image 0 (image/png, embedded 128x128); ... strength=3.0"
#       + one "mesh 'X': Material -> image N" line per mesh + "meshes covered=N/N" + "OK".
#    With --external-maps the images show as "external uri=../textures/... (file ok) 2048x2048" and the
#    check FAILS with "(MISSING at ...)" if the PNG is not where the URI points (the GLB was moved).

# 2. the map: file size / resolution / bit depth
python3 -c "import cv2;i=cv2.imread('out/asset_emissive.png',cv2.IMREAD_UNCHANGED);print(i.shape,i.dtype)"

# 3. QA numbers printed by the run and stored in <work_dir>/output/result.json under qa.<object>
#    black_fraction >= 0.70 (mostly black), seam_variance < 0.15, faint_fraction < 0.015
# 4. look at the result: --map-out / --preview-out PNG opens in any viewer; a quick self-lit render
#    of the output GLB in Blender (dark world + dim key light) shows the glow where it belongs.
```

Report back to the user: the output paths (GLB + map), map resolution/format, emissive strength,
number of image calls + wall time + rough cost, the QA numbers, and any warning the run printed.

## Cost & time (measured)

| Workload | Image calls | Wall time | Cost (approx) |
|---|---|---|---|
| 1 prop, 2048², `gemini-3.1-flash-image`, planar-ish (`Prop_ArcadeCabinet_01`) | 2 (front+top; back/sides/bottom skipped by planning) | 3–4 min | ≈ US$0.10–0.20 |
| same asset, 6 views all generated (`--no-view-plan`, includes framing retries) | 10–14 | 3–13 min | ≈ US$0.50–0.70 |
| `gemini-3-pro-image-preview` | per view | 1–2 min per view | ≈ US$0.13 per view |
| planning votes (`gemini-3.5-flash-lite`, 5 per view) | – | ~2 s per call | ≈ US$0.01 per asset |

Each generation's `usageMetadata` is summed into `generation.json` (`usage`, and
`estimated_cost_usd` for models listed in `GEMINI_PRICING` — currently 2.5 Flash Image and 3
Pro Image; 3.1 Flash Image is unpriced there but tokens are recorded). HTTP 402 means the key's
credits are depleted — stop and tell the user, do not retry in a loop.

## How it works (what to expect, what can go wrong)

1. **Render rig** — imports the asset (GLB/GLTF/FBX/OBJ/BLEND), normalises it to a unit box, keeps
   existing UVs (Smart-UV only if missing), renders 6 axis views (adaptive diagonals if coverage is
   low) as unlit albedo PNG + linear EXR depth + world normal. Assets without UVs are fine: rig.json
   records the UV mode and the bake and the GLB export re-create the identical layout.
2. **Per-view planning** — a small vision model (`gemini-3.5-flash-lite`) is asked what in *that view*
   emits light; each view is planned 5 times and majority wins. `NONE` (blank back panel, plain
   underside, side sheet) → the view is skipped = black pass, no image call. The list it returns is
   put in the image prompt.
3. **Generation** — image model gets albedo + depth + normal (+ the first generated view as a style
   reference) and returns glow-only on black at the exact view framing. The result is compared with
   the depth silhouette; spill > 15 % (`--max-spill`) triggers one retry quoting the drift, and a
   view that still does not fit is discarded rather than baked as a clipped rim.
4. **Bake** — every view projects onto the mesh UVs with depth-buffer occlusion and `(n·v)^γ`
   blending, baked with Cycles EMIT at `--texture-resolution`.
5. **Post** — UV-island mask, gutter dilation, final black clamp, QA metrics, 16-bit PNG (sRGB) +
   EXR (linear).
6. **GLB export** — imports the source asset, wires the map into each Principled BSDF's Emission
   Color with the requested strength, embeds all textures (8-bit sRGB PNG for the emissive), writes
   the GLB. Source textures keep their original bytes. A multi-object asset gets **one map per mesh
   object** (each object has its own UV layout): each object's materials receive its own map, and a
   material shared between objects is duplicated per object (`Hull` → `Hull_Pod_Hull`, `Hull_Pod_Fin`)
   so each keeps its own glow. One GLB, N embedded emissive textures — verify with the check script,
   which prints every mesh → material → image.
   With `--external-maps` this step is a JSON-chunk edit instead (no Blender): the maps are written
   as external PNGs (`--map-dir`) with URIs relative to the GLB, and the source's BIN chunk, node
   names, vertex split and existing images stay exactly as they were — use it when a downstream
   cooker depends on the source GLB (one `.mesh` per node, material names, texture `.meta` sidecars).

Known limits & remedies:

- **Multi-object assets** — one emissive texture per mesh object (the GLB grows by one 2048² PNG per
  object; 6 objects at 2048² ≈ 6 × ~1–4 MB). That is correct and self-contained; if the target engine
  wants a single texture, join the mesh into one object first (one UV layout → one map). With
  `--external-maps` the GLB stays tiny and the PNGs live in `--map-dir` — keep them at the relative
  path the URI encodes (the check script resolves them against the GLB's directory).
- **Downstream cooks keyed off the source GLB** — the default export is a Blender round-trip (nodes
  re-named `Mesh_0`, vertices re-split, all textures embedded). If the consumer needs the source GLB's
  node names / BIN chunk / external texture URIs (e.g. per-node `.mesh` files, material-name → guid
  pairing, a `.meta` sidecar per texture), use `--external-maps`: it edits only the JSON chunk and
  writes external PNGs. `.glb` input only; other formats still go through Blender.
- **Plain props with no real lights** → planning answers `NONE` everywhere and you get an all-black
  map. That is faithful ("nothing glows"). If the user wants a creative/invented glow, pass
  `--no-view-plan` and a concrete prompt; expect invented lights on blank surfaces.
- **Planner false positives** — a rear light-box housing once read as "illuminated marquee" and got a
  glow band on the back. Majority voting (5) fixed it on the test asset, but it is a small model:
  pass `--views front,top` (or `--views` listing real interesting sides) when you know the asset.
- **Seams / UV islands** — seam variance 0.13–0.20 is typical (per-view generation cannot be fully
  multi-view consistent). `--seam-blend 3` softens glowing seams.
- **Enclosed geometry** — 20–30 % of UV texels can be invisible from every camera; they stay black
  (`zero_coverage_fraction` warning is informational).
- **Token/credit cost** — planner votes dominate prompt tokens (~40 K for 6 views) but are priced at
  the lite tier; image calls dominate dollars.
- **GLB with external texture URIs** — keep the referenced files at their relative paths; the output
  GLB embeds them (the file grows, e.g. 0.4 MB → 7.5 MB with three 2048² JPEGs + the map).
- **Never overwrite the user's source asset**: write `-o` to a new path (or wherever the user asks).
  For game repos that cook assets (e.g. ShiningPie), ask before placing files inside `assets/`.
- Blender not found → `--blender /path/to/Blender` or `BLENDER_PATH`. `emissive doctor --backend gemini`
  reports Blender, Python deps (numpy, opencv, OpenEXR), key and available image models.

## Other entry points (same engine)

```bash
# full pipeline keeping every intermediate stage in an explicit work dir
emissive run asset.glb --backend gemini --gemini-model gemini-3.1-flash-image --prompt "..." \
    --view-res 1024 --texture-resolution 2048 --work-dir out/work --output-dir out --glb-output out/asset.glb
# re-attach the maps of a finished run to the asset (no generation); --object-maps FILE takes a hand-written {object: png} mapping
emissive export-glb asset.glb --output out/asset_emissive.glb --work-dir out/work --strength 3
emissive export-glb asset.glb --emissive out/asset_emissive.png -o out/asset_emissive.glb --strength 3   # one map for every material
# individual stages: render -> generate -> bake -> post (share --work-dir)
```

## Installing this skill for other agents

Copy this directory into the agent's skills folder (keeps the frontmatter `name`/`description`):

```bash
mkdir -p ~/.pi/agent/skills ~/.agents/skills
cp -R skills/emissive-glb ~/.pi/agent/skills/      # pi
cp -R skills/emissive-glb ~/.agents/skills/        # other agents reading ~/.agents/skills
```

The skill assumes the `emissive` CLI from this repo is installed (see **Install**); if `emissive` is
not on `PATH`, call the repo's venv directly (`<repo>/.venv/bin/emissive`).
