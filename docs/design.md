# Technical Design Document: Automated AI-Driven Emissive Texture Map Generation Pipeline

**Project Title:** Automated Emissive Texture Map Generator (Blender-ComfyUI Hybrid Pipeline)

**Document Version:** 1.0.0

**Target Architecture:** Python 3.10+ / Blender 4.x (`bpy`) / ComfyUI (Headless API)

**Status:** Approved / Design Phase

---

## 1. Executive Summary & Project Goals

### 1.1 Problem Statement

In 3D game development, visual effects, and CGI, creating emissive (glow) texture maps requires meticulous, manual painting in software like Substance Painter or Photoshop. Artists must paint masks along complex UV seams, panel lines, or geometries to indicate where LEDs, screens, cybernetic runes, thrusters, or sci-fi elements should emit light.

When applied to arbitrary 3D assets, pure AI texturing tools struggle because text-to-image diffusion models do not understand disjointed, non-contiguous UV island layouts. Conversely, purely procedural shaders lack the contextual, semantic understanding required to "know" where a glowing circuit, engine nozzle, or interface panel should logically reside.

### 1.2 Proposed Solution

A **Hybrid Automated Pipeline** combining:

1. **Blender (`bpy`)**: Functions as the 3D geometry engine, multi-view camera rig, and PBR texture projection/baking controller.
2. **ComfyUI (Programmatic API)**: Functions as the generative AI inference engine, using Depth/Normal ControlNets, SAM (Segment Anything), and diffusion models (Flux/SDXL) to hallucinate, contextualize, and isolate glowing emissive features.

```
+------------------+     Render Passes      +----------------------+
|  Blender (bpy)   | ---------------------> |  ComfyUI API Server  |
| Camera Rig & PBR |                        | ControlNet + SAM +   |
|     Baking       | <--------------------- | Generative Inpainting|
+------------------+     Isolated Views     +----------------------+

```

### 1.3 Key Objectives

* **Zero-Touch Automation**: Take an arbitrary input 3D mesh (`.fbx`, `.obj`, `.gltf`) with existing UVs and output a production-ready, zero-artifact emissive texture map.
* **Perfect UV Alignment**: Eliminate UV seam misalignment and texture stretching through multi-view camera reprojection and Cycles-based baking.
* **True Emissive Map Standards**: Ensure the non-emitting baseline is absolute black $(0, 0, 0)$, free of gray haze, noise, or diffuse bleed, with 16-bit color precision.
* **Contextual Stylization**: Support text prompting ("cyberpunk cyan circuitry", "bioluminescent alien veins") and style reference images (IP-Adapter).

---

## 2. Architecture & System Topology

### 2.1 High-Level Architecture Diagram

```mermaid
graph TD
    A[Input 3D Asset: FBX/OBJ/GLTF] --> B[Stage 1: Blender Asset Prep & Camera Rig]
    B --> B1[Normalize Scale & Center]
    B --> B2[Multi-View Camera Rig: 6-12 Views]
    B --> B3[Render Passes: Albedo, Depth, Normal, Cryptomatte/ID]
    
    B3 --> C[Stage 2: Python Orchestrator & Graph Generator]
    C --> C1[Generate ComfyUI API JSON Graph via ComfyScript]
    C --> C2[Post Payload to ComfyUI WebSockets/REST API]
    
    subgraph ComfyUI Inference Engine
        D[Stage 3: Generative AI Processing] --> D1[ControlNet Depth & Lineart conditioning]
        D1 --> D2[IP-Adapter Style Injection]
        D2 --> D3[Diffusion Inference: Glow Generation]
        D3 --> D4[SAM / Semantic Segmentation Filtering]
        D4 --> D5[Difference Masking: Glow Extraction]
        D5 --> D6[Absolute Black Clamping & Output]
    end
    
    C2 --> D
    D6 --> E[Stage 4: Blender Reprojection & Baking]
    E --> E1[Camera Projection Mapping]
    E --> E2[Cycles Emission Baking to Target UVs]
    E --> E3[Multi-View Occlusion Merging]
    E --> E4[UV Seam Margin Dilation & Bleed]
    
    E4 --> F[Output: 16-bit Emissive Texture Map]

```

### 2.2 Technology Stack

* **3D Core**: Blender 4.2+ running headless Python (`bpy`).
* **AI Inference Backend**: ComfyUI (running headless, orchestrated over WebSocket / HTTP REST).
* **Python Orchestrator**: Python 3.10+, `requests`, `websockets`, `numpy`, `opencv-python`, `Pillow`.
* **AI Models**:
* **Base Model**: SDXL / Flux.1 (or customized Finetuned LoRAs for sci-fi/hard-surface emission).
* **ControlNet**: ControlNet Depth, ControlNet Tile / Lineart.
* **Segmentation**: Segment Anything Model (SAM 2) or GroundingDINO (for zero-shot part isolation).
* **Style Conditioning**: IP-Adapter-Plus (for reference glow style transfer).



---

## 3. Detailed Pipeline Stages & Component Design

### Stage 1: Blender Asset Pre-Processing & Rendering

The input mesh is parsed to calculate dimensions, center of mass, and bounding volume. Blender sets up an orthographic or tightly bound perspective camera rig based on asset topology.

```
              [Top View]
                  ▲
                  │
[Left View] ◄── [Asset] ──► [Right View]
                  │
                  ▼
             [Bottom View]
      (plus Front, Back, and 45° Isometrics)

```

1. **Geometry Normalization**:
* Parse object bounds; center origin to $(0, 0, 0)$.
* Scale factor calculation to fit canonical unit bounding box.
* Verify UV map exists (Layer 0). Create fallback Smart UV Project if none exists.


2. **Camera Rig Generation**:
* 6 Standard Orthographic Views: Front $(0, -y, 0)$, Back $(0, y, 0)$, Left $(-x, 0, 0)$, Right $(x, 0, 0)$, Top $(0, 0, z)$, Bottom $(0, 0, -z)$.
* 4 Optional Isometric/Diagonal Views for intricate occluded areas (e.g., $(+x, +y, +z)$).


3. **Render Pass Isolation**:
* **Albedo / Base Color** (unlit, flat ambient illumination).
* **Normalized Depth Map** (Z-buffer, mapped 0-1).
* **Surface Normal Map** (tangent/world space).
* **Material/ID Mask (Cryptomatte)**: Isolates pre-existing emission sources, glass, screens, or specific materials.



---

### Stage 2: Programmatic ComfyUI Graph Synthesis

Rather than managing static `.json` files, the pipeline synthesizes a dynamic ComfyUI execution graph per asset using a Python graph builder.

* **Dynamic Graph Assembly**:
* Adjusts nodes depending on target asset type (e.g., hard-surface mech vs. organic fantasy creature).
* Binds specific reference prompts and style images via IP-Adapter.
* Chains view processing dynamically (batched or view-by-view iteration).



#### ComfyUI API Node Flow Architecture

```
[Load Image (Base)] ──┐
[Load Image (Depth)] ─┼─► [ControlNet Apply (Depth)] ──┐
[Load Image (Normal)] ┘                               │
                                                      ▼
[Text Prompt + IP-Adapter Style] ───────────────► [KSampler] ──► [VAE Decode] ──► [RGB Output]
                                                                                     │
[Segment Anything (SAM) Mask / Diff Masking] ◄───────────────────────────────────────┘
  │
  ▼
[Black-Level Clamping Node] ──► [Save Image (Pure Emissive)]

```

---

### Stage 3: AI-Driven Emissive Extraction & Masking

Raw diffusion outputs contain environmental diffuse lighting and shading. The system isolates *only* the emission component:

1. **Semantic Isolation (SAM + Text Prompting)**:
* Run Segment Anything (SAM) with prompt guidance (e.g., "glowing panels, LED strips, runes, light apertures, engine exhaust, glowing eyes").
* Extract a binary mask $M_{\text{glow}}$.


2. **Difference Extraction & Luma-Thresholding**:
* Compare generative output $I_{\text{gen}}$ with the unlit base render $I_{\text{base}}$.
* Compute difference: $D = \max(0, I_{\text{gen}} - I_{\text{base}} \times \alpha)$.
* Apply strict black-point clamping:

$$\text{Output}(x, y) = \begin{cases} D(x, y) & \text{if } \text{Luminance}(D(x, y)) > \tau \\ (0, 0, 0) & \text{otherwise} \end{cases}$$



where $\tau \approx 0.08$ (threshold to purge low-level noise and JPEG/compression artifacts).



---

### Stage 4: Blender Camera Reprojection & Texture Baking

Once isolated emissive 2D views are returned from ComfyUI, Blender projects them back onto the 3D surface and bakes them to the asset's UV map.

```
       [Camera View i]
             │ (Project From View)
             ▼
     [3D Surface Mesh]
             │ (Cycles Bake to Target UV Texture)
             ▼
      [UV Map Island] ──► [Occlusion Blending (Angle Weighted)]

```

1. **Projection Setup**:
* Create an emission shader material with a multi-texture projection node network.
* For each camera view $i$, project the emissive image onto the mesh using the camera's exact transform matrix and field of view.


2. **Occlusion Culling (Backface / Depth-Testing)**:
* Calculate dot product of camera view vector $\vec{V}_i$ and face normal $\vec{N}$: $\vec{V}_i \cdot \vec{N}$.
* Discard projections where $\vec{V}_i \cdot \vec{N} \ge 0$ (back-facing polygons).
* Use depth-buffer raycasting to discard geometry occluded from camera $i$.


3. **Baking & Blending**:
* Bake emission using Blender Cycles (`bpy.ops.object.bake(type='EMIT')`).
* Blend overlapping projections using grazing-angle weights:

$$W_i = \max(0, -\vec{V}_i \cdot \vec{N})^\gamma \quad (\gamma \approx 2.0)$$


* Normalize weights across all contributing views: $I_{\text{baked}} = \frac{\sum W_i I_i}{\sum W_i}$.



---

### Stage 5: Post-Processing & Map Validation

Baked UV textures contain seam gaps and potentially noisy UV island boundaries.

1. **UV Seam Margin Dilation (Bleed)**:
* Run a dilation / push-pull algorithm to expand non-black pixels into UV island gutters by 8–16 pixels. This prevents mipmap filtering from pulling black border pixels into glowing UV edges in game engines.


2. **High Dynamic Range / Bit-Depth Export**:
* Output as 16-bit PNG or 32-bit EXR to preserve high-luminance emissive gradients.



---

## 4. Software & API Specification

### 4.1 Python Orchestrator Core Structure

The orchestrator drives the end-to-end workflow, passing files and data between Blender and ComfyUI.

```python
# orchestrator.py
import json
import websocket
import requests
import uuid
import os
import subprocess

COMFY_URL = "http://127.0.0.1:8188"
WS_URL = "ws://127.0.0.1:8188/ws?clientId="

class EmissivePipelineOrchestrator:
    def __init__(self, asset_path: str, output_dir: str):
        self.asset_path = asset_path
        self.output_dir = output_dir
        self.client_id = str(uuid.uuid4())
        self.views = ["front", "back", "left", "right", "top", "bottom"]
        self.render_outputs = {}

    def run_blender_render(self):
        """Invoke headless Blender to generate multi-view renders & depth maps"""
        print("[1/5] Running Blender multi-view rendering...")
        cmd = [
            "blender", "--background", "--python", "blender_render_rig.py", "--",
            "--input", self.asset_path,
            "--output_dir", self.output_dir
        ]
        subprocess.run(cmd, check=True)
        
        # Collect generated image paths
        for view in self.views:
            self.render_outputs[view] = {
                "color": os.path.join(self.output_dir, f"{view}_color.png"),
                "depth": os.path.join(self.output_dir, f"{view}_depth.png"),
                "normal": os.path.join(self.output_dir, f"{view}_normal.png"),
            }

    def generate_comfy_graph(self, view_data: dict, prompt: str, style_ref: str = None) -> dict:
        """Programmatically generate ComfyUI API JSON payload"""
        from comfy_graph_builder import build_emissive_extraction_graph
        return build_emissive_extraction_graph(
            color_img=view_data["color"],
            depth_img=view_data["depth"],
            normal_img=view_data["normal"],
            prompt=prompt,
            style_ref=style_ref
        )

    def dispatch_to_comfy(self, graph_json: dict) -> str:
        """Post graph to ComfyUI and wait for WebSocket completion"""
        ws = websocket.WebSocket()
        ws.connect(f"{WS_URL}{self.client_id}")
        
        payload = {"prompt": graph_json, "client_id": self.client_id}
        response = requests.post(f"{COMFY_URL}/prompt", json=payload)
        prompt_id = response.json()["prompt_id"]
        
        while True:
            msg = json.loads(ws.recv())
            if msg["type"] == "status" and msg["data"]["status"]["exec_info"]["queue_remaining"] == 0:
                break
            if msg["type"] == "executed" and msg["data"]["prompt_id"] == prompt_id:
                output_filename = msg["data"]["output"]["images"][0]["filename"]
                ws.close()
                return output_filename

    def run_blender_bake(self, emissive_images: dict):
        """Invoke Blender to project images back onto UV layout and bake"""
        print("[4/5] Baking projections onto UV map...")
        manifest_path = os.path.join(self.output_dir, "bake_manifest.json")
        with open(manifest_path, "w") as f:
            json.dump(emissive_images, f)
            
        cmd = [
            "blender", "--background", "--python", "blender_bake_engine.py", "--",
            "--input", self.asset_path,
            "--manifest", manifest_path,
            "--output_dir", self.output_dir
        ]
        subprocess.run(cmd, check=True)

    def execute_pipeline(self, prompt: str, style_ref: str = None):
        self.run_blender_render()
        
        emissive_results = {}
        for view, paths in self.render_outputs.items():
            print(f"[2/5] Generating emissive for view: {view}")
            graph = self.generate_comfy_graph(paths, prompt, style_ref)
            output_img_name = self.dispatch_to_comfy(graph)
            
            # Fetch from ComfyUI output directory
            local_emissive_path = os.path.join(self.output_dir, f"emissive_{view}.png")
            img_res = requests.get(f"{COMFY_URL}/view?filename={output_img_name}")
            with open(local_emissive_path, "wb") as f:
                f.write(img_res.content)
            emissive_results[view] = local_emissive_path
            
        self.run_blender_bake(emissive_results)
        print("[5/5] Pipeline complete. Emissive map exported.")

```

---

### 4.2 ComfyUI Programmatic Graph Generator (Graph Builder Module)

Below is the programmatic construction using ComfyScript-inspired declarative style, generating standard ComfyUI API JSON.

```python
# comfy_graph_builder.py

def build_emissive_extraction_graph(color_img: str, depth_img: str, normal_img: str, prompt: str, style_ref: str = None) -> dict:
    graph = {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": { "ckpt_name": "SDXL_base.safetensors" }
        },
        "2": {
            "class_type": "LoadImage",
            "inputs": { "image": color_img }
        },
        "3": {
            "class_type": "LoadImage",
            "inputs": { "image": depth_img }
        },
        "4": {
            "class_type": "ControlNetLoader",
            "inputs": { "control_net_name": "controlnet-depth-sdxl.safetensors" }
        },
        "5": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": f"{prompt}, emitting glow, intense neon, glowing illuminated elements, pitch black unlit areas, 8k, photorealistic",
                "clip": ["1", 1]
            }
        },
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {
                "text": "daylight, sunlit, flat shading, washed out, diffuse lighting, gray, ambient light, noisy",
                "clip": ["1", 1]
            }
        },
        "7": {
            "class_type": "ControlNetApply",
            "inputs": {
                "conditioning": ["5", 0],
                "control_net": ["4", 0],
                "image": ["3", 0],
                "strength": 0.85
            }
        },
        "8": {
            "class_type": "VAEEncode",
            "inputs": {
                "pixels": ["2", 0],
                "vae": ["1", 2]
            }
        },
        "9": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "seed": 42,
                "steps": 25,
                "cfg": 7.0,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 0.65,
                "positive": ["7", 0],
                "negative": ["6", 0],
                "latent_image": ["8", 0]
            }
        },
        "10": {
            "class_type": "VAEDecode",
            "inputs": {
                "samples": ["9", 0],
                "vae": ["1", 2]
            }
        },
        # Difference Masking & Black Clamping Node Block
        "11": {
            "class_type": "ImageColorToMask",
            "inputs": {
                "image": ["10", 0],
                "color": [0, 0, 0],
                "threshold": 0.15
            }
        },
        "12": {
            "class_type": "MaskToImage",
            "inputs": {
                "mask": ["11", 0]
            }
        },
        "13": {
            "class_type": "ImageMultiply",
            "inputs": {
                "image_a": ["10", 0],
                "image_b": ["12", 0]
            }
        },
        "14": {
            "class_type": "SaveImage",
            "inputs": {
                "images": ["13", 0],
                "filename_prefix": "emissive_extracted_view"
            }
        }
    }
    
    # Inject IP-Adapter nodes if style reference exists
    if style_ref:
        graph["15"] = {
            "class_type": "LoadImage",
            "inputs": { "image": style_ref }
        }
        graph["16"] = {
            "class_type": "IPAdapterModelLoader",
            "inputs": { "ipadapter_file": "ip-adapter-plus_sdxl.safetensors" }
        }
        graph["17"] = {
            "class_type": "IPAdapterApply",
            "inputs": {
                "model": ["1", 0],
                "ipadapter": ["16", 0],
                "image": ["15", 0],
                "weight": 0.7,
                "weight_type": "linear"
            }
        }
        # Rewire KSampler to use IP-Adapter model
        graph["9"]["inputs"]["model"] = ["17", 0]
        
    return graph

```

---

## 5. Key Technical Challenges & Algorithmic Solutions

### 5.1 Challenge: Geometric Self-Occlusion During Back-Projection

**Problem**: When camera views are projected back onto the 3D model, camera-facing projections bleed through onto hidden, occluded surfaces behind them (e.g., projecting front emission through onto the back of a hollow structure).

**Solution**: Ray-Cast Occlusion Masking.
For every fragment baked to UV space:

1. Compute the world position $P$ of the fragment.
2. Cast a ray from camera position $C_i$ toward $P$.
3. If the ray hits any geometry before reaching $P$ within threshold $\epsilon$, set projection weight $W_i = 0$.

```
[Camera Position Ci] ───► (Obstruction Mesh) ──X──► [Target Surface Fragment P]
                              (Hit detected -> Weight = 0)

```

---

### 5.2 Challenge: UV Seam Aliasing & Mipmap Bleeding

**Problem**: When the game engine downscales textures (mipmapping), black gutter pixels bleed into emissive edges, causing dark borders along UV seams.

**Solution**: Jump Flood / Pull-Push Seam Dilation.
Apply multi-pass dilation to non-black $(> 0.01)$ pixels onto the texture's alpha-masked background:

```python
import cv2
import numpy as np

def dilate_emissive_map(image_path: str, margin_pixels: int = 16) -> np.ndarray:
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    # Create mask of non-black pixels
    gray = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 2, 255, cv2.THRESH_BINARY)
    
    # Inpaint/Dilate into black empty UV space
    dilated = cv2.inpaint(img[:, :, :3], 255 - mask, margin_pixels, cv2.INPAINT_TELEA)
    return dilated

```

---

### 5.3 Challenge: Emissive Baseline Leaking (False Glow)

**Problem**: Diffusion models leave faint background values, e.g., RGB $(12, 10, 15)$, which appear dark to human eyes but cause intense, flat glowing haze in rendering engines when emissive multiplier $> 10$.

**Solution**: Non-Linear Low-End Clamping with Soft Knee.
Instead of harsh step thresholding (which causes pixelated jagged edges), apply a smooth-knee curve:

$$\text{Intensity}_{\text{out}} = \max\left(0, \frac{\text{Intensity}_{\text{in}} - \tau_{\text{low}}}{\tau_{\text{high}} - \tau_{\text{low}}}\right)^p \cdot \text{Intensity}_{\text{in}}$$

where $\tau_{\text{low}} = 0.05$, $\tau_{\text{high}} = 0.12$, and $p = 1.2$.

---

## 6. API and Data Contracts

### 6.1 Input Specification

```json
{
  "asset_id": "asset_mech_042",
  "mesh_file": "/data/inputs/mech_042.fbx",
  "texture_resolution": 4096,
  "style_prompt": "cyberpunk luminescent circuit panels, neon cyan LED conduits, glowing warning runes, sci-fi engine glow",
  "negative_prompt": "diffuse lighting, sunlit, day, rusty iron, wood, biological",
  "style_reference_image": "/data/styles/neon_cyber_reference.png",
  "density_target": "moderate",
  "view_count": 6
}

```

### 6.2 Output Specification

```json
{
  "asset_id": "asset_mech_042",
  "status": "success",
  "execution_time_seconds": 114.5,
  "outputs": {
    "emissive_map": "/data/outputs/mech_042_emissive.png",
    "emissive_exr_hdr": "/data/outputs/mech_042_emissive.exr",
    "metadata": {
      "dimensions": [4096, 4096],
      "bit_depth": 16,
      "channels": "RGB",
      "non_zero_pixel_percentage": 14.8,
      "max_luminance_normalized": 1.0
    }
  }
}

```

---

## 7. QA, Edge Cases, and Validation Metrics

To ensure production quality, the pipeline runs automated unit validations on every generated map prior to ingestion:

| Potential Failure Mode | Root Cause | Automated Mitigation / Check |
| --- | --- | --- |
| **Glow Bleed on Empty UV Space** | Projections spilling outside UV island bounds. | Mask final map with asset's native UV island boundary mask (`UV_Island_Mask.png`). |
| **Low Contrast / Ambient Gray Glow** | Inadequate black clamping in diffusion output. | Check histogram: $P(\text{RGB} < 0.02) \ge 70\%$. Trigger reclamp if luma noise exceeds 1.5%. |
| **Visible Seam Misalignment** | Mismatch between camera projections at seam edges. | Compute color variance across UV island seam vertices; run blended edge feathering if variance $> 15\%$. |
| **Missing Glow on Occluded Cavities** | Complex internal geometries hidden from standard 6 orthographic views. | Adaptive angle generator: Add 4 diagonal camera viewpoints if mesh depth complexity exceeds threshold. |

---

## 8. Deployment, Scaling, & Infrastructure

### 8.1 Hardware Requirements

* **GPU**: NVIDIA RTX 4090, A100, or L40S (Minimum 16GB VRAM, 24GB+ recommended for 4K baking & SDXL/Flux generation).
* **CPU**: 16+ Cores (for Blender headless rendering, Cycles baking, and parallel multi-view post-processing).
* **System Memory**: 64GB RAM (Blender asset processing + high-res VRAM buffering).

### 8.2 Docker Infrastructure Layout

```dockerfile
# Dockerfile.pipeline
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

# Install Blender dependencies and Python
RUN apt-get update && apt-get install -y \
    blender \
    python3-pip \
    python3-opencv \
    libgl1-mesa-glx \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install pipeline dependencies
WORKDIR /workspace
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download AI models into local cache mount
ENV COMFYUI_MODEL_PATH=/workspace/models

COPY . .
ENTRYPOINT ["python3", "orchestrator.py"]

```

---

## 9. Implementation Roadmap

```
[Phase 1: Proof of Concept] ──────► [Phase 2: ComfyUI Orchestration] ──────► [Phase 3: Production Baking] ──────► [Phase 4: Full Automation]
• Blender camera rig                • Python graph builder API              • Cycles projection baking             • Batch pipeline CLI
• Baseline SDXL ControlNet          • Headless WebSockets worker            • Seam dilation & occlusion checks     • Dockerized CI/CD
  (2 weeks)                           (2 weeks)                               (2 weeks)                              (2 weeks)

```

1. **Milestone 1 (Week 1–2)**: Deliver Blender camera rig & render pass output script (`bpy`). Establish baseline manual ComfyUI test workflow.
2. **Milestone 2 (Week 3–4)**: Integrate Python orchestrator with ComfyUI API via WebSockets. Implement automated mask extraction and black clamping.
3. **Milestone 3 (Week 5–6)**: Build Blender camera back-projection and Cycles baking engine. Implement occlusion culling and seam margin dilation.
4. **Milestone 4 (Week 7–8)**: Edge-case hardening, batch CLI runner, Docker deployment, and integration testing with Unreal Engine 5 / Unity asset ingestion pipelines.