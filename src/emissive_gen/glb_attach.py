"""Attach emissive maps to a GLB by editing its JSON chunk only (stdlib; no Blender).

The Blender export path (``blender/export_glb.py``) re-imports and re-exports the asset: nodes get
renamed (``Mesh_0`` / ``Material_0``), vertices are re-split and every texture is embedded. A
pipeline that cooks the *source* GLB (one ``.mesh`` per node, material-name -> guid pairing,
external texture URIs with a ``.meta`` sidecar each) needs the BIN chunk byte-identical and the
existing images untouched. This module appends to the JSON chunk instead::

    images[]     one entry per map with an external URI (relative to the GLB)
    textures[]   one per image (+ samplers[]: the material's base-colour sampler, else a default)
    materials[]  emissiveTexture / emissiveFactor / KHR_materials_emissive_strength on the
                 material of every mapped mesh. A material (or mesh) shared by objects with
                 *different* maps is duplicated -- JSON only; buffers stay shared by index.

``attach_emissive`` is pure (returns a modified deep copy); ``read_glb`` / ``write_glb`` keep the
BIN chunk byte-for-byte.
"""
from __future__ import annotations

import copy
import json
import os
import struct
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import quote

GLB_MAGIC = 0x46546C67
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942
# glTF sampler constants (what Blender's exporter writes by default)
LINEAR, LINEAR_MIPMAP_LINEAR, REPEAT = 9729, 9987, 10497
EMISSIVE_STRENGTH_EXT = "KHR_materials_emissive_strength"


class GlbError(ValueError):
    pass


# ----------------------------------------------------------------------------
# GLB container
# ----------------------------------------------------------------------------
def read_glb(path: str) -> Tuple[dict, Optional[bytes]]:
    """(gltf JSON, BIN chunk or None). The BIN chunk is returned exactly as stored."""
    with open(path, "rb") as fh:
        data = fh.read()
    if len(data) < 12 or struct.unpack("<I", data[:4])[0] != GLB_MAGIC:
        raise GlbError(f"{path}: not a GLB (bad magic)")
    off, gltf, binary = 12, None, None
    while off + 8 <= len(data):
        clen, ctype = struct.unpack("<II", data[off:off + 8])
        chunk = data[off + 8:off + 8 + clen]
        if ctype == CHUNK_JSON:
            gltf = json.loads(chunk.decode("utf-8"))
        elif ctype == CHUNK_BIN:
            binary = chunk
        off += 8 + clen
    if gltf is None:
        raise GlbError(f"{path}: no JSON chunk")
    return gltf, binary


def write_glb(path: str, gltf: dict, binary: Optional[bytes]) -> int:
    """Write a GLB (JSON chunk space-padded to 4 bytes, BIN chunk as given). Returns the file size."""
    js = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    js += b" " * (-len(js) % 4)
    chunks = [(CHUNK_JSON, js)] + ([(CHUNK_BIN, binary)] if binary is not None else [])
    total = 12 + sum(8 + len(c) for _, c in chunks)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", GLB_MAGIC, 2, total))
        for ctype, chunk in chunks:
            fh.write(struct.pack("<II", len(chunk), ctype))
            fh.write(chunk)
    return total


def relative_uri(target: str, base_dir: str) -> str:
    """glTF image URI for ``target`` relative to the GLB's directory (forward slashes, percent-encoded)."""
    rel = os.path.relpath(os.path.abspath(target), os.path.abspath(base_dir))
    return quote(rel.replace(os.sep, "/"), safe="/")


# ----------------------------------------------------------------------------
# glTF structure helpers
# ----------------------------------------------------------------------------
def node_names(gltf: dict) -> List[Tuple[int, str, Optional[int]]]:
    """``[(node index, Blender-style unique name, mesh index or None)]`` for every node, in file order.

    Blender de-duplicates names on import (a second ``X`` becomes ``X.001``) and the pipeline's object
    names are Blender's, so the same rule maps them back to nodes.
    """
    seen: Set[str] = set()
    out = []
    for i, n in enumerate(gltf.get("nodes") or []):
        base = n.get("name") or ""
        name, k = base, 0
        while name in seen:
            k += 1
            name = f"{base}.{k:03d}"
        seen.add(name)
        out.append((i, name, n.get("mesh")))
    return out


def mesh_object_names(gltf: dict) -> List[str]:
    return [name for _, name, mesh in node_names(gltf) if mesh is not None]


def uv_index_for(uv_layer: Optional[str]) -> Optional[int]:
    """Blender's glTF importer names UV sets ``UVMap``, ``UVMap.001``, ``UVMap.002`` ... in TEXCOORD order."""
    if uv_layer == "UVMap":
        return 0
    if isinstance(uv_layer, str) and uv_layer.startswith("UVMap."):
        try:
            return int(uv_layer[6:])
        except ValueError:
            return None
    return None


def _texcoord(prim: dict, uv_layer: Optional[str], forced: Optional[int]) -> Optional[int]:
    """TEXCOORD index the map was baked to, or None when the primitive has no usable UV set."""
    attrs = prim.get("attributes") or {}
    if forced is not None:
        return forced if f"TEXCOORD_{forced}" in attrs else None
    want = uv_index_for(uv_layer)
    if want is not None and f"TEXCOORD_{want}" in attrs:
        return want
    return 0 if "TEXCOORD_0" in attrs else None


def _name(list_: list, index: int, fallback: str) -> str:
    return list_[index].get("name") or f"{fallback}_{index}"


# ----------------------------------------------------------------------------
# Attach
# ----------------------------------------------------------------------------
def attach_emissive(gltf: dict, maps: Dict[str, Dict[str, Any]], strength: float = 3.0,
                    texcoord: Optional[int] = None) -> Tuple[dict, dict]:
    """Return ``(new glTF, report)`` with each mapped object's emissive image wired into its materials.

    ``maps`` is ``{object name: {"uri": str, "uv_layer": Optional[str]}}`` (object names are nodes).
    The input is not modified. Every primitive of a mapped node's mesh gets ``emissiveTexture`` on
    the UV set ``uv_layer`` resolves to (``texcoord`` forces it; 0 when it cannot be resolved); a
    primitive without any UV set is skipped and reported. Nodes sharing a mesh, or materials shared
    with other objects, are duplicated (JSON only) when their maps differ, so untouched objects keep
    their materials exactly. Materials without a Principled base get a new default material
    (``pbrMetallicRoughness: {}`` = the glTF default material) carrying only the emissive.
    """
    g = copy.deepcopy(gltf)
    for key in ("materials", "meshes", "nodes", "images", "textures", "samplers"):
        g.setdefault(key, [])
    nodes = node_names(g)
    key = {name: maps[name]["uri"] for _, name, mesh in nodes if mesh is not None and name in maps}
    missing = sorted(set(maps) - {name for name in key})
    # materials / meshes used by objects with *different* maps cannot carry both glows: split per object
    mat_keys: Dict[int, Set[Any]] = {}
    mesh_keys: Dict[int, Set[Any]] = {}
    for _, name, mesh in nodes:
        if mesh is None or mesh >= len(g["meshes"]):
            continue
        k = key.get(name)
        mesh_keys.setdefault(mesh, set()).add(k)
        for p in g["meshes"][mesh].get("primitives", []):
            if p.get("material") is not None:
                mat_keys.setdefault(p["material"], set()).add(k)
    conflict_mats = {m for m, ks in mat_keys.items() if len(ks) > 1}
    conflict_meshes = {m for m, ks in mesh_keys.items() if len(ks) > 1}

    image_idx: Dict[str, int] = {}
    texture_idx: Dict[Tuple[int, Optional[int]], int] = {}
    default_sampler: Optional[int] = None

    def texture_for(uri: str, sampler: Optional[int]) -> int:
        nonlocal default_sampler
        if uri not in image_idx:
            image_idx[uri] = len(g["images"])
            g["images"].append({"uri": uri, "mimeType": "image/png"})
        tk = (image_idx[uri], sampler)
        if tk not in texture_idx:
            if sampler is None:
                if default_sampler is None:
                    default_sampler = len(g["samplers"])
                    g["samplers"].append({"magFilter": LINEAR, "minFilter": LINEAR_MIPMAP_LINEAR, "wrapS": REPEAT, "wrapT": REPEAT})
                sampler = default_sampler
            texture_idx[tk] = len(g["textures"])
            g["textures"].append({"sampler": sampler, "source": image_idx[uri]})
        return texture_idx[tk]

    report: Dict[str, Any] = {"objects": {}, "split_materials": {}, "split_meshes": {}, "skipped": {}}
    mat_copies: Dict[Tuple[int, str], int] = {}
    mesh_copies: Dict[Tuple[int, str], int] = {}
    for ni, name, mesh in nodes:
        if mesh is None or mesh >= len(g["meshes"]) or name not in maps:
            continue
        entry = maps[name]
        if mesh in conflict_meshes:
            mk = (mesh, name)
            if mk not in mesh_copies:
                src = g["meshes"][mesh]
                cp = copy.deepcopy(src)
                cp["name"] = f"{_name(g['meshes'], mesh, 'mesh')}_{name}"
                mesh_copies[mk] = len(g["meshes"])
                g["meshes"].append(cp)
                report["split_meshes"].setdefault(_name(g["meshes"], mesh, "mesh"), []).append(cp["name"])
            g["nodes"][ni]["mesh"] = mesh = mesh_copies[mk]
        touched, default_mat = [], None
        for prim in g["meshes"][mesh].get("primitives", []):
            uv = _texcoord(prim, entry.get("uv_layer"), texcoord)
            if uv is None:
                report["skipped"][name] = "primitive has no UV set the map can use (the embedded export can generate UVs)"
                continue
            mi = prim.get("material")
            if mi is None:
                if default_mat is None:
                    default_mat = len(g["materials"])
                    g["materials"].append({"name": f"{name}_emissive", "pbrMetallicRoughness": {}})
                mi = default_mat
            elif mi in conflict_mats:
                mk = (mi, name)
                if mk not in mat_copies:
                    src = g["materials"][mi]
                    cp = copy.deepcopy(src)
                    cp["name"] = f"{_name(g['materials'], mi, 'material')}_{name}"[:63]
                    mat_copies[mk] = len(g["materials"])
                    g["materials"].append(cp)
                    report["split_materials"].setdefault(_name(g["materials"], mi, "material"), []).append(cp["name"])
                mi = mat_copies[mk]
            prim["material"] = mi
            mat = g["materials"][mi]
            base = (mat.get("pbrMetallicRoughness") or {}).get("baseColorTexture") or {}
            tex = texture_for(entry["uri"], base.get("sampler"))
            mat["emissiveTexture"] = {"index": tex, "texCoord": uv} if uv else {"index": tex}
            mat["emissiveFactor"] = [1.0, 1.0, 1.0]
            if strength != 1.0:
                mat.setdefault("extensions", {})[EMISSIVE_STRENGTH_EXT] = {"emissiveStrength": strength}
                used = g.setdefault("extensionsUsed", [])
                if EMISSIVE_STRENGTH_EXT not in used:
                    used.append(EMISSIVE_STRENGTH_EXT)
            touched.append(mat.get("name"))
        if touched:
            report["objects"][name] = {"image": entry["uri"], "uv_layer": entry.get("uv_layer"), "materials": touched}
    if not report["objects"]:
        raise GlbError("no mesh could receive an emissive map" + (" (" + "; ".join(f"{n}: {r}" for n, r in report["skipped"].items()) + ")" if report["skipped"] else "")
                       + (f"; objects not in the GLB: {missing}" if missing and not report["skipped"] else ""))
    report["images"] = len(image_idx)
    report["materials"] = sorted({m for o in report["objects"].values() for m in o["materials"]})
    report["missing"] = missing
    report["emissive"] = None
    return g, report
