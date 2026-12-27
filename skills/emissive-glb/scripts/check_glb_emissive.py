#!/usr/bin/env python3
"""Check a GLB's emissive setup (stdlib only).

    python3 check_glb_emissive.py model.glb [--expect-strength 3]

Prints one block per material: whether it has an emissive texture, which image it resolves to
(embedded or external -- external files are looked up relative to the GLB -- and the pixel size for
PNGs), the emissiveFactor and KHR_materials_emissive_strength, plus which mesh nodes use it. Then one
line per mesh node so a multi-object asset (one emissive map per object) can be checked at a glance.
Exits 0 when every mesh primitive's material carries an emissive texture whose file is embedded or
present, and nothing is missing, 1 otherwise.
"""
import json
import os
import struct
import sys
from urllib.parse import unquote, urlparse

GLB_MAGIC = 0x46546C67
JSON_CHUNK = 0x4E4F534A
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def load_gltf(path):
    """(gltf dict, file size, binary chunk bytes)."""
    with open(path, "rb") as fh:
        data = fh.read()
    if len(data) < 12:
        raise SystemExit(f"{path}: too small to be a GLB")
    magic, version, length = struct.unpack("<III", data[:12])
    if magic != GLB_MAGIC:
        raise SystemExit(f"{path}: not a GLB (bad magic)")
    off = 12
    gltf, binary = None, b""
    while off < min(length, len(data)):
        clen, ctype = struct.unpack("<II", data[off:off + 8])
        chunk = data[off + 8:off + 8 + clen]
        if ctype == JSON_CHUNK:
            gltf = json.loads(chunk)
        elif ctype == 0x004E4942:  # BIN
            binary = chunk
        off += 8 + clen
    if gltf is None:
        raise SystemExit(f"{path}: no JSON chunk")
    return gltf, len(data), binary


def png_size(gltf, image, binary):
    """(width, height) of an embedded PNG image, or None."""
    if "bufferView" not in image or image.get("mimeType") != "image/png":
        return None
    views = gltf.get("bufferViews") or []
    if image["bufferView"] >= len(views):
        return None
    view = views[image["bufferView"]]
    start = view.get("byteOffset", 0)
    return _png_dims(binary[start:start + 24])


def _png_dims(head):
    if not head.startswith(PNG_MAGIC):
        return None
    w, h = struct.unpack(">II", head[16:24])
    return w, h


def external_image(path, image):
    """(resolved file path or None, dims or None) for an external image URI, relative to the GLB."""
    uri = image.get("uri", "")
    if urlparse(uri).scheme or not uri:
        return None, None  # http(s)/data: URIs are not checked
    target = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(path)), unquote(uri.split("#")[0])))
    if not os.path.isfile(target):
        return target, None
    try:
        with open(target, "rb") as fh:
            return target, _png_dims(fh.read(24))
    except OSError:
        return target, None


def main(argv):
    if len(argv) < 2:
        raise SystemExit(__doc__)
    path = argv[1]
    expect = None
    if "--expect-strength" in argv:
        expect = float(argv[argv.index("--expect-strength") + 1])
    j, size, binary = load_gltf(path)
    mats = j.get("materials") or []
    images = j.get("images") or []
    textures = j.get("textures") or []
    meshes = j.get("meshes") or []
    nodes = j.get("nodes") or []
    if not mats:
        print("NO MATERIALS")
        return 1
    users = {}  # material index -> [node names]
    for n in nodes:
        if "mesh" in n:
            for p in meshes[n["mesh"]].get("primitives", []):
                if "material" in p:
                    users.setdefault(p["material"], []).append(n.get("name", f"node{nodes.index(n)}"))
    ok = True
    emissive_images = set()
    for i, mat in enumerate(mats):
        name = mat.get("name", "<unnamed>")
        tex = mat.get("emissiveTexture")
        factor = mat.get("emissiveFactor", [1, 1, 1])
        strength = (((mat.get("extensions") or {}).get("KHR_materials_emissive_strength") or {}).get("emissiveStrength"))
        used_by = ", ".join(sorted(set(users.get(i, [])))) or "unused"
        if tex is None:
            print(f"material {name!r} (meshes: {used_by}): no emissiveTexture")
            continue  # not an error by itself: only meshes must be covered (see below)
        src = textures[tex["index"]].get("source") if tex["index"] < len(textures) else None
        img = images[src] if src is not None and src < len(images) else {}
        dims = None
        if "bufferView" in img:
            where = "embedded"
            dims = png_size(j, img, binary)
        elif img.get("uri"):
            target, dims = external_image(path, img)
            where = f"external uri={img['uri']}" + (" (file ok)" if dims else f" (MISSING{' at ' + target if target else ''})")
            if target and not dims and not urlparse(img["uri"]).scheme:
                ok = False
        else:
            where = "NO IMAGE DATA"
            ok = False
        if dims:
            where += f" {dims[0]}x{dims[1]}"
        emissive_images.add(src)
        print(f"material {name!r} (meshes: {used_by}): emissiveTexture -> image {src} ({img.get('mimeType', '?')}, {where}); "
              f"emissiveFactor={factor}; "
              + (f"strength={strength}" if strength is not None else "strength=1 (no KHR_materials_emissive_strength)"))
        if expect is not None and abs((strength if strength is not None else 1.0) - expect) > 1e-6:
            print(f"  ! expected strength {expect}")
            ok = False
    # every mesh primitive must resolve to a material with an emissive texture
    covered = 0
    mesh_nodes = [n for n in nodes if "mesh" in n]
    for n in mesh_nodes:
        name = n.get("name", "<unnamed>")
        per_prim = []
        for p in meshes[n["mesh"]].get("primitives", []):
            mi = p.get("material")
            tex = mats[mi].get("emissiveTexture") if mi is not None and mi < len(mats) else None
            if tex is None:
                ok = False
                per_prim.append("NO emissive material")
                continue
            src = textures[tex["index"]].get("source") if tex["index"] < len(textures) else None
            per_prim.append(f"{mats[mi].get('name', '?')} -> image {src}")
        covered += all("NO " not in s for s in per_prim)
        print(f"mesh {name!r}: {'; '.join(per_prim)}")
    ext = j.get("extensionsUsed") or []
    print(f"extensionsUsed={ext}; images={len(images)} ({len(emissive_images)} emissive); materials={len(mats)}; "
          f"meshes covered={covered}/{len(mesh_nodes)}; size={size / 1e6:.2f} MB")
    if not mesh_nodes:
        print("NO MESHES")
        return 1
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
