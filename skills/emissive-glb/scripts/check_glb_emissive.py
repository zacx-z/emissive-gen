#!/usr/bin/env python3
"""Check a GLB's emissive setup (stdlib only).

    python3 check_glb_emissive.py model.glb [--expect-strength 3]

Prints one block per material: whether it has an emissive texture, which image it resolves to
(embedded or external), the emissiveFactor and KHR_materials_emissive_strength. Exits 0 when
at least one material carries an emissive texture and nothing is missing, 1 otherwise.
"""
import json
import struct
import sys

GLB_MAGIC = 0x46546C67
JSON_CHUNK = 0x4E4F534A


def load_gltf(path):
    with open(path, "rb") as fh:
        data = fh.read()
    if len(data) < 12:
        raise SystemExit(f"{path}: too small to be a GLB")
    magic, version, length = struct.unpack("<III", data[:12])
    if magic != GLB_MAGIC:
        raise SystemExit(f"{path}: not a GLB (bad magic)")
    off = 12
    while off < min(length, len(data)):
        clen, ctype = struct.unpack("<II", data[off:off + 8])
        if ctype == JSON_CHUNK:
            return json.loads(data[off + 8:off + 8 + clen]), len(data)
        off += 8 + clen
    raise SystemExit(f"{path}: no JSON chunk")


def main(argv):
    if len(argv) < 2:
        raise SystemExit(__doc__)
    path = argv[1]
    expect = None
    if "--expect-strength" in argv:
        expect = float(argv[argv.index("--expect-strength") + 1])
    j, size = load_gltf(path)
    mats = j.get("materials") or []
    images = j.get("images") or []
    textures = j.get("textures") or []
    if not mats:
        print("NO MATERIALS")
        return 1
    ok = True
    for mat in mats:
        name = mat.get("name", "<unnamed>")
        tex = mat.get("emissiveTexture")
        factor = mat.get("emissiveFactor", [1, 1, 1])
        strength = (((mat.get("extensions") or {}).get("KHR_materials_emissive_strength") or {}).get("emissiveStrength"))
        if tex is None:
            print(f"material {name!r}: NO emissiveTexture")
            ok = False
            continue
        src = textures[tex["index"]].get("source") if tex["index"] < len(textures) else None
        img = images[src] if src is not None and src < len(images) else {}
        where = "embedded" if "bufferView" in img else f"external uri={img.get('uri')}"
        if "bufferView" not in img:
            ok = False
        print(f"material {name!r}: emissiveTexture -> image {src} ({img.get('mimeType', '?')}, {where}); "
              f"emissiveFactor={factor}; "
              + (f"strength={strength}" if strength is not None else "strength=1 (no KHR_materials_emissive_strength)"))
        if expect is not None and abs((strength if strength is not None else 1.0) - expect) > 1e-6:
            print(f"  ! expected strength {expect}")
            ok = False
    ext = j.get("extensionsUsed") or []
    print(f"extensionsUsed={ext}; images={len(images)}; materials={len(mats)}; size={size / 1e6:.2f} MB")
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
