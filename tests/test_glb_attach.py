"""glb_attach: JSON-level emissive attach (stdlib, no Blender)."""
import json
import os
import struct

import pytest

from emissive_gen.glb_attach import (GlbError, attach_emissive, mesh_object_names, node_names, read_glb, relative_uri,
                                     uv_index_for, write_glb)

ACCESSOR = {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}


def _gltf():
    """Two objects sharing material m0 (A and B), C on m1, a mesh shared by two instanced nodes, and a
    primitive without material / UVs. Accessors point at one bufferView so the BIN chunk is non-trivial."""
    return {
        "asset": {"version": "2.0"},
        "scene": 0, "scenes": [{"nodes": [0, 1, 2, 3, 4]}],
        "nodes": [
            {"name": "A", "mesh": 0},
            {"name": "B", "mesh": 1},
            {"name": "C", "mesh": 2},
            {"name": "Inst1", "mesh": 3},
            {"name": "Inst2", "mesh": 3},
        ],
        "meshes": [
            {"name": "meshA", "primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "material": 0, "indices": 2},
                                          {"attributes": {"POSITION": 0}, "indices": 2}]},  # second prim: no material, no UVs
            {"name": "meshB", "primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "material": 0}]},
            {"name": "meshC", "primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1, "TEXCOORD_1": 3}, "material": 1}]},
            {"name": "meshInst", "primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "material": 2}]},
        ],
        "materials": [
            {"name": "m0", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0, "sampler": 0}}},
            {"name": "m1", "pbrMetallicRoughness": {"metallicFactor": 0.2}},
            {"name": "m2", "pbrMetallicRoughness": {}},
        ],
        "textures": [{"sampler": 0, "source": 0}],
        "samplers": [{"wrapS": 33071}],
        "images": [{"uri": "old.png"}, {"bufferView": 1, "mimeType": "image/png"}],
        "accessors": [ACCESSOR] * 6,
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36}, {"buffer": 0, "byteOffset": 36, "byteLength": 4}],
        "buffers": [{"byteLength": 40}],
    }


BIN = bytes(range(40))


def _write(path, gltf=None, binary=BIN):
    write_glb(str(path), gltf or _gltf(), binary)
    return str(path)


def test_read_write_round_trip_keeps_bin_bytes(tmp_path):
    p = _write(tmp_path / "a.glb")
    gltf, binary = read_glb(p)
    assert binary == BIN
    q = _write(tmp_path / "b.glb", gltf, binary)
    assert read_glb(q)[1] == BIN
    data = open(q, "rb").read()
    magic, version, length = struct.unpack("<III", data[:12])
    assert magic == 0x46546C67 and version == 2 and length == len(data) and len(data) % 4 == 0
    clen, ctype = struct.unpack("<II", data[12:20])
    assert clen % 4 == 0 and ctype == 0x4E4F534A
    assert json.loads(data[20:20 + clen]) == gltf


def test_read_glb_rejects_non_glb(tmp_path):
    p = tmp_path / "x.glb"
    p.write_bytes(b"not a glb at all........")
    with pytest.raises(GlbError):
        read_glb(str(p))


def test_relative_uri_is_forward_slashed_and_encoded(tmp_path):
    target = tmp_path / "textures" / "my map.png"
    assert relative_uri(str(target), str(tmp_path / "models")) == "../textures/my%20map.png"
    assert relative_uri(str(tmp_path / "models" / "m.png"), str(tmp_path / "models")) == "m.png"


def test_uv_index_follows_blender_importer_naming():
    assert uv_index_for("UVMap") == 0 and uv_index_for("UVMap.001") == 1 and uv_index_for("UVMap.012") == 12
    assert uv_index_for(None) is None and uv_index_for("MyUV") is None and uv_index_for("UVMap.abc") is None


def test_node_names_deduplicate_like_blender():
    gltf = {"nodes": [{"name": "X", "mesh": 0}, {"name": "X", "mesh": 0}, {"name": "X.001", "mesh": 0}, {"name": "Y"}]}
    assert node_names(gltf) == [(0, "X", 0), (1, "X.001", 0), (2, "X.001.001", 0), (3, "Y", None)]
    assert mesh_object_names(gltf) == ["X", "X.001", "X.001.001"]


def test_attach_splits_shared_material_and_adds_external_images():
    g0 = _gltf()
    maps = {"A": {"uri": "a.png", "uv_layer": "UVMap"}, "B": {"uri": "b.png", "uv_layer": "UVMap"},
            "C": {"uri": "c.png", "uv_layer": "UVMap.001"}, "Inst1": {"uri": "i1.png", "uv_layer": "UVMap"},
            "Inst2": {"uri": "i2.png", "uv_layer": "UVMap"}}
    g, rep = attach_emissive(g0, maps, strength=3.0)
    assert g0 == _gltf(), "input must not be modified"
    mats = {m["name"]: m for m in g["materials"]}
    # m0 was shared by A and B (different maps): duplicated per object, original kept for anyone else
    assert set(rep["split_materials"]) == {"m0", "m2"} and rep["split_materials"]["m0"] == ["m0_A", "m0_B"]
    assert g["meshes"][0]["primitives"][0]["material"] == g["materials"].index(mats["m0_A"])
    assert g["meshes"][1]["primitives"][0]["material"] == g["materials"].index(mats["m0_B"])
    # C is the only user of m1: wired in place, on TEXCOORD_1
    assert g["meshes"][2]["primitives"][0]["material"] == 1
    c_tex = next(i for i, t in enumerate(g["textures"]) if g["images"][t["source"]]["uri"] == "c.png")
    assert mats["m1"]["emissiveTexture"] == {"index": c_tex, "texCoord": 1}
    assert mats["m1"]["emissiveFactor"] == [1.0, 1.0, 1.0] and mats["m1"]["extensions"]["KHR_materials_emissive_strength"] == {"emissiveStrength": 3.0}
    # the instanced mesh (one mesh, two nodes) with different maps: one JSON copy per node, buffers shared
    assert rep["split_meshes"] == {"meshInst": ["meshInst_Inst1", "meshInst_Inst2"]}
    assert g["nodes"][3]["mesh"] == 4 and g["nodes"][4]["mesh"] == 5  # both nodes now point at their own copies
    assert g["meshes"][4]["primitives"][0]["material"] != g["meshes"][5]["primitives"][0]["material"]
    # A's second primitive has neither material nor UVs: skipped (reported), and it did not get a made-up material
    assert set(rep["skipped"]) == {"A"} and "no UV set" in rep["skipped"]["A"]
    assert "material" not in g["meshes"][0]["primitives"][1]
    # images / textures / samplers appended, existing images untouched
    assert [i["uri"] for i in g["images"][:1]] == ["old.png"] and g["images"][1] == {"bufferView": 1, "mimeType": "image/png"}
    assert sorted(i["uri"] for i in g["images"][2:]) == ["a.png", "b.png", "c.png", "i1.png", "i2.png"]
    assert all(i == {"uri": i["uri"], "mimeType": "image/png"} for i in g["images"][2:])
    assert rep["images"] == 5 and g["extensionsUsed"] == ["KHR_materials_emissive_strength"]
    # sampler: reuses the material's base-colour sampler when it has one, else one shared default
    a_tex = g["textures"][mats["m0_A"]["emissiveTexture"]["index"]]
    c_tex = g["textures"][mats["m1"]["emissiveTexture"]["index"]]
    assert a_tex["sampler"] == 0 and g["samplers"][c_tex["sampler"]] == {"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}
    assert len([s for s in g["samplers"] if s.get("magFilter") == 9729]) == 1
    assert set(rep["objects"]) == {"A", "B", "C", "Inst1", "Inst2"} and rep["missing"] == []
    assert rep["materials"] == sorted({"m0_A", "m0_B", "m1", "m2_Inst1", "m2_Inst2"})


def test_attach_primitive_without_material_gets_default_material_with_emissive():
    gltf = _gltf()
    gltf["meshes"][0]["primitives"][1] = {"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2}  # UVs but no material
    g, rep = attach_emissive(gltf, {"A": {"uri": "a.png", "uv_layer": "UVMap"}})
    m = g["materials"][g["meshes"][0]["primitives"][1]["material"]]
    assert m["name"] == "A_emissive" and m["pbrMetallicRoughness"] == {} and "emissiveTexture" in m  # glTF default material + glow


def test_attach_strength_one_omits_extension_and_forced_texcoord():
    g, _ = attach_emissive(_gltf(), {"C": {"uri": "c.png", "uv_layer": "UVMap"}}, strength=1.0)
    assert "extensions" not in g["materials"][1] and "extensionsUsed" not in g
    g, rep = attach_emissive(_gltf(), {"C": {"uri": "c.png", "uv_layer": "MyUV"}}, texcoord=1)
    assert g["materials"][1]["emissiveTexture"]["texCoord"] == 1  # forced
    with pytest.raises(GlbError, match="UV set"):
        attach_emissive(_gltf(), {"B": {"uri": "b.png"}}, texcoord=5)  # forced set missing on every primitive -> error


def test_attach_fails_when_nothing_can_be_attached():
    gltf = _gltf()
    for m in gltf["meshes"]:
        for p in m["primitives"]:
            p["attributes"] = {"POSITION": 0}
    with pytest.raises(GlbError, match="no mesh could receive"):
        attach_emissive(gltf, {"A": {"uri": "a.png", "uv_layer": "UVMap"}})
    g, rep = attach_emissive(_gltf(), {"A": {"uri": "a.png"}, "Nope": {"uri": "n.png"}})
    assert rep["missing"] == ["Nope"] and set(rep["objects"]) == {"A"}


def test_write_glb_round_trip_after_attach_keeps_bin(tmp_path):
    p = _write(tmp_path / "in.glb")
    gltf, binary = read_glb(p)
    g, _ = attach_emissive(gltf, {n: {"uri": f"{n}.png", "uv_layer": "UVMap"} for n in ("A", "B", "C")})
    q = tmp_path / "out.glb"
    size = write_glb(str(q), g, binary)
    g2, bin2 = read_glb(str(q))
    assert bin2 == BIN and g2 == g and size == os.path.getsize(q)
