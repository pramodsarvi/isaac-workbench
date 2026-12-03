"""Fetch YCB household objects (CC BY 4.0, ycbbenchmarks.com) and build assets/objects/: USD meshes + catalog.json.

No Isaac Sim needed (numpy + Pillow): it writes plain .usda text, so it runs on any machine. The output is committed,
so the GPU box does not have to download anything.

  python tools/fetch_objects.py                  # download what is missing, rebuild USD + catalog
  python tools/fetch_objects.py --cache /tmp/ycb # reuse already downloaded *_google_16k.tgz files

Per object: the scanned mesh (YCB google_16k, metres, scanned upright) is moved into the object frame used by
src/roarm/objects.py: origin at the bounding-box centre, z up, x along the longest horizontal axis. Textures are
downscaled to TEX px (cameras record 256 px). Collision is authored by scene.py from `collision` below.
"""
import argparse
import io
import json
import os
import tarfile
import urllib.request

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "assets/objects")
URL = "http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/data/google/{}_google_16k.tgz"
TEX = 512

# name -> YCB id, the words people use for it, groups of things a policy could confuse it with, mass (kg, YCB paper).
# Chosen because they fit the claw (narrowest side <= 5.5 cm) and are rigid. Too wide: apple, orange, peach, pear, tennis
# ball, mug, cans. Measured and dropped (wider than the claw): racquetball 5.6 cm, small cup 5.7 cm, padlock 6.2 cm.
# Too long for the tray: screwdriver (21 cm). Width is measured on the slice between the jaws (JAW_SLICE), so a curved
# banana (hull 7.3 cm wide) counts as its 3.7 cm cross-section.
OBJECTS = [
    dict(name="banana", ycb="011_banana", aliases=["banana", "yellow banana"], groups=["yellow", "fruit"], mass=0.066,
         collision="convexDecomposition"),
    dict(name="strawberry", ycb="012_strawberry", aliases=["strawberry"], groups=["red", "fruit"], mass=0.018),
    dict(name="lemon", ycb="014_lemon", aliases=["lemon"], groups=["yellow", "fruit", "round"], mass=0.029),
    dict(name="plum", ycb="018_plum", aliases=["plum"], groups=["red", "fruit", "round"], mass=0.025, round=True),
    dict(name="marker", ycb="040_large_marker", aliases=["marker", "black marker", "pen"], groups=["stick"], mass=0.016),
    dict(name="golf ball", ycb="058_golf_ball", aliases=["golf ball", "white ball"], groups=["ball", "round", "white"],
         mass=0.046, round=True),
    dict(name="foam brick", ycb="061_foam_brick", aliases=["foam brick", "red brick"], groups=["red", "block"],
         mass=0.028),
    dict(name="dice", ycb="062_dice", aliases=["dice", "die"], groups=["block", "white"], mass=0.0052),
]
CUBE = 0.035
RGB = {"red": (0.85, 0.08, 0.06), "green": (0.1, 0.7, 0.15), "blue": (0.08, 0.2, 0.9), "yellow": (0.95, 0.8, 0.05),
       "orange": (0.95, 0.4, 0.03), "purple": (0.45, 0.1, 0.6)}
# procedural primitives (UsdGeom shapes in scene.py): more names and attribute clashes at no asset cost
PRIMS = ([dict(name=f"{c} cube", kind="cube", size=CUBE, rgb=RGB[c], aliases=[f"{c} cube", f"{c} block"],
               groups=[c, "block"], mass=0.02) for c in ("red", "green", "blue", "yellow")]
         + [dict(name="orange ball", kind="sphere", size=0.04, rgb=RGB["orange"], aliases=["orange ball"],
                 groups=["ball", "round", "orange"], mass=0.03, round=True),
            dict(name="green can", kind="cylinder", size=0.036, height=0.065, rgb=RGB["green"],
                 aliases=["green can", "green cylinder"], groups=["green", "can"], mass=0.03, round=True),
            dict(name="purple can", kind="cylinder", size=0.036, height=0.065, rgb=RGB["purple"],
                 aliases=["purple can", "purple cylinder"], groups=["purple", "red", "can"], mass=0.03, round=True)])
JAW_SLICE = 0.02   # the claw's fingers touch the object within +-2 cm of the grasp point along the arm
# never a target in training data, only a distractor: tests whether the policy grounds a name it was not taught to pick
HELDOUT_TARGETS = ["plum", "dice"]


def fetch(ycb, cache):
    path = os.path.join(cache, f"{ycb}.tgz")
    if not os.path.exists(path):
        print(f"  downloading {ycb} ...", flush=True)
        with urllib.request.urlopen(URL.format(ycb), timeout=600) as r, open(path + ".part", "wb") as f:
            f.write(r.read())
        os.replace(path + ".part", path)
    out = {}
    with tarfile.open(path) as t:
        for m in t.getmembers():
            base = os.path.basename(m.name)
            if "/google_16k/" in m.name and base in ("textured.obj", "texture_map.png"):
                out[base] = t.extractfile(m).read()
    return out


def parse_obj(text):
    """-> points[V,3], uvs[T,2], faces [(v idx[3], vt idx[3])] (triangles; YCB google_16k is all triangles)."""
    v, vt, fv, ft = [], [], [], []
    for line in text.splitlines():
        if line.startswith("v "):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("vt "):
            vt.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("f "):
            corners = [c.split("/") for c in line.split()[1:]]
            for i in range(1, len(corners) - 1):      # fan-triangulate
                tri = (corners[0], corners[i], corners[i + 1])
                fv.append([int(c[0]) - 1 for c in tri])
                ft.append([int(c[1]) - 1 if len(c) > 1 and c[1] else 0 for c in tri])
    return np.array(v), np.array(vt) if vt else np.zeros((1, 2)), np.array(fv), np.array(ft)


def object_frame(points):
    """Rotation about z (long horizontal axis -> x) and the bounding-box centre after it."""
    xy = points[:, :2] - points[:, :2].mean(0)
    w, vec = np.linalg.eigh(np.cov(xy.T))
    ax = vec[:, np.argmax(w)]
    yaw = -np.arctan2(ax[1], ax[0])
    R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    p = points @ R.T
    centre = 0.5 * (p.max(0) + p.min(0))
    return R, centre


def support_points(p, n=200):
    """Hull points: the extreme vertex along n directions spread over the sphere (Fibonacci), de-duplicated."""
    i = np.arange(n) + 0.5
    phi, th = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** 0.5) * i
    dirs = np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]
    idx = np.unique(np.argmax(p @ dirs.T, axis=0))
    return p[idx]


def fmt(a, f="{:.5f}"):
    return ", ".join("(" + ", ".join(f.format(x) for x in row) + ")" for row in a)


def write_usda(path, points, uvs, fv, ft, texture):
    """Textured mesh, object frame, Z up, metres. Material: UsdPreviewSurface reading the texture over primvars:st."""
    st = uvs[ft.reshape(-1)]
    usda = f'''#usda 1.0
(
    defaultPrim = "obj"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "obj" (
    kind = "component"
)
{{
    def Mesh "mesh" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        uniform bool doubleSided = 0
        int[] faceVertexCounts = [{", ".join(["3"] * len(fv))}]
        int[] faceVertexIndices = [{", ".join(str(i) for i in fv.reshape(-1))}]
        rel material:binding = </obj/Looks/mat>
        point3f[] points = [{fmt(points)}]
        texCoord2f[] primvars:st = [{fmt(st, "{:.4f}")}] (
            interpolation = "faceVarying"
        )
        uniform token subdivisionScheme = "none"
    }}

    def Scope "Looks"
    {{
        def Material "mat"
        {{
            token outputs:surface.connect = </obj/Looks/mat/pbr.outputs:surface>

            def Shader "pbr"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </obj/Looks/mat/tex.outputs:rgb>
                float inputs:roughness = 0.7
                token outputs:surface
            }}

            def Shader "tex"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @./{texture}@
                float2 inputs:st.connect = </obj/Looks/mat/uv.outputs:result>
                token inputs:wrapS = "repeat"
                token inputs:wrapT = "repeat"
                float3 outputs:rgb
            }}

            def Shader "uv"
            {{
                uniform token info:id = "UsdPrimvarReader_float2"
                string inputs:varname = "st"
                float2 outputs:result
            }}
        }}
    }}
}}
'''
    with open(path, "w") as f:
        f.write(usda)


def prim_entry(c):
    """Hull points for the primitives: cube corners, sphere / cylinder surface samples."""
    r = c["size"] / 2
    if c["kind"] == "cube":
        p = np.array([[x, y, z] for x in (-r, r) for y in (-r, r) for z in (-r, r)])
    elif c["kind"] == "sphere":
        i = np.arange(150) + 0.5
        phi, th = np.arccos(1 - 2 * i / 150), np.pi * (1 + 5 ** 0.5) * i
        p = r * np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]
    else:
        a = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        ring = np.c_[r * np.cos(a), r * np.sin(a)]
        p = np.vstack([np.c_[ring, np.full(32, z)] for z in np.linspace(-c["height"] / 2, c["height"] / 2, 5)])
    ext = p.max(0) - p.min(0)
    return dict(c, extent=ext.round(4).tolist(), support=p.round(5).tolist(), fits_claw=True)


def slice_width(p):
    """Width across the jaws (object y) of the slice the fingers touch when the long axis (x) points along the arm."""
    s = p[np.abs(p[:, 0] - 0.5 * (p[:, 0].max() + p[:, 0].min())) < JAW_SLICE]
    return float(s[:, 1].max() - s[:, 1].min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(ROOT, "data/ycb_cache"), help="where the .tgz downloads are kept")
    args = ap.parse_args()
    os.makedirs(args.cache, exist_ok=True)
    entries = []
    for o in OBJECTS:
        files = fetch(o["ycb"], args.cache)
        pts, uvs, fv, ft = parse_obj(files["textured.obj"].decode())
        R, centre = object_frame(pts)
        p = pts @ R.T - centre
        d = os.path.join(OUT, "ycb", o["ycb"])
        os.makedirs(d, exist_ok=True)
        img = Image.open(io.BytesIO(files["texture_map.png"])).convert("RGB").resize((TEX, TEX), Image.LANCZOS)
        img.save(os.path.join(d, "texture.jpg"), quality=90)
        write_usda(os.path.join(d, "object.usda"), p, uvs, fv, ft, "texture.jpg")
        ext = p.max(0) - p.min(0)
        rng = np.random.default_rng(0)   # hull extremes + a random vertex sample (slices need interior-ish points)
        pts_out = np.vstack([support_points(p), p[rng.choice(len(p), 600, replace=False)]])
        e = dict(o, kind="ycb", usd=os.path.relpath(os.path.join(d, "object.usda"), ROOT),
                 extent=ext.round(4).tolist(), support=pts_out.round(5).tolist())
        e.setdefault("collision", "convexHull")
        width = slice_width(p)
        e["fits_claw"] = bool(width <= 0.055)
        entries.append(e)
        print(f"  {o['name']:12s} {o['ycb']:20s} extent cm {np.round(ext * 100, 1)}  across jaws {width * 100:.1f} cm"
              f"{'' if e['fits_claw'] else '  (WIDER THAN THE CLAW)'}  {len(fv)} tris", flush=True)
    entries += [prim_entry(c) for c in PRIMS]
    with open(os.path.join(OUT, "catalog.json"), "w") as f:
        json.dump({"source": "YCB object set (ycbbenchmarks.com), google_16k scans, CC BY 4.0; cubes, ball and cans are procedural",
                   "heldout_targets": HELDOUT_TARGETS, "objects": entries}, f, indent=1)
    print(f"{len(entries)} objects -> {os.path.relpath(OUT, ROOT)}/catalog.json")


if __name__ == "__main__":
    main()
