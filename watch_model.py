"""Parametric 3D watch from a WatchSpec (Blender/Cycles).

    python watch_model.py data/watches/SPB495J1 --out out/studio_spb495.png

Watch frame, in mm: X -> 3 o'clock, Y -> 12 o'clock, Z -> out of the dial,
origin = centre of the caseback where it touches skin.
Reference proportions are the SPB495 and are scaled so the overall size matches the spec.
"""
import argparse
import json
import math
import time
from pathlib import Path

import bpy  # must come first: it provides bmesh and mathutils
import bmesh
import numpy as np
from mathutils import Matrix, Vector

CASE = [(0, 0), (13, 0), (15.5, .2), (16.8, .7), (17.3, 1.3), (17.5, 2.0), (17.6, 2.25), (18.4, 2.3), (18.6, 2.33),
        (19.3, 2.6), (19.8, 3.15), (20.05, 3.95), (20.15, 4.9), (20.12, 5.9), (20.0, 6.7), (19.75, 7.4), (19.55, 7.8),
        (19.45, 7.93), (19.32, 8.04), (18.6, 8.9), (18.0, 9.55), (17.8, 9.76), (17.68, 9.86), (17.58, 9.88),
        (17.5, 9.84), (17.47, 9.6), (17.46, 8.0), (17.4, 7.62), (16.9, 7.56), (0, 7.56)]
LUG = [(14, 2.9), (14, 7.95), (16.5, 7.9), (18.5, 7.55), (20.5, 6.85), (22.3, 5.85), (23.5, 4.85), (24, 3.95),
       (23.92, 3.05), (23.45, 2.45), (22, 2.22), (20, 2.36), (18, 2.6)]
CROWN = [(0, 19.95), (2.85, 19.95), (3.25, 20.15), (3.38, 20.5), (3.38, 21.55), (3.3, 21.95), (3.05, 22.4), (2.52, 22.77),
         (1.57, 23.0), (0, 23.08)]
FLARE = .18  # mm of extra lug width per mm toward the case
METALS = {"white gold": (.68, .67, .65), "platinum": (.66, .66, .67), "rose": (.72, .42, .30), "yellow": (.78, .56, .24), "gold": (.78, .56, .24), "bronze": (.45, .28, .14),
          "black": (.03, .03, .032), "steel": (.66, .66, .67), "titanium": (.42, .41, .40)}
COLORS = {"black": (.0075, .0075, .008), "brown": (.06, .022, .009), "tan": (.25, .11, .04), "navy": (.006, .012, .04),
          "blue": (.01, .025, .09), "grey": (.09, .09, .09), "gray": (.09, .09, .09), "white": (.6, .6, .58),
          "green": (.012, .035, .016), "red": (.16, .01, .01), "beige": (.4, .3, .2), "cream": (.5, .44, .33),
          "burgundy": (.06, .006, .01), "steel": (.16, .16, .165), "silver": (.16, .16, .165), "orange": (.4, .1, .01)}

BRACELETS = ("bracelet", "steel", "metal", "mesh", "titanium", "oyster", "jubilee")


def pick(table, name, default):
    name = (name or "").lower()
    return next((v for k, v in table.items() if k in name), default)


# ---------- geometry ----------

def add_mesh(name, verts, faces, mats, sharp=None, mat_index=None, bevel=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], faces)
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    for m in mats if isinstance(mats, (list, tuple)) else [mats]:
        me.materials.append(m)
    if mat_index is not None:
        me.polygons.foreach_set("material_index", mat_index)
    me.shade_smooth()
    if sharp:
        me.set_sharp_from_angle(angle=math.radians(sharp))
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    if bevel:
        b = ob.modifiers.new("bevel", "BEVEL")
        b.width, b.segments, b.limit_method, b.angle_limit = bevel, 6, "ANGLE", math.radians(35)
        b.harden_normals = True
    return ob


def lathe(name, profile, mat, seg=192, sharp=38, axis="z", centre=(0, 0, 0), closed=False, flute=None):
    """Revolve (r, h). Points on the axis become a single vertex."""
    verts, rings = [], []
    ang = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    for r, h in profile:
        if r < 1e-6:
            rings.append([len(verts)] * seg)
            verts.append((0, 0, h))
            continue
        rr = np.full(seg, r) * (1 + (flute(r, h) if flute else 0) * np.cos(24 * ang))
        rings.append(range(len(verts), len(verts) + seg))
        verts += list(zip(rr * np.cos(ang), rr * np.sin(ang), np.full(seg, h)))
    faces = []
    n = len(rings)
    for i in range(n if closed else n - 1):
        a, b = rings[i], rings[(i + 1) % n]
        for j in range(seg):
            k = (j + 1) % seg
            f = list(dict.fromkeys((a[j], a[k], b[k], b[j])))
            if len(f) > 2:
                faces.append(f)
    v = np.array(verts)
    if axis == "x":
        v = v[:, [2, 0, 1]]
    return add_mesh(name, v + np.array(centre), faces, mat, sharp)


def lug(poly_yz, sx, sy, inner, outer, tip, mat, bevel):
    """Extruded side profile whose outer face flares toward the case; its root is buried in the case wall."""
    n = len(poly_yz)
    v = [(sx * inner, sy * y, z) for y, z in poly_yz]
    for y, z in poly_yz:
        yo = tip - (tip - y) * 1.25
        v.append((sx * (outer + FLARE * (tip - yo)), sy * yo, z))
    f = [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))]
    f += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    return add_mesh("lug", v, f, mat, 32, bevel=bevel)


def measured_lug(outline, sx, sy, inner, half_l2l, R, H, lug_y, mat, solid=False):
    """Lug whose outer side follows the outline measured on the product photo; heights as in LUG."""
    o = np.array(outline)
    o[:, 0] *= half_l2l / o[-1, 0]
    top = np.array([p for p in LUG if p[1] >= 3.95])[1:]
    low = np.array([(14, 2.9), (18, 2.6), (20, 2.36), (22, 2.22), (23.45, 2.45), (23.92, 3.05), (24, 3.6)])
    o = np.r_[[[0, o[0, 1]]], o]  # the side of the case runs into the lugs
    edge = lambda y: np.interp(y, o[:, 0], o[:, 1])
    if solid:  # no free lugs: the case ends in a slab as wide as the bracelet
        inner, top, low = .002, np.array([(14, 7.95), (20, 7.5), (24, 6.5)]), np.array([(14, 2.9), (24, 2.9)])
    ys = np.unique(np.r_[np.linspace(0, half_l2l - 1.2, 48), half_l2l - np.array([.8, .5, .3, .15, .05, 0])])
    unit = lambda y: 14 + (y - lug_y(14)) * 10 / (lug_y(24) - lug_y(14))
    v = []
    for y in ys:
        zt, zb = np.interp(unit(y), *top.T) * H, np.interp(unit(y), *low.T) * H
        i = max(inner, np.sqrt(max((18.9 * R) ** 2 - y * y, 0)))  # never inside the dial opening
        x = max(edge(y), i + .3)
        c = min(.55 * R, .3 * (x - i))  # chamfer along the outer top edge
        v += [(sx * i, sy * y, zb), (sx * i, sy * y, zt), (sx * (x - c), sy * y, zt), (sx * x, sy * y, zt - .8 * c), (sx * x, sy * y, zb + .3 * c), (sx * (x - .5 * c), sy * y, zb)]
    m = 6
    f = [(i * m + k, i * m + (k + 1) % m, (i + 1) * m + (k + 1) % m, (i + 1) * m + k) for i in range(len(ys) - 1) for k in range(m)]
    f += [tuple(range(m)), tuple(range((len(ys) - 1) * m, len(ys) * m))]
    return add_mesh("lug", v, f, mat, 30)


def plate(name, polys, z0, z1, mat, edge=.035):
    """Flat hand cut from outline polygons, with softly rounded edges."""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions, cu.fill_mode = "2D", "BOTH"
    cu.extrude, cu.bevel_depth, cu.bevel_resolution, cu.offset = (z1 - z0) / 2 - edge, edge, 2, -edge
    for p in polys:
        sp = cu.splines.new("POLY")
        sp.points.add(len(p) - 1)
        sp.points.foreach_set("co", [c for x, y in p for c in (x, y, 0, 1)])
        sp.use_cyclic_u = True
    cu.materials.append(mat)
    ob = bpy.data.objects.new(name, cu)
    ob.location.z = (z0 + z1) / 2
    bpy.context.scene.collection.objects.link(ob)
    return ob


# ---------- materials ----------

class Mat:
    """Small helper around a Principled node tree."""

    def __init__(self, name, **inputs):
        self.m = bpy.data.materials.new(name)
        self.t = self.m.node_tree
        self.b = next(n for n in self.t.nodes if n.type == "BSDF_PRINCIPLED")
        self.set(self.b, **inputs)

    @staticmethod
    def set(node, **inputs):
        for k, v in inputs.items():
            k = k.replace("_", " ")
            node.inputs[k].default_value = (*v, 1) if isinstance(v, tuple) and len(v) == 3 else v

    def node(self, kind, **inputs):
        n = self.t.nodes.new("ShaderNode" + kind)
        self.set(n, **inputs)
        return n

    def link(self, a, b):
        self.t.links.new(a, b)

    def noise(self, scale, detail=3.0):
        """Noise in object space (mm)."""
        co = self.node("TexCoord")
        n = self.node("TexNoise", Scale=scale, Detail=detail)
        self.link(co.outputs["Object"], n.inputs["Vector"])
        return n.outputs[0]

    def ramp(self, src, lo, hi, a=0.3, b=0.7):
        r = self.node("MapRange")
        for i, v in enumerate((a, b, lo, hi), 1):
            r.inputs[i].default_value = v
        self.link(src, r.inputs[0])
        return r.outputs[0]

    def bump(self, height, strength, distance, normal=None, target="Normal"):
        b = self.node("Bump", Strength=strength, Distance=distance)
        self.link(height, b.inputs["Height"])
        if normal:
            self.link(normal, b.inputs["Normal"])
        self.link(b.outputs[0], self.b.inputs[target])
        return b.outputs[0]


def metal(name, color, lo=.055, hi=.11):
    m = Mat(name, Base_Color=color, Metallic=1.0)
    m.link(m.ramp(m.noise(.35), lo, hi), m.b.inputs["Roughness"])
    return m.m


def leather(color):
    m = Mat("leather", Base_Color=color, Specular_IOR_Level=.26)
    m.link(m.ramp(m.noise(.8), .45, .65), m.b.inputs["Roughness"])
    co = m.node("TexCoord")
    vo = m.node("TexVoronoi", Scale=2.6)
    m.link(co.outputs["Object"], vo.inputs["Vector"])
    n = m.bump(m.ramp(vo.outputs["Distance"], 0, 1, 0, .5), .55, .10)
    m.bump(m.noise(.55, 7), .75, .55, n)
    return m.m


def photographed(png, like):
    """The strap's own surface from the product photo: colour, scales or weave, stitches. Needs UVs (u across, v in pictures along)."""
    kind = (like or "").lower()
    gloss = (.34, .5) if not any(w in kind for w in ("fabric", "nylon", "nato", "canvas", "textile", "suede", "nubuck")) else (.8, .9)
    m = Mat("strap_photo", Specular_IOR_Level=.2 if gloss[0] < .5 else .15)
    im = m.node("TexImage")
    im.image = bpy.data.images.load(str(Path(png).resolve()))
    im.interpolation, im.extension = "Cubic", "MIRROR"
    m.link(m.node("TexCoord").outputs["UV"], im.inputs["Vector"])
    m.link(im.outputs[0], m.b.inputs["Base Color"])
    m.link(m.ramp(m.noise(.8), *gloss), m.b.inputs["Roughness"])
    grey = m.node("RGBToBW")
    m.link(im.outputs[0], grey.inputs[0])
    n = m.bump(m.ramp(grey.outputs[0], 0, 1, 0, .25), .35, .12)
    m.bump(m.noise(.5, 5), .4, .4, n)
    return m.m


def fabric(color):
    """Woven nylon: ribs across the strap. Needs UVs in mm (u across, v along)."""
    m = Mat("fabric", Base_Color=color, Roughness=.85, Specular_IOR_Level=.2, Sheen_Weight=.25)
    uv, n = m.node("TexCoord"), None
    for axis, scale, strength in (("Y", .42, .8), ("X", .62, .35)):  # wave period in mm = 0.314 / scale
        w = m.node("TexWave", Scale=scale)
        w.bands_direction = axis
        m.link(uv.outputs["UV"], w.inputs["Vector"])
        n = m.bump(w.outputs[1], strength, .16, n)
    return m.m


def finish_roughness(finish):
    """(low, high) roughness of the case metal."""
    f = (finish or "").lower()
    if any(w in f for w in ("matt", "blast", "satin")):
        return .32, .42
    if "brush" in f and "polish" not in f:
        return .20, .30
    return .055, .11


def linear(hex_color):
    """#rrggbb -> scene colour."""
    c = [int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in c)


def brushed(name, color):
    m = Mat(name, Base_Color=color, Metallic=1.0)
    m.link(m.ramp(m.noise(.5), .24, .34), m.b.inputs["Roughness"])
    return m.m


def bezel_material(png, kind):
    """Glossy ceramic with light print, or metal with engraved print."""
    m = Mat("bezel", Roughness=.25, Coat_Weight=1.0, Coat_Roughness=.03) if kind == "printed_dark" else Mat("bezel", Roughness=.22, Metallic=.9)
    im = m.node("TexImage")
    im.image = bpy.data.images.load(str(Path(png).resolve()))
    im.interpolation = "Cubic"
    m.link(im.outputs[0], m.b.inputs["Base Color"])
    return m.m


def fluted_material(png):
    """Cut metal: the photo carries the play of light on the ridges."""
    m = Mat("fluted", Roughness=.2, Metallic=1.0)
    im = m.node("TexImage")
    im.image = bpy.data.images.load(str(Path(png).resolve()))
    im.interpolation = "Cubic"
    m.link(im.outputs[0], m.b.inputs["Base Color"])
    grey = m.node("RGBToBW")
    m.link(im.outputs[0], grey.inputs[0])
    m.bump(grey.outputs[0], .5, .25)
    return m.m


def link_metal(png):
    """A bracelet's own links from the product photo, as metal. Needs UVs (u across, v in pictures along)."""
    m = Mat("link_photo", Metallic=1.0)
    im = m.node("TexImage")
    im.image = bpy.data.images.load(str(Path(png).resolve()))
    im.interpolation, im.extension = "Cubic", "MIRROR"
    m.link(m.node("TexCoord").outputs["UV"], im.inputs["Vector"])
    m.link(im.outputs[0], m.b.inputs["Base Color"])
    m.link(m.ramp(m.noise(.5), .22, .32), m.b.inputs["Roughness"])
    grey = m.node("RGBToBW")
    m.link(im.outputs[0], grey.inputs[0])
    m.bump(m.ramp(grey.outputs[0], 0, 1, .03, .16), .5, .2)  # only the dark gaps; brushing would sparkle
    return im, m.m


def planar_uv(ob, radius):
    """Project a picture straight down onto the part; its inscribed circle has this radius."""
    uv = ob.data.uv_layers.new()
    for loop in ob.data.loops:
        x, y, _ = ob.data.vertices[loop.vertex_index].co
        uv.data[loop.index].uv = (.5 + x / radius / 2, .5 + y / radius / 2)


def dial_material(png):
    m = Mat("dial", Roughness=.3, Coat_Weight=1.0, Coat_Roughness=.02)
    im = m.node("TexImage")
    im.image = bpy.data.images.load(str(Path(png).resolve()))
    im.interpolation = "Cubic"
    m.link(im.outputs[0], m.b.inputs["Base Color"])
    m.bump(m.noise(.25, 1), .05, .02, target="Coat Normal")
    return m.m


# ---------- strap ----------

def strap_path(start_y, start_z, wrist, gap, end_deg=179.99, step=.35):
    """Centre line (y, z) on the +Y side: spring bar -> offset wrist curve -> underside."""
    a, b, n = wrist["half_width"] + gap, wrist["half_depth"] + gap, wrist["exponent"]
    cz = -wrist["half_depth"] + wrist["sink"]
    th = np.radians(np.linspace(20, end_deg, 900))
    c, s = np.cos(th), np.sin(th)
    curve = np.c_[a * np.abs(s) ** (2 / n), cz + np.sign(c) * b * np.abs(c) ** (2 / n)]
    # join where the wrist has turned well downward, so the strap leaves the lugs in one smooth bend
    slope = np.gradient(curve, axis=0)
    slope /= np.linalg.norm(slope, axis=1)[:, None]
    ok = (slope[:, 1] < -.93) & (curve[:, 1] < start_z - 5)
    j = int(np.argmax(ok))
    p0, p3 = np.array([start_y, start_z]), curve[j]
    L = np.linalg.norm(p3 - p0)
    d0 = np.array([.97, -.24])
    p1, p2 = p0 + d0 * L * .42, p3 - slope[j] * L * .42
    t = np.linspace(0, 1, 200)[:, None]
    bez = (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3
    path = np.r_[bez, curve[j + 1:]]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    q = np.arange(0, s[-1], step)
    return np.c_[np.interp(q, s, path[:, 0]), np.interp(q, s, path[:, 1])], q


def build_strap(spec, scale, wrist, png=None):
    st = spec.get("strap") or {}
    photo = bool(png and st.get("texture_mm") and Path(png).exists())
    links = photo and any(w in (st.get("type") or "").lower() for w in BRACELETS)
    color = linear(st["hex"]) if st.get("hex") else pick(COLORS, st.get("color"), COLORS["black"])
    woven = any(w in (st.get("type") or "").lower() for w in ("fabric", "nylon", "nato", "canvas", "textile", "woven"))
    if links:
        im, body = link_metal(png)
        im.extension = "REPEAT" if st.get("repeats") else "MIRROR"
    else:
        body = photographed(png, st.get("type")) if photo else fabric(color) if woven else leather(color)
    edge = Mat("strap_edge", Base_Color=tuple(c * .8 for c in color), Roughness=.28).m
    if links:
        edge = brushed("strap_edge", (.45, .45, .46))
    stitch = st.get("stitching")
    thread = None
    if not photo and stitch and stitch.lower() not in ("none", "no"):
        c = (.2, .2, .2) if any(w in stitch.lower() for w in ("white", "grey", "gray")) else pick(COLORS, stitch, (.2,) * 3)
        thread = Mat("thread", Base_Color=c, Roughness=.7).m
    lug_w = spec["lug_width_mm"]
    path, s = strap_path(scale["strap_y"], scale["strap_z"], wrist, wrist.get("strap_gap", .95 if woven else 1.65))
    tan = np.gradient(path, axis=0)
    tan /= np.linalg.norm(tan, axis=1)[:, None]
    nor = np.c_[-tan[:, 1], tan[:, 0]]
    nor *= np.sign(nor[0, 1])
    width = lug_w - .3 - 2 * np.clip(s / 45, 0, 1)
    thick = np.interp(s, [0, .35, .8, 1.5, 10, 32], [1.7, 2.7, 3.3, 3.7, 3.7, 3.0])  # rounded end, padded at the lugs

    bulge = .45
    if woven:
        width, thick, bulge = np.full_like(s, lug_w - .3), np.interp(s, [0, .35, .8], [.9, 1.3, 1.5]), .06

    if st.get("widths"):  # as measured on the photo, beyond it as it ends there
        w = np.array(st["widths"])
        width = np.interp(s, *w.T)
        if not (spec.get("shape") or {}).get("integrated"):
            width = np.minimum(width, lug_w - .3)
    if links:
        thick, bulge = np.interp(s, [0, .3, .6], [2.2, 2.7, 2.9]), .12

    # cross-section: rounded rectangle, domed on top where padded
    corner = .5 if links else .75
    arc = np.radians(np.linspace(0, 90, 6))
    def section(w, t):
        hw, ht, c = w / 2, t / 2, min(corner, t / 2 - .05)
        pts = []
        for sx, sy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
            for a in arc + math.radians(a0):
                pts.append((sx * (hw - c) + c * math.cos(a), sy * (ht - c) + c * math.sin(a)))
            if a0 in (0, 180):  # subdivide the flat faces for doming and wrinkles
                for f in np.linspace(0, 1, 14)[1:-1]:
                    pts.append((sx * (hw - c) * (1 - 2 * f), sy * ht))
        p = np.array(pts)
        dome = bulge * (1 - (p[:, 0] / hw) ** 2)
        p[:, 1] += np.where(p[:, 1] > 0, dome, 0)
        return p

    def top(i, x):
        """Height of the strap's upper surface above the centre line."""
        return thick[i] / 2 + bulge * (1 - (x / (width[i] / 2)) ** 2)

    for side in (1, -1):
        verts, faces, mi = [], [], []
        for i in range(len(path)):
            for x, h in section(width[i], thick[i]):
                y, z = path[i] + nor[i] * h
                verts.append((x, side * y, z))
        m = len(section(width[0], thick[0]))
        for i in range(len(path) - 1):
            for k in range(m):
                k2 = (k + 1) % m
                faces.append((i * m + k, i * m + k2, (i + 1) * m + k2, (i + 1) * m + k))
                xm = (verts[i * m + k][0] + verts[i * m + k2][0]) / 2
                mi.append(int(abs(xm) > width[i] / 2 - .22))
        faces += [tuple(range(m)), tuple(range((len(path) - 1) * m, len(path) * m))]
        mi += [1, 1]
        ob = add_mesh(f"strap{side}", verts, faces, [body, body if woven else edge], mat_index=mi)
        if photo:
            uv = ob.data.uv_layers.new()
            for loop in ob.data.loops:
                i = loop.vertex_index // m
                x = verts[loop.vertex_index][0]
                uv.data[loop.index].uv = (.5 + x / width[i] * .97, 1 - s[i] / st["texture_mm"])  # the picture starts at the lugs
        elif woven:
            uv = ob.data.uv_layers.new()
            for loop in ob.data.loops:
                uv.data[loop.index].uv = (verts[loop.vertex_index][0], s[loop.vertex_index // m])
        if thread:
            build_stitches(side, path, nor, s, width, top, thread)


def build_bracelet(spec, scale, wrist, metal_color):
    """Three-piece metal links: brushed outer links, polished centre links set half a step further on."""
    satin = brushed("satin", tuple(.62 * c for c in metal_color))  # brushing scatters light; full colour looks like plastic
    steel = metal("links", tuple(.8 * c for c in metal_color))
    path, s = strap_path(scale["strap_y"], scale["strap_z"], wrist, wrist.get("strap_gap", 1.65))
    tan = np.gradient(path, axis=0)
    tan /= np.linalg.norm(tan, axis=1)[:, None]
    nor = np.c_[-tan[:, 1], tan[:, 0]]
    nor *= np.sign(nor[0, 1])
    lug_w, pitch, seam, half_t = spec["lug_width_mm"], 5.6, .16, 1.55
    at = lambda d: (np.array([np.interp(d, s, path[:, a]) for a in (0, 1)]), np.array([np.interp(d, s, nor[:, a]) for a in (0, 1)]))
    verts, faces, mats = [], [], []

    def link(side, x0, x1, d0, d1, polished):
        """A box bent along the path with rounded edges all round."""
        ring_u, ring_h = [], []
        c = .42
        w = (x1 - x0) / 2
        for sx, sh, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
            for a in np.radians(a0 + np.array([0, 30, 60, 90])):
                ring_u.append(sx * (w - c) + c * np.cos(a))
                ring_h.append(sh * (half_t - c) + c * np.sin(a))
        ring_u, ring_h = np.array(ring_u), np.array(ring_h)
        ends = [(0, .30), (.12, .12), (.30, .03), (.5, 0)]
        L = d1 - d0
        stations = [(d0 + e, q) for e, q in ends] + [(d0 + L * f, 0) for f in (.3, .5, .7)] + [(d1 - e, q) for e, q in ends[::-1]]
        base, m = len(verts), len(ring_u)
        for d, q in stations:
            p, n = at(d)
            for u, h in zip(ring_u * (1 - q / w), ring_h * (1 - q / half_t)):
                y, z = p + n * h
                verts.append(((x0 + x1) / 2 + u, side * y, z))
        for i in range(len(stations) - 1):
            for k in range(m):
                k2 = (k + 1) % m
                faces.append((base + i * m + k, base + i * m + k2, base + (i + 1) * m + k2, base + (i + 1) * m + k))
        faces.append(tuple(range(base, base + m)))
        faces.append(tuple(range(base + (len(stations) - 1) * m, base + len(stations) * m)))
        mats.extend([int(polished)] * (len(faces) - len(mats)))

    for side in (1, -1):
        d = .2
        while d + pitch < s[-1]:
            w = lug_w - .35 - 4 * min(d / 75, 1)
            inner = w * .21
            link(side, -w / 2, -inner - seam / 2, d, d + pitch - seam, False)
            link(side, inner + seam / 2, w / 2, d, d + pitch - seam, False)
            a = max(d - pitch / 2, .2)
            link(side, -inner + seam / 2, inner - seam / 2, a, d + pitch / 2 - seam, True)
            d += pitch
    if (spec.get("strap") or {}).get("centre") == "gold":  # two-tone
        satin, steel = brushed("satin", tuple(.62 * c for c in METALS["steel"])), metal("links", tuple(.9 * c for c in METALS["gold"]))
    add_mesh("bracelet", verts, faces, [satin, steel], sharp=40, mat_index=mats)

    end_links(spec, scale, satin)


def end_links(spec, scale, mat):
    """Solid metal between the lugs, from under the bezel to the first links."""
    path, _ = strap_path(scale["strap_y"], scale["strap_z"], default_wrist(), 1.65)
    lug_w = spec["lug_width_mm"]
    R, H = scale["R"], scale["H"]
    y1, z1 = path[0]
    hw = lug_w / 2 - .06
    for side in (1, -1):
        prof = [(16.5 * R, 2.9 * H), (16.5 * R, 7.3 * H), (18.6 * R, 7.2 * H), (max(y1 - .6, 19.3 * R), z1 + 1.75), (y1 + .5, z1 + 1.35), (y1 + .5, z1 - 1.4), (18.5 * R, 2.7 * H)]
        n = len(prof)
        v = [(x, side * y, z) for x in (-hw, hw) for y, z in prof]
        f = [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        add_mesh("endlink", v, f, mat, 32, bevel=.3)


def build_stitches(side, path, nor, s, width, top, mat):
    """Capsule-shaped threads 2 mm in from each edge."""
    verts, faces, seg, rings = [], [], 8, 9
    ys = lambda d: np.array([np.interp(d, s, path[:, 0]), np.interp(d, s, path[:, 1])])
    for d0 in np.arange(4.6, s[-1] - 3, 2.4):
        for sx in (1, -1):
            base = len(verts)
            for u in np.linspace(-1, 1, rings):
                d = d0 + .82 * u
                i = min(int(np.searchsorted(s, d)), len(s) - 1)
                x = sx * (width[i] / 2 - 2)
                r = .27 * math.sqrt(max(1 - u ** 4, .02))
                c = ys(d) + nor[i] * (top(i, x) + .03 - .22 * u ** 4)
                for a in np.linspace(0, 2 * np.pi, seg, endpoint=False):
                    p = c + nor[i] * r * math.sin(a)
                    verts.append((x + r * math.cos(a), side * p[0], p[1]))
            for i in range(rings - 1):
                for k in range(seg):
                    k2 = (k + 1) % seg
                    faces.append((base + i * seg + k, base + i * seg + k2, base + (i + 1) * seg + k2, base + (i + 1) * seg + k))
            faces += [tuple(range(base, base + seg)), tuple(range(base + (rings - 1) * seg, base + rings * seg))]
    add_mesh(f"stitches{side}", verts, faces, mat)


# ---------- watch ----------

def default_wrist(flat_width=56.0):
    return {"half_width": flat_width / 2 - 1.5, "half_depth": 22.5 * flat_width / 56, "exponent": 3.2, "sink": .7}


def build_watch(spec, watch_dir, wrist=None):
    """Add the watch to the current scene. Returns the scale factors used."""
    watch_dir = Path(watch_dir)
    if spec.get("case_shape", "round") != "round":
        raise ValueError("only round watches are supported in this prototype")
    if not (watch_dir / "dial.png").exists():
        raise ValueError("no dial picture: a watch is never drawn blank")
    R, H = spec["case_diameter_mm"] / 40.3, spec["thickness_mm"] / 11.6  # the profiles' own overall size
    half_l2l, lw = spec["lug_to_lug_mm"] / 2, spec["lug_width_mm"]
    lug_y = lambda y: 14 * R + (y - 14) * (half_l2l - 14 * R) / 10
    scale = {"R": R, "H": H, "bar_y": lug_y(21.5), "bar_z": 3.9 * H,
             "strap_y": max(20.4 * R, lug_y(21.5) - 2.2), "strap_z": 4.7 * H}
    P = lambda pts: [(r * R, z * H) for r, z in pts]
    # the profiles have a dial opening of 17.45 mm; a measured face moves it, and the bezel's inner slope with it
    face = spec.get("face") or {}
    opening = 19.45 * face["dial_ratio"] if face else 17.45
    fit_r = lambda r: r * opening / 17.45 if r <= 17.45 else 19.45 - (19.45 - r) * (19.45 - opening) / 2 if r < 19.45 else r
    O = lambda pts: P([(fit_r(r), z) for r, z in pts])

    color = pick(METALS, spec.get("case_color"), (.66, .66, .67))
    steel = metal("steel", color, *finish_roughness(spec.get("case_finish")))
    if face.get("tone"):  # bezel of another metal
        lathe("case", P(CASE[:17]), steel)
        lathe("ring", O(CASE[16:]), metal("ring", METALS[face["tone"]], *finish_roughness(spec.get("case_finish"))))
    else:
        lathe("case", P(CASE[:16]) + O(CASE[16:]), steel)
    png = watch_dir / "bezel.png"
    if face.get("bezel", "plain") != "plain" and png.exists():
        top = [(opening + .12, 9.8), (opening + .3, 9.86), ((opening + 19.2) / 2, 9.35), (18.95, 8.72), (19.2, 8.42), (19.25, 8.1)]
        planar_uv(lathe("bezel", P(top), fluted_material(png) if face["bezel"] == "fluted" else bezel_material(png, face["bezel"]), 192, 38), 19.45 * R)
    inner = lw / 2 + .05
    outer = max(min(inner + 2.9 * R, .72 * 20.1 * R), inner + 1.6)
    measured, whole = (spec.get("shape") or {}).get("lugs"), (spec.get("shape") or {}).get("integrated", False)
    flat = steel
    if whole:  # the bracelet starts where the case ends
        f = (spec.get("case_finish") or "").lower()
        flat = steel if "polish" in f and "brush" not in f else brushed("flat", tuple(.9 * c for c in color))
        scale |= {"strap_y": half_l2l - .25, "strap_z": 4.75 * H}
    for sx in (1, -1):
        for sy in (1, -1):
            if measured:
                measured_lug(measured, sx, sy, inner, half_l2l, R, H, lug_y, flat, whole)
                continue
            lug([(lug_y(y), z * H) for y, z in LUG], sx, sy, inner, outer, half_l2l, steel, .75 * min(R, 1))
    for sy in (() if whole else (1, -1)):
        lathe("bar", [(0, -inner - .5), (.75, -inner - .5), (.75, inner + .5), (0, inner + .5)], steel, 24, axis="x",
              centre=(0, sy * scale["bar_y"], scale["bar_z"]))

    cs = -1 if spec.get("crown_side") == "left" else 1
    body, tone = steel, (spec.get("shape") or {}).get("crown")
    if tone:
        steel = metal("crown", METALS[tone])
    if face.get("crown", "onion") == "onion":
        grip = lambda r, h: .045 if r > 3.2 * R and abs(h) < 22.2 * R else 0
        lathe("crown", [(r, cs * h * R) for r, h in CROWN], steel, 288, 40, "x", (0, 0, 5 * H), flute=grip)
    else:
        grip = lambda r, h: .035 if r > 2.9 else 0
        lathe("crown", [(0, cs * 20.0 * R), (2.7, cs * 20.0 * R), (3.0, cs * 20.3 * R), (3.0, cs * 22.6 * R), (2.7, cs * 23.0 * R),
                        (2.3, cs * 23.2 * R), (0, cs * 23.25 * R)], steel, 288, 40, "x", (0, 0, 4.6 * H), flute=grip)
    lathe("stem", [(0, cs * 19 * R), (1.25, cs * 19 * R), (1.25, cs * 21.4 * R), (0, cs * 21.4 * R)], steel, 32, axis="x",
          centre=(0, 0, 5 * H))
    steel = body
    if face.get("pushers"):
        knurl = lambda r, h: .05 if r > 1.95 and abs(h) < 22.3 * R else 0
        for a in (30, -30):
            for name, prof, fl in (("pusher", [(0, 20.7), (1.8, 20.7), (2.05, 20.95), (2.05, 22.1), (1.8, 22.4), (0, 22.45)], knurl),
                                   ("pusher_stem", [(1.25, 18.5), (1.25, 21), (0, 21)], None), ("pusher_cap", [(1.3, 22.4), (1.3, 23.1), (1.1, 23.3), (0, 23.35)], None)):
                lathe(name, [(r, cs * h * R) for r, h in prof], steel, 192, 40, "x", (0, 0, 4.6 * H), flute=fl).rotation_euler.z = math.radians(a)

    # dial with planar UVs
    rd, zd = opening * R, 7.62 * H
    png = watch_dir / "dial.png"
    dial = lathe("dial", [(0, zd), (rd, zd)], dial_material(png), 192, None)
    planar_uv(dial, rd)

    hf = watch_dir / "hands.json"
    hands = json.loads(hf.read_text()) if hf.exists() else {}
    if hands.get("main"):
        blued = "blu" in (spec.get("hands_color") or "").lower()
        hm = Mat("hands", Base_Color=(.012, .045, .26) if blued else (.6, .6, .61), Metallic=1.0, Roughness=.10,
                 Coat_Weight=.3, Coat_Roughness=.03).m
        plate("hands", hands["main"], 8.15 * H, 8.35 * H, hm)
        lathe("hub", [(0, 8.6 * H), (.62, 8.6 * H), (.72, 8.54 * H), (.72, 8.3 * H)], hm, 64)
        lathe("pinion", [(0, 8.74 * H), (.24, 8.74 * H), (.3, 8.69 * H), (.3, 8.5 * H)], steel, 48)
        if hands.get("sub"):
            plate("subhand", hands["sub"], 7.70 * H, 7.84 * H, hm, .03)
        for x, y in hands.get("sub_centres", []):
            lathe("subpin", [(0, 7.96 * H), (.17, 7.96 * H), (.21, 7.93 * H), (.21, 7.8 * H)], steel, 32, centre=(x, y, 0))

    # crystal: thin, dual-curved shell
    def dome(rmax, z0, z1, n=24):
        r = np.linspace(0, rmax, n)
        return [(x, z0 + (z1 - z0) * (x / rmax) ** 2) for x in r]
    prof = dome(16.9, 11.6, 10.96) + [(17.2, 10.86), (17.38, 10.66), (17.45, 10.4), (17.45, 9.4), (16.75, 9.4)]
    prof += dome(16.6, 10.7, 10.08)[::-1]
    glass = Mat("glass", Base_Color=(1.0, 1.0, 1.0), Roughness=0.0, IOR=1.5, Transmission_Weight=1.0,
                Specular_IOR_Level=.3 if "reflecti" in (spec.get("crystal") or "").lower() else .5).m
    lathe("crystal", P([(r * opening / 17.45, z) for r, z in prof]), glass).visible_shadow = False

    kind = ((spec.get("strap") or {}).get("type") or "").lower()
    if any(w in kind for w in BRACELETS) and spec["strap"].get("texture_mm") and (watch_dir / "strap.png").exists():
        build_strap(spec, scale, wrist or default_wrist(), watch_dir / "strap.png")
        if not whole:
            end_links(spec, scale, steel)
    elif any(w in kind for w in BRACELETS):
        c = (spec["strap"].get("color") or "").lower()
        build_bracelet(spec, scale, wrist or default_wrist(), pick(METALS, c, color))
    else:
        build_strap(spec, scale, wrist or default_wrist(), watch_dir / "strap.png")
    return scale


# ---------- scene ----------

def reset_scene(samples=64, threads=0, bounces=(10, 6, 10)):
    """bounces = (max, glossy, transmission)."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system, sc.unit_settings.scale_length = "METRIC", .001
    sc.render.engine = "CYCLES"
    c = sc.cycles
    c.device, c.samples, c.use_adaptive_sampling, c.adaptive_threshold = "CPU", samples, True, .02
    c.use_denoising, c.denoiser = True, "OPENIMAGEDENOISE"
    c.caustics_reflective = c.caustics_refractive = False
    c.blur_glossy, c.max_bounces, c.glossy_bounces, c.transmission_bounces = .5, *bounces
    if threads:
        sc.render.threads_mode, sc.render.threads = "FIXED", threads
    sc.view_settings.view_transform = "Standard"
    sc.world = bpy.data.worlds.new("world")
    return sc


def area_light(loc, target, size, watts, color=(1, 1, 1)):
    d = bpy.data.lights.new("softbox", "AREA")
    d.shape, d.size, d.size_y, d.energy, d.color = "RECTANGLE", *size, watts, color
    ob = bpy.data.objects.new("softbox", d)
    ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(ob)
    return ob


def studio(spec, watch_dir, png, size=1200, samples=96, front=False, cut=None):
    """Render a product shot, three-quarter or almost straight on. Returns (build seconds, render seconds).
    cut: also save the watch without its background there, and beside it (.json) where its millimetres are."""
    t = time.time()
    sc = reset_scene(samples)
    build_watch(spec, watch_dir)
    world = sc.world
    nt = world.node_tree
    nt.nodes.clear()
    out, bg = nt.nodes.new("ShaderNodeOutputWorld"), nt.nodes.new("ShaderNodeBackground")
    ramp, sep, tc = nt.nodes.new("ShaderNodeValToRGB"), nt.nodes.new("ShaderNodeSeparateXYZ"), nt.nodes.new("ShaderNodeTexCoord")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    remap = nt.nodes.new("ShaderNodeMapRange")
    remap.inputs[1].default_value = -1
    nt.links.new(sep.outputs["Z"], remap.inputs[0])
    nt.links.new(remap.outputs[0], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], bg.inputs[0])
    nt.links.new(bg.outputs[0], out.inputs[0])
    e = ramp.color_ramp.elements
    e[0].position, e[0].color = .2, (.10, .10, .11, 1)
    e[1].position, e[1].color = 1.0, (.08, .083, .09, 1)  # dim zenith keeps the crystal clear
    for pos, v in ((.5, .30), (.62, .85), (.76, .45)):
        e.new(pos).color = (v, v, v * 1.02, 1)
    # the camera sees a plain light backdrop; reflections see the gradient
    lp, mix = nt.nodes.new("ShaderNodeLightPath"), nt.nodes.new("ShaderNodeMixShader")
    back = nt.nodes.new("ShaderNodeBackground")
    back.inputs[0].default_value = (.68, .69, .70, 1)
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs[0])
    nt.links.new(bg.outputs[0], mix.inputs[1])
    nt.links.new(back.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])

    # intensities are for a scene measured in mm: watts scale with distance squared
    area_light((-215, -40, 150), (0, 0, 5), (120, 170), 1000000)
    area_light((190, 60, 120), (0, 0, 5), (40, 200), 380000)
    area_light((40, 240, 90), (0, 0, 5), (240, 40), 260000)

    cam = bpy.data.cameras.new("cam")
    cam.lens, cam.sensor_width, cam.clip_end = 100, 36, 5000
    ob = bpy.data.objects.new("cam", cam)
    ob.location = (8, -38, 215) if front else (46, -100, 190)
    target = Vector((1.5, 0 if front else -2.5, 0))
    if front:  # 12 o'clock straight up in the picture
        z = (ob.location - target).normalized()
        x = Vector((0, 1, 0)).cross(z).normalized()
        ob.rotation_euler = Matrix((x, z.cross(x), z)).transposed().to_euler()
    else:
        ob.rotation_euler = (target - ob.location).to_track_quat("-Z", "Y").to_euler()
        ob.rotation_euler.rotate_axis("Z", math.radians(-14))
    sc.collection.objects.link(ob)
    sc.camera = ob
    cam.dof.use_dof, cam.dof.focus_distance, cam.dof.aperture_fstop = True, (target - ob.location).length - 8, 16

    sc.render.resolution_x = sc.render.resolution_y = size
    Path(png).parent.mkdir(parents=True, exist_ok=True)
    sc.render.filepath = str(Path(cut or png).resolve())
    if cut:
        sc.render.film_transparent = True
        sc.render.image_settings.color_mode = "RGBA"
        bpy.context.view_layer.update()
        from bpy_extras.object_utils import world_to_camera_view
        z = .65 * spec["thickness_mm"]
        spots = [(x, y) for x in (-20, 20) for y in (-20, 20)]
        q = [world_to_camera_view(sc, ob, Vector((x, y, z))) for x, y in spots]
        Path(cut).with_suffix(".json").write_text(json.dumps({"z": z, "mm": spots, "px": [(p.x * size, (1 - p.y) * size) for p in q]}))
    built = time.time() - t
    t = time.time()
    bpy.ops.render.render(write_still=True)
    if cut:
        from PIL import Image
        im = Image.open(cut).convert("RGBA")
        back = Image.new("RGBA", im.size, (215, 216, 218, 255))
        back.alpha_composite(im)
        back.convert("RGB").save(png)
    return built, time.time() - t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("watch_dir")
    ap.add_argument("--out")
    ap.add_argument("--size", type=int, default=1200)
    ap.add_argument("--samples", type=int, default=96)
    a = ap.parse_args()
    d = Path(a.watch_dir)
    spec = json.loads((d / "spec.json").read_text())
    png = a.out or f"out/studio_{d.name.lower()}.png"
    b, r = studio(spec, d, png, a.size, a.samples)
    print(f"{png}: build {b:.1f}s, render {r:.1f}s ({a.size}x{a.size}, {a.samples} samples)")
