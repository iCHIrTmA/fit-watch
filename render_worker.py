"""Render one watch on one wrist: transparent, cropped, with the wrist as shadow catcher.

Lives in a long-running process. The watch is built once per order and kept in Cycles (persistent data); each photo only
changes the camera, the pose, the light and the skin colour.
"""
import json
import os
import tempfile
import time

import bpy  # first
import cv2
import numpy as np
from mathutils import Matrix

import watch_model as wm
from wrist_pose import crop_box, project, section_curve


def wrist_proxy(w, skin, length=(-75, 60)):
    pts = section_curve(w["half_width"], w["half_depth"], w["exponent"], 160)
    pts[:, 1] += w["sink"] - w["half_depth"]
    xs = np.linspace(*length, 28)
    n = len(pts)
    v = [(x, y, z) for x in xs for y, z in pts]
    f = [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for i in range(len(xs) - 1) for k in range(n)]
    ob = wm.add_mesh("wrist", v, f, wm.Mat("skin", Base_Color=tuple(map(float, skin)), Roughness=.55, Specular_IOR_Level=.35).m)
    ob.is_shadow_catcher = True
    return ob


def set_world(env):
    """Light the scene with this map. Always a new image: with persistent data Cycles keeps showing an image
    whose pixels were merely overwritten, which would light one photo with the room of the previous one."""
    h, w = env.shape[:2]
    nt = bpy.context.scene.world.node_tree
    tex = next((n for n in nt.nodes if n.type == "TEX_ENVIRONMENT"), None)
    if tex is None:
        nt.nodes.clear()
        tex, bg, out = (nt.nodes.new("ShaderNode" + k) for k in ("TexEnvironment", "Background", "OutputWorld"))
        nt.links.new(tex.outputs[0], bg.inputs[0])
        nt.links.new(bg.outputs[0], out.inputs[0])
    old = tex.image
    im = bpy.data.images.new(f"env{time.monotonic_ns()}", w, h, float_buffer=True, alpha=False)
    im.colorspace_settings.name = "Linear Rec.709"
    im.pixels.foreach_set(np.dstack([env, np.ones((h, w), np.float32)]).astype(np.float32).ravel())
    im.update()
    tex.image = im
    if old:
        bpy.data.images.remove(old)


def coverage(objects, f, size, origin, shape):
    """Filled silhouette of the watch (all parts, hidden ones too) in the crop."""
    m = np.zeros(shape, np.uint8)
    dg = bpy.context.evaluated_depsgraph_get()
    for ob in objects:
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        n = len(me.vertices)
        if n:
            co = np.empty(n * 3, np.float32)
            me.vertices.foreach_get("co", co)
            M = np.array(ev.matrix_world)
            q = project(co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3], f, size) - origin
            q = (q * 16).round().astype(np.int32)
            me.calc_loop_triangles()
            tri = np.empty(len(me.loop_triangles) * 3, np.int32)
            me.loop_triangles.foreach_get("vertices", tri)
            for t in q[tri.reshape(-1, 3)]:
                cv2.fillConvexPoly(m, t, 255, cv2.LINE_AA, 4)
        ev.to_mesh_clear()
    return m


class Session:
    """One watch on one wrist, rendered for any number of photos."""

    def __init__(self):
        self.key = None

    def prepare(self, spec, watch_dir, wrist, samples, threads):
        key = (str(watch_dir), json.dumps(spec, sort_keys=True), json.dumps(wrist, sort_keys=True), samples, threads)
        if key == self.key:
            return
        self.key = None
        sc = wm.reset_scene(samples, threads, bounces=(8, 4, 6))
        wm.build_watch(spec, watch_dir, wrist)
        self.watch = list(sc.objects)
        self.proxy = wrist_proxy(wrist, (.4, .3, .2))
        self.base = [(o, o.matrix_basis.copy()) for o in self.watch + [self.proxy]]
        self.cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        sc.collection.objects.link(self.cam)
        sc.camera = self.cam
        r = sc.render
        r.use_persistent_data = True
        sc.cycles.adaptive_min_samples = 8  # the automatic minimum is above 32, which would switch adaptive sampling off
        r.use_border = r.use_crop_to_border = r.film_transparent = True
        r.image_settings.file_format, r.image_settings.color_depth, r.image_settings.color_mode = "OPEN_EXR", "32", "RGBA"
        self.key = key

    def render(self, spec, watch_dir, pose, env, skin, size, samples=32, threads=0):
        """size = (width, height) of the output plate. Returns dict(rgba premultiplied linear, origin, cover, timings)."""
        t0 = time.time()
        self.prepare(spec, watch_dir, pose["wrist"], samples, threads)
        sc = bpy.context.scene
        f = pose["f_px"] * size[0] / pose["size"][0]
        M = Matrix.Identity(4)
        for i in range(3):
            for j in range(3):
                M[i][j] = float(pose["R"][i, j])
            M[i][3] = float(pose["t"][i])
        for o, basis in self.base:
            o.matrix_world = M @ basis
        bsdf = next(n for n in self.proxy.active_material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        bsdf.inputs["Base Color"].default_value = (*map(float, skin), 1)
        set_world(env)

        cam = self.cam.data
        cam.sensor_fit, cam.sensor_width, cam.lens = "AUTO", 36, 36 * f / max(size)
        cam.clip_start, cam.clip_end = 5, 3000
        dial = pose["t"] + pose["R"][:, 2] * .65 * spec["thickness_mm"]
        cam.dof.use_dof, cam.dof.focus_distance = True, float(-dial[2])
        cam.dof.aperture_fstop = cam.lens / 3.8  # the phone's real aperture is 3.8 mm wide
        bpy.context.view_layer.update()

        x0, y0, x1, y1 = crop_box(spec, pose, size)
        r = sc.render
        r.resolution_x, r.resolution_y, r.resolution_percentage = *map(int, size), 100
        r.border_min_x, r.border_max_x = (x0 + .01) / size[0], (x1 + .01) / size[0]
        r.border_min_y, r.border_max_y = 1 - (y1 - .01) / size[1], 1 - (y0 - .01) / size[1]
        fd, path = tempfile.mkstemp(suffix=".exr")
        os.close(fd)
        r.filepath = path
        t1 = time.time()
        bpy.ops.render.render(write_still=True)
        t2 = time.time()
        im = bpy.data.images.load(path)
        iw, ih = im.size
        px = np.empty(iw * ih * 4, np.float32)
        im.colorspace_settings.name = "Non-Color"
        im.pixels.foreach_get(px)
        bpy.data.images.remove(im)
        os.unlink(path)
        rgba = px.reshape(ih, iw, 4)[::-1].copy()
        if (iw, ih) != (x1 - x0, y1 - y0):
            raise RuntimeError(f"render crop is {iw}x{ih}, expected {x1 - x0}x{y1 - y0}")
        cover = coverage(self.watch, f, size, np.array([x0, y0]), (ih, iw))
        return {"rgba": rgba, "origin": (int(x0), int(y0)), "cover": cover, "build_s": t1 - t0, "render_s": t2 - t1,
                "read_s": time.time() - t2}


_session = Session()


def render(*args, **kw):
    """Entry point for the render process: keeps the scene between calls."""
    try:
        return _session.render(*args, **kw)
    except Exception:
        _session.key = None  # rebuild next time
        raise


def design(spec, watch_dir, png):
    """A straight product picture of the modelled watch, for the visitor to check before rendering."""
    _session.key = None  # this replaces the scene
    wm.studio(spec, watch_dir, png, 640, 24, front=True, cut=png[:-4] + "_cut.png")


def warm():
    """Called once when the render process starts, so the import of bpy is already paid for."""
    return bpy.app.version_string
