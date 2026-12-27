"""Render one watch on one wrist: transparent, cropped, with the wrist as shadow catcher.

Meant to live in a long-running process: bpy is imported once and the scene is rebuilt per job.
"""
import math
import os
import tempfile
import time

import bpy  # first
import cv2
import numpy as np
from mathutils import Matrix

import watch_model as wm
from wrist_pose import project, section_curve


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
    h, w = env.shape[:2]
    im = bpy.data.images.new("env", w, h, float_buffer=True, alpha=False)
    im.colorspace_settings.name = "Linear Rec.709"
    im.pixels.foreach_set(np.dstack([env, np.ones((h, w), np.float32)]).astype(np.float32).ravel())
    im.update()
    nt = bpy.context.scene.world.node_tree
    nt.nodes.clear()
    tex, bg, out = (nt.nodes.new("ShaderNode" + k) for k in ("TexEnvironment", "Background", "OutputWorld"))
    tex.image = im
    nt.links.new(tex.outputs[0], bg.inputs[0])
    nt.links.new(bg.outputs[0], out.inputs[0])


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


def render(spec, watch_dir, pose, env, skin, size, samples=64, threads=0):
    """size = (width, height) of the output plate. Returns dict(rgba premultiplied linear, origin, cover, timings)."""
    t0 = time.time()
    f = pose["f_px"] * size[0] / pose["size"][0]
    sc = wm.reset_scene(samples, threads)
    wm.build_watch(spec, watch_dir, pose["wrist"])
    watch = [o for o in sc.objects]
    proxy = wrist_proxy(pose["wrist"], skin)
    M = Matrix.Identity(4)
    for i in range(3):
        for j in range(3):
            M[i][j] = float(pose["R"][i, j])
        M[i][3] = float(pose["t"][i])
    for o in watch + [proxy]:
        o.matrix_world = M @ o.matrix_basis
    set_world(env)

    cam = bpy.data.cameras.new("cam")
    cam.sensor_fit, cam.sensor_width, cam.lens = "AUTO", 36, 36 * f / max(size)
    cam.clip_start, cam.clip_end = 5, 3000
    dial = pose["t"] + pose["R"][:, 2] * .65 * spec["thickness_mm"]
    cam.dof.use_dof, cam.dof.focus_distance = True, float(-dial[2])
    cam.dof.aperture_fstop = cam.lens / 3.8  # the phone's real aperture is 3.8 mm wide
    co = bpy.data.objects.new("cam", cam)
    sc.collection.objects.link(co)
    sc.camera = co
    bpy.context.view_layer.update()

    # crop to the visible part of the watch and strap, plus room for the shadow
    w, half = pose["wrist"], spec["case_diameter_mm"] / 2
    box = np.array([(x, y, z) for x in (-half, half + 4) for y in (-w["half_width"] - 5, w["half_width"] + 5)
                    for z in (-w["half_depth"], spec["thickness_mm"])])
    q = project(box @ pose["R"].T + pose["t"], f, size)
    pad = 9 * f / -pose["t"][2]
    x0, y0 = np.maximum(np.floor(q.min(0) - pad), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(q.max(0) + pad), size).astype(int)
    r = sc.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = *map(int, size), 100
    r.use_border = r.use_crop_to_border = True
    r.border_min_x, r.border_max_x = (x0 + .01) / size[0], (x1 + .01) / size[0]
    r.border_min_y, r.border_max_y = 1 - (y1 - .01) / size[1], 1 - (y0 - .01) / size[1]
    r.film_transparent = True
    r.image_settings.file_format, r.image_settings.color_depth, r.image_settings.color_mode = "OPEN_EXR", "32", "RGBA"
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
    os.unlink(path)
    rgba = px.reshape(ih, iw, 4)[::-1].copy()
    if (iw, ih) != (x1 - x0, y1 - y0):
        raise RuntimeError(f"render crop is {iw}x{ih}, expected {x1 - x0}x{y1 - y0}")
    cover = coverage(watch, f, size, np.array([x0, y0]), (ih, iw))
    return {"rgba": rgba, "origin": (int(x0), int(y0)), "cover": cover, "build_s": t1 - t0, "render_s": t2 - t1,
            "read_s": time.time() - t2}
