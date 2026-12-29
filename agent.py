"""One order from start to end: photos -> poses -> renders -> 10 finished images.

Blender lives in a separate process that stays alive between orders. This process must never import bpy.
"""
import multiprocessing as mp
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import cv2
import numpy as np
import pillow_heif
from PIL import Image

import composite
import lighting
import gateway
import wrist_pose

pillow_heif.register_heif_opener()

LONG = 2016      # long side of a finished image
SMALL = 1400     # smaller photos are enlarged to this
SMALL_WRIST = .15  # wrist width / long side of the photo, below which the photo is cropped to the arm
CROP = 700       # px, longest side of the rendered watch crop; closer photos are scaled down to it
IMAGES = 10
# close-ups: (width in mm, shift toward the hand in mm, shift toward 12 o'clock in mm, height / width, arm horizontal)
CLOSEUPS = [(72, 2, 0, 1, True), (100, 8, 0, 1.25, False), (62, 0, 2, 1, False), (125, 18, 0, .75, True), (84, 0, -4, 1.25, True),
            (110, -8, 0, 1, False), (66, 10, 0, 1, True), (135, 10, 0, 1.25, False), (90, -6, 4, .75, True)]


# ---------- photos ----------

def load_photo(path):
    """Upright photo scaled to the output size, with its focal length."""
    return fit_size(*wrist_pose.load(path))


def fit_size(rgb, f):
    """Large photos are scaled down to the output size; small ones up, so the watch on them can still be drawn sharply."""
    long = max(rgb.shape[:2])
    k = LONG / long if long > LONG else min(4, SMALL / long) if long < SMALL else 1
    if k != 1:
        rgb = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    return rgb, f * k


def closer(path, pose, circumference_mm, flat_mm):
    """When the wrist is a small part of the photo (a mirror picture, a whole arm): the part around it at full resolution, measured again."""
    full, f = wrist_pose.load(path)
    k = max(full.shape[:2]) / max(pose["size"])
    at = wrist_pose.where(pose)
    c, size = pose["station"] * k, 2 * pose["half_px"] * k * 6.5
    H, W = full.shape[:2]
    w, h = (min(W, size), min(H, size * 1.25)) if H > W else (min(W, size * 1.25), min(H, size))
    x, y = np.clip(c - [w / 2, h / 2], 0, [W - w, H - h]).astype(int)
    part = full[y:y + int(h), x:x + int(w)]
    rgb, f2 = fit_size(part, f)
    s = rgb.shape[1] / part.shape[1]
    at |= {n: (at[n] * k - [x, y]) * s for n in ("edge_a", "edge_b", "hand")}
    try:  # a second look at the enlarged part is more exact
        z = min(1, 1000 / max(rgb.shape[:2]))
        near = wrist_pose.point_out(cv2.resize(rgb, None, fx=z, fy=z, interpolation=cv2.INTER_AREA))
        near = {n: v / z if isinstance(v, np.ndarray) else v for n, v in near.items()}
        off = np.linalg.norm((near["edge_a"] + near["edge_b"] - at["edge_a"] - at["edge_b"]) / 2)
        if off < 2 * np.linalg.norm(at["edge_a"] - at["edge_b"]):  # still the same wrist
            at = near | {"arm": at["arm"]}
    except (wrist_pose.PoseError, gateway.GatewayError, OSError):
        pass
    return rgb, f2, wrist_pose.estimate(rgb, f2, circumference_mm, flat_mm, at=at)


_analysts = ThreadPoolExecutor(4, "pose")


def analyse(paths, circumference_mm=None, flat_mm=None, each=None, **kw):
    """[(photo, focal, pose or PoseError)] in order; each(i, result) is called as they finish."""
    def one(i):
        try:
            rgb, f = load_photo(paths[i])
            try:
                pose = wrist_pose.estimate(rgb, f, circumference_mm, flat_mm, **kw)
                r = rgb, f, pose
                if 2 * pose["half_px"] < SMALL_WRIST * max(pose["size"]):
                    r = closer(paths[i], pose, circumference_mm, flat_mm)
            except wrist_pose.PoseError as e:
                r = rgb, f, e
        except Exception as e:
            print(f"photo {i + 1} failed: {type(e).__name__}: {e}")
            r = None, None, wrist_pose.PoseError("This photo could not be read.")
        if each:
            each(i, r)
        return r
    return list(_analysts.map(one, range(len(paths))))


# ---------- rendering ----------

def _worker_start():
    server = os.getppid()

    def watch():  # a stopped server would otherwise leave this process, and its memory, behind
        while os.getppid() == server:
            time.sleep(2)
        os._exit(0)
    threading.Thread(target=watch, daemon=True).start()
    import render_worker
    render_worker.warm()


def _worker_render(*args):
    import render_worker
    return render_worker.render(*args)


def _worker_design(*args):
    import render_worker
    return render_worker.design(*args)


class Renderer:
    """Owns the Blender process and replaces it if it dies."""

    def __init__(self):
        self.lock = threading.Lock()
        self.pool = None

    def start(self):
        with self.lock:
            if self.pool is None:
                self.pool = ProcessPoolExecutor(1, mp.get_context("spawn"), _worker_start)
                self.pool.submit(int)
            return self.pool

    def submit(self, *args):
        return self.start().submit(_worker_render, *args)

    def design(self, spec, watch_dir, png):
        """Draw the design picture, once more with a fresh process if Blender died."""
        for attempt in (1, 2):
            try:
                return self.start().submit(_worker_design, spec, str(watch_dir), str(png)).result(timeout=90)
            except (BrokenProcessPool, TimeoutError):
                self.reset()
                if attempt == 2:
                    raise

    def reset(self):
        with self.lock:
            if self.pool:
                self.pool.shutdown(wait=False, cancel_futures=True)
            self.pool = None


renderer = Renderer()


def prepare(rgb, pose, spec):
    """Everything the render needs: plate, light, sizes."""
    size = rgb.shape[1::-1]
    x0, y0, x1, y1 = wrist_pose.crop_box(spec, pose, size)
    k = min(1, CROP / max(x1 - x0, y1 - y0))
    plate = rgb if k == 1 else cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    env, light = lighting.environment(plate, pose)
    return plate, env, light


def finish(plate, pose, out):
    size = plate.shape[1::-1]
    arm = cv2.GaussianBlur(cv2.resize(pose["mask"] * 255, size, interpolation=cv2.INTER_CUBIC), (0, 0), 1.5) > 127
    return composite.composite(plate, arm.astype(np.uint8), out)


def closeup(img, pose, view):
    """A crop of a finished image, or None when it would reach outside the photo."""
    width, hand, up, aspect, level = view
    H, W = img.shape[:2]
    k = W / pose["size"][0]
    mm = pose["px_per_mm"] * k
    R = pose["R"]
    c = wrist_pose.project(pose["t"] + R @ [hand, up, 5], pose["f_px"] * k, (W, H))[0]
    w, h = width * mm, width * mm * aspect
    a = np.degrees(np.arctan2(-R[1, 0], R[0, 0])) if level else 0
    t = np.radians(a)
    ex, ey = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
    reach = np.abs(ex) * w / 2 + np.abs(ey) * h / 2
    if (2 * reach > [W, H]).any():
        return None
    c = np.clip(c, reach, np.array([W, H]) - reach)
    s = max(1, 1080 / w)
    M = np.float32([[ex[0] * s, ex[1] * s, w * s / 2 - s * (ex @ c)], [ey[0] * s, ey[1] * s, h * s / 2 - s * (ey @ c)]])
    return cv2.warpAffine(img, M, (round(w * s), round(h * s)), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT)


def render_order(photos, spec, watch_dir, out_dir, each=None, total=IMAGES, samples=32):
    """photos: [(rgb, pose)]. Writes 01.jpg... and returns ([file names], timings). each(name) is called per finished image."""
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    T = {k: 0.0 for k in ("lighting", "scene build", "render", "read back", "composite", "close-ups", "save")}
    guard = threading.Lock()

    def add(name, t):
        with guard:
            T[name] += time.time() - t

    def save(img, name):
        t = time.time()
        Image.fromarray(img).save(out_dir / name, quality=93, subsampling=0)
        add("save", t)
        if each:
            each(name)
        return name

    def light(p):
        t = time.time()
        r = prepare(*p, spec)
        add("lighting", t)
        return r

    def finalise(i, plate, pose, out):
        t = time.time()
        img = finish(plate, pose, out)
        add("composite", t)
        return img, save(img, f"{i + 1:02d}.jpg")

    with ThreadPoolExecutor(2) as ex:
        lit = [ex.submit(light, p) for p in photos]
        done = []
        for i, ((_, pose), l) in enumerate(zip(photos, lit)):
            plate, env, info = l.result()
            args = spec, str(watch_dir), {k: v for k, v in pose.items() if k not in ("mask", "geom")}, env, info["skin"], plate.shape[1::-1], samples
            for attempt in (1, 2):
                try:
                    out = renderer.submit(*args).result(timeout=120)
                    break
                except (BrokenProcessPool, TimeoutError):
                    renderer.reset()
                    if attempt == 2:
                        raise
            for k, n in (("build_s", "scene build"), ("render_s", "render"), ("read_s", "read back")):
                T[n] += out[k]
            done.append(ex.submit(finalise, i, plate, pose, out))
        done = [d.result() for d in done]

    names = [n for _, n in done]
    t = time.time()
    for view in CLOSEUPS:
        for (img, _), (_, pose) in zip(done, photos):
            if len(names) >= total:
                break
            c = closeup(img, pose, view)
            if c is not None:
                names.append(save(c, f"{len(names) + 1:02d}.jpg"))
    add("close-ups", t)
    T["total"] = time.time() - t0
    return names, T
