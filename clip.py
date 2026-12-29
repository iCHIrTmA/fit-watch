"""A 3 second looping video of the watch on a wrist that rocks gently, made from one still photo.

The arm is treated as a round shape: its skin slides as it turns, while its outline stays, and the whole arm sways a little
over a filled-in background. The watch is rendered in 3D at a number of angles; frames in between are blended.
"""
import subprocess
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

import agent
import composite
import wrist_pose as wp

FRAMES, FPS = 72, 24
ROCK = 9.0          # deg to each side
ANGLES = 19         # rendered positions
SAMPLES = 10
LONG = 1280         # px, long side of the photo while rendering
OUT = (720, 900)
LAMP_GAP = 20       # deg the lamp should keep from the direction the glass mirrors


class Stopped(Exception):
    """The caller no longer wants this video."""


def outline(mask, station, d):
    """Per pixel: position across the arm (-1..1) and half width there. Also the mask without narrow bumps on its edge,
    which are bits of background of a similar colour."""
    h, w = mask.shape
    n = np.array([-d[1], d[0]])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    s, q = (xx - station[0]) * d[0] + (yy - station[1]) * d[1], (xx - station[0]) * n[0] + (yy - station[1]) * n[1]
    b = np.round(s).astype(int)
    lo, m = b.min(), mask > 0
    b -= lo
    size = b.max() + 1
    a, z = np.full(size, np.inf), np.full(size, -np.inf)
    np.minimum.at(a, b[m], q[m])
    np.maximum.at(z, b[m], q[m])
    i = np.flatnonzero(np.isfinite(a))
    whole = np.ones(len(i), bool)  # sections with both edges inside the photo
    for e in (a[i] - 3, z[i] + 3):
        p = station + (i + lo)[:, None] * d + e[:, None] * n
        whole &= (p > 0).all(1) & (p < [w - 1, h - 1]).all(1)
    if whole.sum() < 100:
        raise ValueError("not enough of the arm is visible")
    i = i[whole]
    bar = np.ones((1, 151), np.uint8)

    def edge(v, sign):
        v = np.interp(np.arange(size), i, sign * v[i]).astype(np.float32)[None]
        return sign * cv2.GaussianBlur(cv2.morphologyEx(v, cv2.MORPH_OPEN, bar, borderType=cv2.BORDER_REPLICATE), (0, 0), 8)[0]
    a, z = edge(a, -1), edge(z, 1)
    mid, half = (a + z) / 2, (z - a) / 2
    u = (q - mid[b]) / half[b]
    return u, half[b], n, xx, yy, (m & (np.abs(u) <= 1.01)).astype(np.uint8)


def light(photo, pose, spec):
    """The photo's light, with the lamp where its reflection stays off the glass during the whole movement."""
    ends = [wp.retilt(pose, a) for a in (-ROCK, 0, ROCK)]
    best = None
    for p in ends:
        _, env, info = agent.prepare(photo, p, spec)
        gaps = []
        for q in ends:
            z, v = q["R"][:, 2], -q["t"] / np.linalg.norm(q["t"])
            gaps.append(np.degrees(np.arccos(np.clip(info["key_dir"] @ (2 * (z @ v) * z - v), -1, 1))))
        if best is None or min(gaps) > best[0]:
            best = min(gaps), env, info
        if best[0] >= LAMP_GAP:
            break
    return best[1:]


def make(photo, pose, spec, watch_dir, mp4, step=lambda done, total: None):
    """pose: from wrist_pose, with roll and position already corrected. step is called before every rendered angle and may
    wait, or raise Stopped."""
    moved = {k: pose[k] for k in ("tilt", "shift", "twist")}
    turn = lambda a: wp.retilt(pose, moved["tilt"] + a, moved["shift"], moved["twist"])
    pose_now = {**pose, "base_roll": pose["base_roll"] + moved["tilt"]}
    k = LONG / max(photo.shape[:2])
    plate = cv2.resize(photo, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    H, W = plate.shape[:2]
    env, info = light(photo, pose_now, spec)
    d, station = pose["geom"]["d"], pose["station"] * W / pose["size"][0]
    arm = (cv2.GaussianBlur(cv2.resize(pose["mask"] * 255, (W, H), interpolation=cv2.INTER_CUBIC), (0, 0), 1.5) > 127).astype(np.uint8)
    u, half, n, xx, yy, arm = outline(arm, station, d)

    # what is behind the arm's edges, for when it sways
    wide = cv2.dilate(arm, np.ones((13, 13), np.uint8))
    small = cv2.resize(plate, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    behind = cv2.inpaint(small, cv2.resize(wide, small.shape[1::-1], interpolation=cv2.INTER_NEAREST), 6, cv2.INPAINT_TELEA)
    a = cv2.GaussianBlur(wide.astype(np.float32), (0, 0), 2)[..., None]
    behind = (plate * (1 - a) + cv2.resize(behind, (W, H), interpolation=cv2.INTER_CUBIC) * a).astype(np.uint8)

    angles = ROCK * np.sin(np.linspace(-np.pi / 2, np.pi / 2, ANGLES))
    phi = np.arcsin(np.clip(u, -1, 1))
    skin_edge = cv2.GaussianBlur(cv2.erode(arm, np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 1)
    layers = []
    for i, angle in enumerate(angles):
        step(i, ANGLES)
        q = turn(angle)
        args = spec, str(watch_dir), {x: v for x, v in q.items() if x not in ("mask", "geom", "measured_wrist")}, env, info["skin"], (W, H), SAMPLES
        for attempt in (1, 2):
            try:
                out = agent.renderer.submit(*args).result(timeout=60)
                break
            except (BrokenProcessPool, TimeoutError):
                agent.renderer.reset()
                if attempt == 2:
                    raise
        slide = np.where(np.abs(u) <= 1, (np.sin(phi + np.radians(angle)) - np.sin(phi)) * half * .92, 0).astype(np.float32)
        slide = cv2.GaussianBlur(slide, (0, 0), 2)
        skin = cv2.remap(plate, (xx + slide * n[0]).astype(np.float32), (yy + slide * n[1]).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        img, alpha = composite.composite(skin, arm, out), skin_edge.copy()
        x, y = out["origin"]
        h, w = out["cover"].shape
        alpha[y:y + h, x:x + w] = np.maximum(alpha[y:y + h, x:x + w], out["cover"] / 255)
        layers.append(np.dstack([img, (alpha * 255).round().astype(np.uint8)]))
    step(ANGLES, ANGLES)

    r, z = spec["case_diameter_mm"] / 2 - .4, .65 * spec["thickness_mm"]
    ring = np.linspace(0, 2 * np.pi, 90)
    ref = np.array([(x, y, z) for x, y in ((-15, -15), (15, -15), (15, 15), (-15, 15))] + [(r * np.cos(t), r * np.sin(t), z) for t in ring])

    def dial(angle):
        q = turn(angle)
        return wp.project(ref @ q["R"].T + q["t"], q["f_px"] * W / q["size"][0], (W, H)).astype(np.float32)
    dials = [dial(a) for a in angles]

    watch = dials[ANGLES // 2][4:].mean(0)
    room = np.array(OUT) / 2 + 24
    zoom = max(1.0, *(2 * room / [W, H]))
    centre = np.clip(watch + d * 45 + [0, 30], room / zoom, np.array([W, H]) - room / zoom)
    elbow = station - d * 900
    part = Path(mp4).with_suffix(".part")
    ff = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{OUT[0]}x{OUT[1]}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4", str(part)],
                          stdin=subprocess.PIPE)
    try:
        for i in range(FRAMES):
            t = 2 * np.pi * i / FRAMES
            angle = ROCK * np.sin(t)
            j = int(np.clip(np.searchsorted(angles, angle) - 1, 0, ANGLES - 2))
            m = (angle - angles[j]) / (angles[j + 1] - angles[j])
            near = [layers[j].astype(np.float32), layers[j + 1].astype(np.float32)]
            L = near[0] * (1 - m) + near[1] * m
            # inside the case both neighbours are lined up on the dial before blending, so the print stays sharp
            here = dial(angle)
            x0, y0 = np.maximum(here[4:].min(0).astype(int) - 8, 0)
            x1, y1 = np.minimum(here[4:].max(0).astype(int) + 9, [W, H])
            to = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
            w0, w1 = (cv2.warpPerspective(X, to @ cv2.getPerspectiveTransform(Q[:4], here[:4]), (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_CUBIC,
                                          borderMode=cv2.BORDER_REPLICATE) for X, Q in zip(near, (dials[j], dials[j + 1])))
            inside = np.zeros((y1 - y0, x1 - x0), np.float32)
            cv2.fillPoly(inside, [((here[4:] - [x0, y0]) * 16).round().astype(np.int32)], 1, cv2.LINE_AA, 4)
            inside = cv2.GaussianBlur(inside, (0, 0), 1.5)[..., None]
            L[y0:y1, x0:x1] = L[y0:y1, x0:x1] * (1 - inside) + (w0 * (1 - m) + w1 * m) * inside

            L[..., 3:] = (L[..., 3:] / 255).clip(0, 1)
            L[..., :3] *= L[..., 3:]
            sway = np.vstack([cv2.getRotationMatrix2D(tuple(map(float, elbow)), .75 * np.sin(t - .5), 1 + .006 * np.sin(t - 1.1)), [0, 0, 1]])
            hold = np.array(OUT) / 2 - zoom * centre + [3 * np.sin(t + 1), 2.2 * np.cos(t)]  # a hand-held camera
            cam = np.array([[zoom, 0, hold[0]], [0, zoom, hold[1]]])
            front = cv2.warpAffine(L, cam @ sway, OUT, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            back = cv2.warpAffine(behind, cam, OUT, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            ff.stdin.write((front[..., :3] + back * (1 - front[..., 3:])).clip(0, 255).astype(np.uint8).tobytes())
        ff.stdin.close()
        if ff.wait(timeout=60):
            raise RuntimeError("the video could not be encoded")
        part.replace(mp4)
    finally:
        if ff.poll() is None:
            ff.kill()
        part.unlink(missing_ok=True)
    return mp4
