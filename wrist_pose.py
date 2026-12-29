"""Wrist photo -> camera intrinsics + watch pose + wrist proxy, with no coin or card.

    python wrist_pose.py photo.jpg [--wrist-cm 17.8] [--flat-mm 56]
    python wrist_pose.py --validate data/test/wrist/IMG_042*.jpeg --wrist-cm 17.8

Camera frame: X right, Y up, looking down -Z, mm. Watch frame: X -> hand, Y -> 12 o'clock, Z -> out of the dial.
Left wrist only. Roll = rotation about the forearm: 0 when the back of the wrist faces the camera,
positive when the thumb side comes into view.

  position and scale   outline of the arm + wrist measurements, exact perspective tangents to the wrist section
  direction            forearm axis in the image + a fixed slope away from the camera
  roll                 MediaPipe hand landmarks (optionally one Claude disc comparison, disc_roll.py) plus the visitor's tilt
"""
import argparse
import atexit
import os
import threading
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "3")
import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.optimize import least_squares

import disc_roll
import gateway

WORK = 1000          # long side used for analysis
FLAT_RATIO = .315    # flat wrist width / circumference
AVERAGE = 177.0      # mm around: mean of the 1,432 white men aged 25-40 in ANSUR II (US Army, 2012); 56 mm across by FLAT_RATIO
SLOPE = 18.0         # deg the forearm falls away from a phone held by its owner (measured on 3 coin photos)
EXPONENT, DEPTH_RATIO, SINK = 2.8, .74, .7  # section shape fitted to the 3 coin photos (one wrist)
GUESSED_ROLL = 15.0  # when the landmarks can't tell and the visitor wants the photo used anyway
EDGE_LOSS = 1.5      # mm: the outline's effective half width is a little under half the flat width
MODEL = Path(__file__).parent / "data/models/hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"


class PoseError(ValueError):
    """The photo cannot be used; the message is safe to show to the visitor.
    can_force: estimate(force=True) would still give a pose, with a guessed roll."""

    def __init__(self, message, can_force=False):
        super().__init__(message)
        self.can_force = can_force


# ---------- photo ----------

def load(path):
    """Upright RGB at full resolution, and the focal length in pixels."""
    im = Image.open(path)
    ex = im.getexif().get_ifd(0x8769)
    long_side = max(im.size)
    fl, eq = ex.get(37386), ex.get(41989)
    if "iPhone 14 back dual wide" in str(ex.get(42036, "")) and fl and abs(float(fl) - 5.7) < .1:
        f = 5.7 / 7.59 * long_side
    else:
        f = (float(eq) if eq else 26.0) / 36 * long_side
    return np.array(ImageOps.exif_transpose(im).convert("RGB")), f


def arm_mask(rgb):
    """Filled mask of the arm and hand at the given (small) size."""
    k = max(rgb.shape[:2]) / 1000
    el = lambda d: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(d * k) | 1,) * 2)
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    ch = cv2.GaussianBlur(lab[..., 1] + .5 * lab[..., 2], (0, 0), 1.2 * k)
    v = np.clip(ch * 8, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(v, 0, 255, cv2.THRESH_OTSU)
    raw = (v > .8 * otsu).astype(np.uint8)
    core = cv2.morphologyEx(raw, cv2.MORPH_OPEN, el(45))  # drops chair legs and other thin things
    n, lab_, st, _ = cv2.connectedComponentsWithStats(core)
    if n < 2:
        raise PoseError("No arm found in this photo.")
    core = (lab_ == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    if core.mean() < .04:
        raise PoseError("No arm found in this photo.")
    m = raw & cv2.dilate(core, el(13))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, el(15)), cv2.MORPH_OPEN, el(15))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(np.zeros_like(m), [max(cs, key=cv2.contourArea)], -1, 1, -1)


# ---------- outline ----------

def sections(mask, mu, d, step=4, hole=None):
    """Cross-sections perpendicular to d: rows of (s, edge-, edge+) in px, only where both edges are in the frame.
    hole = polygon to bridge with straight edges (used in testing, where a coin was painted out)."""
    h, w = mask.shape
    nrm = np.array([-d[1], d[0]])
    S, T = np.arange(-1000, 1000, step), np.arange(-400, 401)
    q = (mu + S[:, None, None] * d + T[None, :, None] * nrm).round().astype(int)
    ins = (q[..., 0] >= 1) & (q[..., 0] < w - 1) & (q[..., 1] >= 1) & (q[..., 1] < h - 1)
    v = np.zeros(ins.shape, bool)
    v[ins] = mask[q[..., 1][ins], q[..., 0][ins]] > 0
    out = []
    for i in range(len(S)):
        g = np.flatnonzero(np.diff(np.r_[0, v[i], 0]))
        if not len(g):
            continue
        j = np.argmax(g[1::2] - g[::2])  # longest run
        a, b = g[2 * j], g[2 * j + 1] - 1
        if b - a > 25 and a > 0 and b < len(T) - 1 and ins[i, a - 1] and ins[i, b + 1]:
            out.append((S[i], T[a], T[b]))
    out = np.array(out, float)
    if hole is not None and len(out):
        t = (hole - mu) @ d
        bad = (out[:, 0] > t.min() - 6) & (out[:, 0] < t.max() + 6)
        if (~bad).sum() > 10:
            for j in (1, 2):
                out[bad, j] = np.interp(out[bad, 0], out[~bad, 0], out[~bad, j])
    return out


def line(s, y):
    """Robust straight-line fit."""
    r = least_squares(lambda p: p[0] + p[1] * s - y, [np.median(y), 0], loss="soft_l1", f_scale=2)
    return r.x


def forearm(mask, wrist_mm, hand_xy, hole=None):
    """Forearm direction (toward the hand), the watch station, the half width there (px), and how much
    it grows per px toward the hand."""
    ys, xs = np.nonzero(mask)
    p = np.c_[xs, ys].astype(float)
    mu = p.mean(0)
    d = np.linalg.svd(p[::17] - mu, full_matrices=False)[2][0]
    if (np.asarray(hand_xy) - mu) @ d < 0:
        d = -d
    for _ in range(5):
        pr = sections(mask, mu, d, hole=hole)
        if len(pr) < 25:
            raise PoseError("Not enough of the forearm is visible.")
        w = np.convolve(np.pad(pr[:, 2] - pr[:, 1], 5, "edge"), np.ones(11) / 11, "valid")
        # wrist = narrowest place before the hand widens again
        low = np.minimum.accumulate(w)
        grown = np.flatnonzero(w > 1.07 * low)
        end = grown[0] if len(grown) else len(w) - 1
        neck = int(np.argmin(w[:end + 1]))
        end = neck + int(np.argmax(w[neck:end + 1] > 1.035 * w[neck])) if len(grown) else end
        mm = w[neck] / wrist_mm  # px per mm, rough
        station = pr[end, 0] - 38 * mm  # the case sits just above the wrist bone
        near = (pr[:, 0] > station - 55 * mm) & (pr[:, 0] < station + 18 * mm)
        if near.sum() < 10:
            raise PoseError("Please leave more of the forearm in the photo.")
        s = pr[near, 0] - station
        a, b = line(s, pr[near, 1]), line(s, pr[near, 2])
        nrm = np.array([-d[1], d[0]])
        mid, slope = (a + b) / 2
        mu = mu + station * d + mid * nrm
        d = d + slope * nrm
        d /= np.linalg.norm(d)
    return d, mu, (b[0] - a[0]) / 2, (b[1] - a[1]) / 2


# ---------- roll ----------

_local = threading.local()  # a landmarker is not thread-safe


def landmarker():
    if not hasattr(_local, "landmarker"):
        from mediapipe.tasks.python import BaseOptions, vision
        if not MODEL.exists():
            MODEL.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(MODEL_URL, MODEL)
        _local.landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL)), num_hands=1,
            min_hand_detection_confidence=.05, min_hand_presence_confidence=.05))
        atexit.register(_local.landmarker.close)
    return _local.landmarker


def hand_votes(small, angle):
    """Detections over padded and rotated copies: the hand is usually cut off by the frame, and MediaPipe
    only finds it with a wide border. Returns [(is_left, wrist_xy, 3x3 points wrist/index/pinky)]."""
    import mediapipe as mp
    votes = []
    for pad in (450, 600, 750, 900):
        for fill in (cv2.BORDER_CONSTANT, cv2.BORDER_REPLICATE):
            for rot in (0, -angle, 90 - angle):
                o = pad // 2
                c = cv2.copyMakeBorder(small, o, o, o, pad, fill, value=(170, 165, 155))
                h, w = c.shape[:2]
                M = cv2.getRotationMatrix2D((w / 2, h / 2), rot, 1)
                c = cv2.warpAffine(c, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
                r = landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(c)))
                if not r.hand_landmarks:
                    continue
                Mi = cv2.invertAffineTransform(M)
                q = np.array([[r.hand_landmarks[0][i].x * w, r.hand_landmarks[0][i].y * h] for i in (0, 9)]) @ Mi[:, :2].T + Mi[:, 2] - o
                W = np.array([[l.x, -l.y, -l.z] for l in r.hand_world_landmarks[0]])[[0, 5, 17]]
                t = np.radians(-rot)
                R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
                votes.append((r.handedness[0][0].category_name == "Left", q, W @ R.T))
    return votes


def frame(axis, view):
    """v = part of the view direction perpendicular to the arm (roll 0), u = where positive roll leans."""
    v = view - axis * (view @ axis)
    v /= np.linalg.norm(v)
    return v, np.cross(v, axis)


def roll_from_votes(votes, axis, view):
    """Median hand roll. A left hand seen from the back reads as 'Left'; if no crop does, the back is hidden."""
    v, u = frame(axis, view)
    rolls = []
    for left, _, (w, i, p) in votes:
        n = np.cross(i - w, p - w)
        a = np.degrees(np.arctan2(n @ u, n @ v))
        if left and abs(a) < 90:
            rolls.append(a)
    if len(rolls) < 2:
        raise PoseError("The back of the wrist doesn't seem to be visible in this photo.", can_force=True)
    return float(np.clip(np.median(rolls), -15, 75)), float(np.std(rolls)), len(rolls)


# ---------- pose ----------

def section_curve(a, b, n=EXPONENT, m=720):
    t = np.linspace(0, 2 * np.pi, m, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    return np.c_[a * np.sign(c) * np.abs(c) ** (2 / n), b * np.sign(s) * np.abs(s) ** (2 / n)]


def wrist_size(circumference_mm=None, flat_mm=None):
    """Half width, half depth (mm) and what they came from."""
    source = "flat width" if flat_mm else "circumference" if circumference_mm else "adult average"
    a = (flat_mm or FLAT_RATIO * (circumference_mm or AVERAGE)) / 2 - EDGE_LOSS
    return a, DEPTH_RATIO * a, source


def solve(axis, Z, station, half_px, d, f, c, a, b):
    """Place the wrist section so that its outline touches both observed edges. Returns the section centre."""
    Y = np.cross(Z, axis)
    pts = section_curve(a, b)
    P0 = pts[:, :1] * Y + pts[:, 1:] * Z
    nrm = np.array([-d[1], d[0]])
    ray = lambda q: np.array([(q[0] - c[0]) / f, -(q[1] - c[1]) / f, -1])
    N = np.cross(ray(station), ray(station + 100 * nrm))  # plane through the camera and the station's cross line

    def edges(x):
        C = x[1] * ray(station + x[0] * nrm)
        P = C + P0
        P = P - np.outer(P @ N / (axis @ N), axis)
        q = np.c_[c[0] - f * P[:, 0] / P[:, 2], c[1] + f * P[:, 1] / P[:, 2]]
        t = (q - station) @ nrm
        return np.array([t.min() + half_px, t.max() - half_px])

    r = least_squares(edges, [0, f * a / half_px], x_scale=[half_px, 100])
    return r.x[1] * ray(station + r.x[0] * nrm)


def estimate(rgb, f, circumference_mm=None, flat_mm=None, disc_pick=False, roll=None, hole=None, tilt=0.0, force=False):
    """Pose for one photo. rgb and f at the same (any) resolution; image points in the result use that resolution.

    tilt (deg) is the visitor's correction, added to the roll; retilt() changes it afterwards.
    force: accept a photo whose back of the wrist was not recognised, with GUESSED_ROLL.
    """
    t0 = time.time()
    h, w = rgb.shape[:2]
    k = WORK / max(h, w)
    small = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    mask = arm_mask(small)
    a, b, source = wrist_size(circumference_mm, flat_mm)

    ys, xs = np.nonzero(mask)
    if len(xs) < 5000:
        raise PoseError("No arm found in this photo.")
    p = np.c_[xs, ys].astype(float)
    d0 = np.linalg.svd(p[::17] - p.mean(0), full_matrices=False)[2][0]
    d0 *= np.sign(d0[0]) or 1
    votes = hand_votes(small, np.degrees(np.arctan2(-d0[1], d0[0])))
    if not votes:
        raise PoseError("No hand found. Please keep part of the hand in the photo.")
    hand = np.median([q[1] for _, q, _ in votes], axis=0)
    d, station, half_px, taper = forearm(mask, 2 * a, hand, None if hole is None else hole * k)

    fs, c = f * k, np.array([w, h]) * k / 2
    along = np.array([d[0], -d[1], 0])
    view = np.array([-(station[0] - c[0]) / fs, (station[1] - c[1]) / fs, 1.0])
    view /= np.linalg.norm(view)
    axis = along * np.cos(np.radians(SLOPE)) - np.array([0, 0, 1]) * np.sin(np.radians(SLOPE))
    pose = {"f_px": f, "size": (w, h), "scale_source": source, "station": station / k, "mask": mask, "half_px": half_px / k,
            "wrist": {"half_width": a, "half_depth": b, "exponent": EXPONENT, "sink": SINK, "strap_gap": .4},
            "geom": dict(taper=taper, axis=axis, view=view, station=station, half_px=half_px, d=d, f=fs, c=c)}
    how = "given"
    if roll is None:
        try:
            roll, pose["hand_spread"], pose["hand_votes"] = roll_from_votes(votes, axis, view)
            how = "hand landmarks"
        except PoseError:
            if not force:
                raise
            roll, how = GUESSED_ROLL, "guess"
        if disc_pick:
            try:
                roll, how = disc_roll.estimate_roll(rgb, lambda r: retilt({**pose, "base_roll": r}, 0)), "claude disc"
            except (gateway.GatewayError, OSError) as e:
                pose["vision_error"] = str(e)[:160]
    pose.update(base_roll=float(roll), roll_source=how)
    pose = retilt(pose, tilt)
    pose["seconds"] = time.time() - t0
    return pose


def retilt(pose, tilt, shift=0.0, twist=0.0):
    """The same pose with the visitor's corrections (fast: no photo analysis).

    tilt (deg) turns the watch around the wrist, shift (mm) moves it along the arm, + toward the hand,
    twist (deg) turns it on the skin, + counter-clockwise as seen from outside.
    """
    g = pose["geom"]
    w = pose.get("measured_wrist") or pose["wrist"]
    a, b = w["half_width"], w["half_depth"]
    roll = float(np.clip(pose["base_roll"] + tilt, -85, 85))
    v, u = frame(g["axis"], g["view"])
    Z = np.cos(np.radians(roll)) * v + np.sin(np.radians(roll)) * u
    C = solve(g["axis"], Z, g["station"], g["half_px"], g["d"], g["f"], g["c"], a, b)
    if shift:
        # the arm gets thicker or thinner along the way: keep its real thickness there, so the strap still meets its edges
        C2 = C + g["axis"] * shift
        along = (project(C2, g["f"], 2 * g["c"])[0] - project(C, g["f"], 2 * g["c"])[0]) @ g["d"]
        k = float(np.clip((g["half_px"] + g["taper"] * along) / g["half_px"] * C2[2] / C[2], .8, 1.35))
        C, a, b = C2, round(a * k, 2), round(b * k, 2)
    R = np.c_[g["axis"], np.cross(Z, g["axis"]), Z]
    if twist:
        c, s = np.cos(np.radians(twist)), np.sin(np.radians(twist))
        R = R @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    t = C + Z * (b - w["sink"])
    return {**pose, "R": R, "t": t, "roll": roll, "tilt": float(tilt), "shift": float(shift), "twist": float(twist),
            "measured_wrist": w, "wrist": {**w, "half_width": a, "half_depth": b}, "px_per_mm": pose["f_px"] / -t[2]}


def project(P, f, size):
    P = np.atleast_2d(P)
    return np.c_[size[0] / 2 - f * P[:, 0] / P[:, 2], size[1] / 2 + f * P[:, 1] / P[:, 2]]


def crop_box(spec, pose, size):
    """Pixel box (x0, y0, x1, y1) around the visible part of the watch and strap, plus room for the shadow."""
    f, size = pose["f_px"] * size[0] / pose["size"][0], np.asarray(size)
    w, half = pose["wrist"], spec["case_diameter_mm"] / 2
    box = np.array([(x, y, z) for x in (-half, half + 4) for y in (-w["half_width"] - 5, w["half_width"] + 5)
                    for z in (-w["half_depth"], spec["thickness_mm"])])
    q = project(box @ pose["R"].T + pose["t"], f, size)
    pad = 9 * f / -pose["t"][2]
    lo, hi = np.maximum(np.floor(q.min(0) - pad), 0), np.minimum(np.ceil(q.max(0) + pad), size)
    if (hi - lo).min() < 40:
        raise RuntimeError("the watch falls outside the photo")
    return *lo.astype(int), *hi.astype(int)


def validate(path, circ, flat, disc_pick=False, roll=None):
    """Compare with the 24 mm coin. The coin is found first and painted out before the estimate."""
    from coin_truth import find_coin, remove_coin
    rgb, f = load(path)
    h, w = rgb.shape[:2]
    coin = find_coin(rgb, f, (w / 2, h / 2))
    if coin is None:
        raise SystemExit(f"{path}: no coin found")
    hole = coin["face"]
    hole = np.r_[hole, hole + [0, .25 * np.ptp(hole[:, 0])]]
    p = estimate(remove_coin(rgb, coin), f, circ, flat, disc_pick, roll, hole)
    n, Z = coin["normal"], p["R"][:, 2]
    top = p["t"] + Z * SINK
    ray = coin["centre"] / np.linalg.norm(coin["centre"])
    depth = -(ray * (top @ Z) / (ray @ Z))[2]
    true = f / -coin["centre"][2]
    v, u = frame(p["R"][:, 0], -ray)
    return {"scale_true": true, "scale_est": f / depth, "scale_err_pct": 100 * (f / depth / true - 1),
            "tilt_err_deg": float(np.degrees(np.arccos(np.clip(n @ Z, -1, 1)))),
            "roll_true": float(np.degrees(np.arctan2(n @ u, n @ v))), "pose": p, "coin": coin, "rgb": rgb}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--wrist-cm", type=float)
    ap.add_argument("--flat-mm", type=float)
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--disc-pick", action="store_true", help="roll from one Claude disc comparison")
    a = ap.parse_args()
    circ = a.wrist_cm * 10 if a.wrist_cm else None
    for path in a.photos:
        name = Path(path).stem
        try:
            if a.validate:
                r = validate(path, circ, a.flat_mm, a.disc_pick)
                p = r["pose"]
                ok = lambda x, lim: "ok" if abs(x) <= lim else "MISS"
                print(f"{name}: scale {r['scale_est']:.2f} vs {r['scale_true']:.2f} px/mm = {r['scale_err_pct']:+.1f}% "
                      f"[{ok(r['scale_err_pct'], 5)}]   tilt error {r['tilt_err_deg']:.1f} deg [{ok(r['tilt_err_deg'], 10)}]   "
                      f"roll {p['roll']:.0f} vs {r['roll_true']:.0f} ({p['roll_source']})")
            else:
                rgb, f = load(path)
                p = estimate(rgb, f, circ, a.flat_mm, a.disc_pick)
                print(f"{name}: {p['px_per_mm']:.2f} px/mm, distance {-p['t'][2]:.0f} mm, roll {p['roll']:.0f} "
                      f"({p['roll_source']}), {p['seconds']:.1f}s")
            if p.get("vision_error"):
                print("   vision unavailable:", p["vision_error"][:110])
        except PoseError as e:
            print(f"{name}: rejected - {e}")
