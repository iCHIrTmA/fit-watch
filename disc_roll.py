"""Wrist roll by comparison: draw a watch-sized disc on the wrist at several rolls and let Claude pick the one lying flat.

    python disc_roll.py data/test/wrist/IMG_042*.jpeg --wrist-cm 17.8     test against the 24 mm coin

Optional (wrist_pose.estimate(disc_pick=True), run_order.py --disc-pick): one pick per photo replaces the hand-landmark
roll. A single pick scatters by about 16 deg, so the visitor's tilt setting matters either way.
"""
import argparse
import base64
import string
from pathlib import Path

import cv2
import numpy as np

import gateway

RADIUS, THICK = 19.0, 5.0   # mm, roughly a watch head
CANDIDATES = (-15, 0, 15, 30, 45, 60, 75)

PROMPT = """Each picture shows the same photo of a person's LEFT forearm (hand toward the right) with a computer-drawn grey \
disc, 5 mm thick like a watch without its strap, placed on the back of the wrist. Only the disc's tilt around the forearm \
differs. In exactly one picture the disc rests flat on the back (dorsal side) of the wrist: its underside is parallel to the \
broad flat dorsal surface, as a real coin or watch would lie. In the others it is tipped, with one side sinking into the arm \
and the other floating off it, or it sits on the thumb-side edge.

First work out how the dorsal surface is turned, from the ulnar bump, the back of the hand, the thumb base and where the \
skin curves away. Then compare all the pictures. Do not assume the disc facing the camera is right: the wrist is often \
turned well away from the camera. best = the letter that fits, second = the next closest."""


def draw(rgb, pose, shift=0.0, radius=RADIUS):
    """Paint the disc into a copy of rgb. shift moves it along the forearm (mm, + toward the hand)."""
    R, f = pose["R"], pose["f_px"]
    h, w = rgb.shape[:2]
    t = np.linspace(0, 2 * np.pi, 181)[:-1]
    ring = np.c_[shift + radius * np.cos(t), radius * np.sin(t)]
    S = 8

    def pts(r, z):
        P = np.c_[shift + (ring[:, 0] - shift) * r, ring[:, 1] * r, np.full(len(t), z)] @ R.T + pose["t"]
        return np.c_[w / 2 - f * P[:, 0] / P[:, 2], h / 2 + f * P[:, 1] / P[:, 2]]

    out = rgb.copy()
    fill = lambda q, col: cv2.fillPoly(out, [np.round(q * S).astype(np.int32)], col, cv2.LINE_AA, 3)
    low, top = pts(1, 0), pts(1, THICK)
    fill(cv2.convexHull(np.r_[low, top].astype(np.float32))[:, 0], (70, 72, 78))
    fill(top, (205, 207, 212))
    line = max(1, round(w / 900))
    for r in (.93, .5):
        cv2.polylines(out, [np.round(pts(r, THICK) * S).astype(np.int32)], True, (120, 122, 128), line, cv2.LINE_AA, 3)
    return out


def crop_view(rgb, pose, width=560):
    """Arm turned horizontal, cropped around the watch position. Returns the image."""
    d = pose["R"][:, 0]
    k = pose["px_per_mm"]
    s = width / (150 * k)
    M = cv2.getRotationMatrix2D(tuple(map(float, pose["station"])), float(np.degrees(np.arctan2(-d[1], d[0]))), s)
    M[:, 2] += np.array([width * .42, width * .4]) - pose["station"]
    return cv2.warpAffine(rgb, M, (width, int(width * .8)), flags=cv2.INTER_AREA, borderValue=(170, 165, 155))


def view_matrix(pose, width):
    """Photo -> preview picture: arm level, 150 mm across, always framed on the measured spot so it doesn't move with the watch."""
    d = pose["geom"]["d"] * (-1 if pose.get("arm") == "right" else 1)  # the watch is upright in the picture
    k = pose["half_px"] / (pose.get("measured_wrist") or pose["wrist"])["half_width"]
    M = cv2.getRotationMatrix2D(tuple(map(float, pose["station"])), float(np.degrees(np.arctan2(d[1], d[0]))), width / (150 * k))
    M[:, 2] += np.array([width * .45, width * .4]) - pose["station"]
    return M


def draw_watch(rgb, pose, width=720, spec=None, cut=None):
    """Quick picture of the watch in place: the drawn design (cut = its picture without background and where its millimetres
    are), or a plain disc while there is none, with a strap around the arm."""
    spec = spec or {"case_diameter_mm": 2 * RADIUS, "lug_to_lug_mm": 47, "lug_width_mm": 20, "thickness_mm": 9}
    M, size = view_matrix(pose, width), (width, int(width * .8))
    out = cv2.warpAffine(rgb, M, size, flags=cv2.INTER_AREA if M[0, 0] < 1 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    R, t, f, w = pose["R"], pose["t"], pose["f_px"], pose["wrist"]
    (W, H), S = pose["size"], 16

    def px(P):
        P = np.atleast_2d(P) @ R.T + t
        return np.c_[W / 2 - f * P[:, 0] / P[:, 2], H / 2 + f * P[:, 1] / P[:, 2]] @ M[:, :2].T + M[:, 2]
    fill = lambda im, q, col: cv2.fillPoly(im, [np.round(q * S).astype(np.int32)], col, cv2.LINE_AA, 4)
    r, half, lug, thick = spec["case_diameter_mm"] / 2, spec["lug_to_lug_mm"] / 2, spec["lug_width_mm"] / 2, spec["thickness_mm"]
    ring = np.linspace(0, 2 * np.pi, 121)[:-1]
    circle = lambda r, z: np.c_[r * np.cos(ring), r * np.sin(ring), np.full(120, z)]
    grid = np.array([[x, y] for x in (-20, 20) for y in (-20, 20)], np.float32)

    strap = np.array([92, 92, 96.0])
    colour = (spec.get("strap") or {}).get("hex")
    if colour:
        strap = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], float)
    if cut:
        pic, plane, z = cut  # RGBA, 3x3 matrix mm -> picture, height of that plane
        ends = [(plane @ [x, s * (half + 1.5), 1]) for x in np.linspace(-lug * .6, lug * .6, 9) for s in (-1, 1)]
        ends = np.array([pic[int(np.clip(q[1] / q[2], 0, pic.shape[0] - 1)), int(np.clip(q[0] / q[2], 0, pic.shape[1] - 1))] for q in ends])
        if not colour and (ends[:, 3] > 200).sum() > 3:
            strap = np.median(ends[ends[:, 3] > 200, :3], axis=0)

    # soft shadow on the skin
    sh = np.zeros(size[::-1], np.float32)
    cv2.fillPoly(sh, [np.round(px(circle(r + 1.5, 0) - [0, 1.5, 0]) * S).astype(np.int32)], 1, cv2.LINE_AA, 4)
    sh = cv2.GaussianBlur(sh, (0, 0), width / 120)[..., None]
    out = (out * (1 - .45 * sh)).astype(np.uint8)

    # strap: from the lugs down onto the wrist and around it, as far as the camera sees
    from wrist_pose import section_curve
    c = section_curve(w["half_width"] + 2, w["half_depth"] + 2, w["exponent"], 360) + [0, w["sink"] - w["half_depth"]]
    n = np.roll(c, -1, 0) - np.roll(c, 1, 0)
    n = np.c_[n[:, 1], -n[:, 0]] / np.linalg.norm(n, axis=1)[:, None]
    for s in (-1, 1):
        o = np.flatnonzero((c[:, 0] * s > min(half - 1, w["half_width"] - 2)) | ((c[:, 1] < -w["half_depth"]) & (c[:, 0] * s > 0)))
        o = o[np.argsort(-c[o, 1])]
        path = np.r_[[[s * (half - 3), .3 * thick]], c[o]]
        nor = np.r_[[[0, 1]], n[o]]
        for i in range(len(path) - 1):
            P = np.array([[x, *path[i + k]] for x, k in ((-lug, 0), (lug, 0), (lug, 1), (-lug, 1))])
            N = R @ [0, *nor[i]]
            face = N @ (-(R @ P.mean(0) + t)) / np.linalg.norm(R @ P.mean(0) + t)
            if face > .02:
                fill(out, px(P), tuple(map(float, strap * (.55 + .45 * face))))

    low, top = px(circle(r * .97, .12 * thick)), px(circle(r, .7 * thick))
    fill(out, cv2.convexHull(np.r_[low, top].astype(np.float32))[:, 0], (96, 97, 101) if cut else (70, 72, 78))
    if cut:
        to = cv2.getPerspectiveTransform(grid, px(np.c_[grid, np.full(4, z)]).astype(np.float32))
        T = to @ np.linalg.inv(plane)
        a = pic.astype(np.float32) / 255
        yy = np.mgrid[0:pic.shape[0], 0:pic.shape[1]][::-1].reshape(2, -1)
        mm = np.linalg.inv(plane) @ np.r_[yy, np.ones((1, yy.shape[1]))]
        alpha = a[..., 3] * (np.abs(mm[1] / mm[2]) < half + .3).reshape(pic.shape[:2])
        a = np.dstack([a[..., :3] * alpha[..., None], alpha]).astype(np.float32)
        k = max(np.sqrt(abs(np.linalg.det(T[:2, :2]))), .2)
        if k < .8:
            a = cv2.GaussianBlur(a, (0, 0), .4 / k)
        a = cv2.warpPerspective(a, T, size, flags=cv2.INTER_LINEAR)
        out = (out * (1 - a[..., 3:]) + 255 * a[..., :3]).clip(0, 255).astype(np.uint8)
    else:
        fill(out, top, (205, 207, 212))
        for q in (.93, .5):
            cv2.polylines(out, [np.round(px(circle(r * q, .7 * thick)) * S).astype(np.int32)], True, (120, 122, 128), 1, cv2.LINE_AA, 4)
    return out


def pictures(rgb, pose_at, rolls, shift=0.0):
    """pose_at(roll) -> pose. All views share the crop of the middle candidate."""
    return [draw_watch(rgb, pose_at(r), 640) for r in rolls]


def ask(images, rolls, rng, **kw):
    """One comparison in shuffled order. Returns (best roll, second roll, evidence)."""
    order = rng.permutation(len(rolls))
    names = string.ascii_uppercase[:len(rolls)]
    content = []
    for n, i in zip(names, order):
        jpg = cv2.imencode(".jpg", images[i][..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
        content += [{"type": "text", "text": f"Picture {n}"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                 "data": base64.b64encode(jpg).decode()}}]
    pick = {"type": "string", "enum": list(names)}
    schema = {"type": "object", "additionalProperties": False, "required": ["evidence", "best", "second"],
              "properties": {"evidence": {"type": "string"}, "best": pick, "second": pick}}
    r = gateway.claude(content + [{"type": "text", "text": PROMPT}], schema=schema, max_tokens=8000,
                       **{"timeout": 60, **kw})
    at = lambda x: rolls[order[names.index(x)]]
    return at(r["best"]), at(r["second"]), r["evidence"]


def estimate_roll(rgb, pose_at, timeout=15):
    """One comparison in shuffled order -> roll."""
    try:
        return ask(pictures(rgb, pose_at, CANDIDATES), CANDIDATES, np.random.default_rng(), effort="low", timeout=timeout)[0]
    except (KeyError, ValueError) as e:
        raise gateway.GatewayError(f"unusable disc comparison: {e}")


def test(path, circ, control):
    from wrist_pose import validate
    v = validate(path, circ, None, True)
    if v["pose"]["roll_source"] != "claude disc":
        raise SystemExit(v["pose"].get("vision_error"))
    print(Path(path).stem)
    for name, roll in (("one pick", v["pose"]["roll"]), (f"always {control:.0f}", control)):
        v = validate(path, circ, None, False, roll)
        print(f"   {name:13s} roll {roll:3.0f} vs {v['roll_true']:.0f}   scale {v['scale_err_pct']:+.1f}%   "
              f"tilt error {v['tilt_err_deg']:.1f} deg")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--wrist-cm", type=float, required=True)
    ap.add_argument("--control", type=float, default=40, help="constant roll to compare with")
    a = ap.parse_args()
    for p in a.photos:
        test(p, a.wrist_cm * 10, a.control)
