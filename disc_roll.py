"""Wrist roll by comparison: draw a watch-sized disc on the wrist at several rolls and let Claude pick the one lying flat.

    python disc_roll.py data/test/wrist/IMG_042*.jpeg --wrist-cm 17.8     test against the 24 mm coin

wrist_pose.py uses the average pick as its starting roll. One pick is noisy and the average leans toward the middle
(20 deg off on one of three coin photos), so the visitor can correct it with a tilt setting.
"""
import argparse
import base64
import string
from concurrent.futures import ThreadPoolExecutor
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


def draw(rgb, pose, shift=0.0):
    """Paint the disc into a copy of rgb. shift moves it along the forearm (mm, + toward the hand)."""
    R, f = pose["R"], pose["f_px"]
    h, w = rgb.shape[:2]
    t = np.linspace(0, 2 * np.pi, 181)[:-1]
    ring = np.c_[shift + RADIUS * np.cos(t), RADIUS * np.sin(t)]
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


def pictures(rgb, pose_at, rolls, shift=0.0):
    """pose_at(roll) -> pose. All views share the crop of the middle candidate."""
    ref = pose_at(30)
    return [crop_view(draw(rgb, pose_at(r), shift), ref) for r in rolls]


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


def estimate_roll(rgb, pose_at, repeats=6, effort="low", timeout=20):
    """Average pick of several shuffled comparisons run in parallel -> (roll, picks)."""
    images = pictures(rgb, pose_at, CANDIDATES)

    def one(_):
        try:
            return ask(images, CANDIDATES, np.random.default_rng(), effort=effort, timeout=timeout)[0]
        except (gateway.GatewayError, OSError, KeyError, ValueError) as e:
            return e

    with ThreadPoolExecutor(repeats) as ex:
        got = list(ex.map(one, range(repeats)))
    picks = [g for g in got if not isinstance(g, Exception)]
    if len(picks) < (repeats + 1) // 2:
        raise gateway.GatewayError(f"only {len(picks)} of {repeats} disc comparisons worked: "
                                   f"{next(g for g in got if isinstance(g, Exception))}")
    return float(np.mean(picks)), picks


def preview(rgb, pose, width=900):
    """Quick picture of the disc at the current roll, for adjusting the tilt before rendering."""
    return crop_view(draw(rgb, pose), pose, width)


def test(path, circ, control):
    from wrist_pose import validate
    v = validate(path, circ, None, True)
    if v["pose"]["roll_source"] != "claude discs":
        raise SystemExit(v["pose"].get("vision_error"))
    print(f"{Path(path).stem}: picks {v['pose']['disc_picks']}")
    for name, roll in (("average pick", v["pose"]["roll"]), (f"always {control:.0f}", control)):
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
