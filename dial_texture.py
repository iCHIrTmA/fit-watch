"""Face-on product photo -> dial.png (hands removed) + hands.json (outlines in mm).

    python dial_texture.py photo.jpg data/watches/SPB495J1

A dial built from the command line is "pinned": watch_lookup will not overwrite it.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

DIAL_RATIO = 17.45 / 20.1  # dial radius / case radius
TEX = 2048


class DialError(RuntimeError):
    pass


def is_pinned(out):
    f = Path(out) / "hands.json"
    return f.exists() and json.loads(f.read_text()).get("pinned", False) and (Path(out) / "dial.png").exists()


def _fit_circle(p):
    A = np.c_[2 * p, np.ones(len(p))]
    s = np.linalg.lstsq(A, (p ** 2).sum(1), rcond=None)[0]
    return np.array([s[0], s[1], np.sqrt(s[2] + s[0] ** 2 + s[1] ** 2)])


def find_case(img):
    """Case circle (cx, cy, r) in px."""
    h, w = img.shape[:2]
    k = 700 / max(h, w)
    g = cv2.medianBlur(cv2.cvtColor(cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA),
                                    cv2.COLOR_BGR2GRAY), 5)
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, 1.5, 20, param1=120, param2=60, minRadius=90, maxRadius=345)
    if c is None:
        raise DialError("no round case found in the product photo")
    cx, cy, r = c.reshape(-1, c.shape[-1])[0][:3] / k

    # Refine with the outermost sharp edge either side of the case (lugs and crown avoided).
    # Edge sharpness, unlike brightness, ignores soft shadows on the backdrop.
    full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    fg = (cv2.morphologyEx(full, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 9).astype(np.uint8)
    pts = []
    for a in np.radians(np.r_[np.arange(148, 213, 1.0), np.arange(-34, -14, 1.0), np.arange(15, 35, 1.0)]):
        rr = np.arange(1.5 * r, 0.7 * r, -0.5)
        x, y = (cx + rr * np.cos(a)).astype(int), (cy + rr * np.sin(a)).astype(int)
        ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        hit = np.flatnonzero(ok & (fg[y.clip(0, h - 1), x.clip(0, w - 1)] > 0))
        if len(hit):
            pts.append((x[hit[0]], y[hit[0]]))
    pts = np.array(pts, float)
    if len(pts) > 40:
        keep = pts
        for _ in range(6):
            f = _fit_circle(keep)
            e = np.abs(np.hypot(*(pts - f[:2]).T) - f[2])
            keep = pts[e < max(3.0, 1.5 * np.median(e))]
        if len(keep) > 30 and 0.9 < f[2] / r < 1.25 and np.hypot(f[0] - cx, f[1] - cy) < 0.12 * r:
            return f
    return np.array([cx, cy, r])


def refine_centre(gray, cx, cy, r):
    """Centre of the printed dial: where concentric print gives the sharpest radial profile.

    The case and dial centres differ when the photo is not perfectly square-on."""
    g = cv2.GaussianBlur(gray, (0, 0), 1.0).astype(np.float32)
    ang = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    rad = np.arange(0.70 * r, 0.985 * r, 1.0)
    C, S = np.outer(rad, np.cos(ang)).astype(np.float32), np.outer(rad, np.sin(ang)).astype(np.float32)

    def score(x, y):
        prof = cv2.remap(g, C + np.float32(x), S + np.float32(y), cv2.INTER_LINEAR).mean(1)
        return float((np.diff(prof) ** 2).sum())
    best, span = (cx, cy), 0.045 * r
    for step in (3.0, 1.0, 0.25):
        o = np.arange(-span, span + 1e-6, step)
        best = max(((best[0] + dx, best[1] + dy) for dx in o for dy in o), key=lambda p: score(*p))
        span = 1.5 * step
    return best


def _rings(g, x, y, rad):
    """Edge strength at each radius, counting only edges present in most directions."""
    ang = np.linspace(0, 2 * np.pi, 180, endpoint=False)
    p = cv2.remap(g, (x + np.outer(rad, np.cos(ang))).astype(np.float32), (y + np.outer(rad, np.sin(ang))).astype(np.float32),
                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    e = np.minimum(np.abs(p[2:] - p[:-2]), 40).reshape(len(rad) - 2, 36, 5).mean(2)
    return np.r_[0, np.percentile(e, 35, axis=1), 0]


def find_centre(gray, cx, cy, r):
    """(cx, cy) of the watch face: where its many concentric circles line up. The first guess may be 40 % off."""
    k = min(1, 150 / r)
    g = cv2.GaussianBlur(cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), (0, 0), 1.6).astype(np.float32)
    at, r = (cx * k, cy * k), r * k
    rad = np.arange(.45 * r, 1.45 * r, 1.0)
    seeds, o = [], np.arange(-.48 * r, .481 * r, 5.0)
    for a in o:
        for b in o:
            p = (at[0] + a, at[1] + b)
            seeds.append((float((_rings(g, *p, rad) ** 2).sum()), p))
    best = (-1, at)
    for _, p in sorted(seeds, reverse=True)[:8]:
        v, span = -1, 5.0
        for step in (2.0, .7, .25):
            q = np.arange(-span, span + .01, step)
            v, p = max((float((_rings(g, p[0] + a, p[1] + b, rad) ** 2).sum()), (p[0] + a, p[1] + b)) for a in q for b in q)
            span = 1.5 * step
        best = max(best, (v, p))
    return best[1][0] / k, best[1][1] / k


def locate_centre(gray, cx, cy, r):
    """find_centre from several starting circles; the one with the clearest rings wins. A single start that is too far
    off can settle beside the real centre, which cuts the dial off on one side."""
    K = min(1, 420 / max(gray.shape))
    g = cv2.GaussianBlur(cv2.resize(gray, None, fx=K, fy=K, interpolation=cv2.INTER_AREA), (0, 0), 1.2).astype(np.float32)
    rad = np.arange(.35 * r * K, 1.6 * r * K, 1.0)
    starts, found = [(cx, cy, r * f) for f in (.75, 1, 1.3)], []
    try:
        k = find_case(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
        starts.append(tuple(k))
        found.append((float(k[0]), float(k[1])))
    except DialError:
        pass
    with ThreadPoolExecutor(4) as ex:
        found += ex.map(lambda s: find_centre(gray, *s), starts)
    return max(found, key=lambda p: float((_rings(g, p[0] * K, p[1] * K, rad) ** 2).sum()))


def drawn_dial(out, spec, size=900):
    """The dial as the model will show it: texture plus separate hands."""
    v = cv2.resize(cv2.imread(str(Path(out) / "dial.png")), (size, size), interpolation=cv2.INTER_AREA)
    f = Path(out) / "hands.json"
    hands = json.loads(f.read_text()) if f.exists() else {}
    mm = size / 2 / (17.45 * spec["case_diameter_mm"] / 40.3)
    for p in hands.get("main", []) + hands.get("sub", []):
        cv2.fillPoly(v, [np.int32(np.array(p) * [mm, -mm] + size / 2)], (120, 50, 20), cv2.LINE_AA)
    yy, xx = np.mgrid[:size, :size] - (size - 1) / 2
    v[np.hypot(xx, yy) > size / 2] = 128
    return v


def full_circles(gray, centre, r, most=9):
    """Radii (px, ascending) of the strongest full circles around the centre, for a rough face radius r."""
    k = min(1, 450 / r)
    g = cv2.GaussianBlur(cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), (0, 0), .9).astype(np.float32)
    rad = np.arange(.45 * r * k, 1.5 * r * k, .5)
    e = _rings(g, centre[0] * k, centre[1] * k, rad)
    found = []
    for i in np.argsort(-e):
        if e[i] < 1.0 or len(found) == most:
            break
        if all(abs(rad[i] / q - 1) > .022 for q in found):
            found.append(rad[i])
    return sorted(float(q / k) for q in found)


def numbered_view(img, centre, radii, size=1200):
    """(plain, numbered) square views of the face; circle n carries its number, spread around the clock."""
    half = radii[-1] * 1.12
    k = size / (2 * half)
    M = np.float32([[k, 0, size / 2 - k * centre[0]], [0, k, size / 2 - k * centre[1]]])
    plain = cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_AREA, borderValue=(255, 255, 255))
    v = plain.copy()
    cols = [(0, 0, 255), (255, 90, 0), (0, 160, 0), (200, 0, 200), (0, 140, 255)]
    for i, q in enumerate(radii):
        c = cols[i % 5]
        cv2.circle(v, (size // 2,) * 2, round(q * k), c, 2, cv2.LINE_AA)
        for turn in (0, 180):
            t = np.radians(-80 + turn + i * 160 / len(radii))
            p = (size / 2 + q * k * np.cos(t), size / 2 + q * k * np.sin(t))
            cv2.circle(v, (int(p[0]), int(p[1])), 17, c, -1, cv2.LINE_AA)
            cv2.putText(v, str(i + 1), (int(p[0]) - 9, int(p[1]) + 9), 0, .85, (255, 255, 255), 2, cv2.LINE_AA)
    return plain, v


def cut(img, circle, size=TEX):
    """Square texture of a circle in the photo."""
    cx, cy, r = circle
    k = size / (2 * r)
    M = np.float32([[k, 0, size / 2 - k * cx], [0, k, size / 2 - k * cy]])
    flags = cv2.INTER_CUBIC if k > 1 else cv2.INTER_AREA
    t = cv2.warpAffine(img, M, (size, size), flags=flags, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    return (t + .5 * (t - cv2.GaussianBlur(t, (0, 0), 2.0))).clip(0, 255).astype(np.uint8)


def clean_bezel(tex, inner):
    """Take the studio's reflections off a dark glossy bezel: keep the light print, put its true dark colour beneath."""
    f = tex.astype(np.float32)
    yy, xx = np.mgrid[:TEX, :TEX] - (TEX - 1) / 2
    rho = np.hypot(xx, yy) / (TEX / 2)
    ring = (rho > inner + .01) & (rho < .985)
    y = f.mean(2)
    y[~ring] = np.median(y[ring])
    size = int(.055 * TEX) | 1  # wider than any stroke of the print
    base = cv2.GaussianBlur(cv2.morphologyEx(y, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))), (0, 0), size / 4)
    lift = np.clip((y - base) / np.maximum(255 - base, 40), 0, 1)  # share of the way from the bezel's tone to white
    ink = np.clip((lift - .22) / .33, 0, 1)
    # where most of the surface is light it is a reflection, not print: better a missing number than a white patch
    small = cv2.resize(y, (512, 512), interpolation=cv2.INTER_AREA).clip(0, 255).astype(np.uint8)
    glare = cv2.dilate((cv2.medianBlur(small, 31) > 115).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32)
    ink = (ink * (1 - cv2.GaussianBlur(cv2.resize(glare, (TEX, TEX)), (0, 0), 4)))[..., None]
    dark = f[ring][y[ring] <= np.percentile(y[ring], 25)].mean(0)
    dark = np.minimum(dark, dark / max(dark.max(), 1) * 60)
    return (dark * (1 - ink) + 225 * ink).astype(np.uint8)


def bezel_glare(img, bezel, dial):
    """Share of a dark bezel that a reflection has turned light (0 = clean)."""
    b = cut(img, bezel, 512).astype(np.float32).mean(2)
    yy, xx = np.mgrid[:512, :512] - 255.5
    rho = np.hypot(xx, yy) / 256
    ring = (rho > dial[2] / bezel[2] + .05) & (rho < .95)
    sector = ((np.arctan2(yy, xx) + np.pi) / (2 * np.pi) * 36).astype(int) % 36
    return float(np.mean([np.median(b[ring & (sector == i)]) > 120 for i in range(36)]))


def build_face(photo, out, spec, face):
    """Dial (hands and subdials as photographed) and, if it carries print, the bezel. Adds spec["face"]."""
    out = Path(out)
    img = cv2.imread(str(photo))
    bezel, dial = face["bezel_circle"], face["dial_circle"]
    d = cut(img, dial)
    yy, xx = np.mgrid[:TEX, :TEX] - (TEX - 1) / 2
    rim = np.hypot(xx, yy) > TEX / 2 * .985
    d[rim] = np.median(d[(np.hypot(xx, yy) > TEX / 2 * .93) & ~rim], 0)
    # bring the photo's exposure to a normal one: brightest dial areas near white only if they are light
    top = np.percentile(cv2.cvtColor(d, cv2.COLOR_BGR2GRAY)[~rim & (np.hypot(xx, yy) < TEX / 2)], 90)
    if top > 150:
        d = np.clip(d * (236 / top), 0, 245).astype(np.uint8)
    cv2.imwrite(str(out / "dial.png"), d)
    if face["bezel"] != "plain":
        b = cut(img, bezel)
        cv2.imwrite(str(out / "bezel.png"), clean_bezel(b, dial[2] / bezel[2]) if face["bezel"] == "printed_dark" else b)
    import photo_shape
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    rho = np.hypot(xx - bezel[0], yy - bezel[1])
    tone = photo_shape.metal_tone(img[(rho > dial[2] + .35 * (bezel[2] - dial[2])) & (rho < .97 * bezel[2])]) if face["bezel"] in ("plain", "fluted") else None
    (out / "hands.json").write_text(json.dumps({"source": Path(photo).name, "main": [], "sub": []}))
    spec["face"] = {"dial_ratio": round(dial[2] / bezel[2], 4), "bezel": face["bezel"], "pushers": bool(face["pushers"]),
                    "crown": face["crown"]} | ({"tone": tone} if tone else {})
    return bezel, dial


def blue_mask(bgr):
    """Blue pixels, following faint thin tips as long as they touch clearly blue ones."""
    b, g, r = [c.astype(np.int16) for c in cv2.split(cv2.GaussianBlur(bgr, (3, 3), 0))]
    strong = (b - r > 38) & (b - g > 18)
    weak = ((b - r > 11) & (b - g > 4)).astype(np.uint8)
    _, lab = cv2.connectedComponents(cv2.morphologyEx(weak, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
    ids = np.unique(lab[strong])
    return np.isin(lab, ids[ids > 0]).astype(np.uint8)


def outlines(gray, region, px_mm, shift):
    """Smooth sub-pixel outlines of the dark shape inside region.

    Works on luma, which is sharper than JPEG chroma. Polygons are in mm: x right, y up, dial centre = 0."""
    k, half = 4, (gray.shape[0] - 1) / 2
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((int(3 * px_mm) | 1,) * 2, np.uint8)).astype(np.float32)
    dark = np.where(cv2.dilate(region.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0,
                    1 - gray / np.maximum(paper, 1), 0).astype(np.float32)
    m = cv2.resize(dark, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    m = (cv2.GaussianBlur(m, (0, 0), 3.0) > 0.27).astype(np.uint8)
    polys = []
    for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        if cv2.contourArea(c) < (0.6 * px_mm * k) ** 2:
            continue
        # smooth along the contour to remove pixel stairs
        q, w = c.reshape(-1, 2).astype(np.float32), 9
        q = np.stack([np.convolve(np.r_[q[-w:, a], q[:, a], q[:w, a]], np.ones(w) / w, "same")[w:-w]
                      for a in (0, 1)], 1)
        q = cv2.approxPolyDP(np.float32(q).reshape(-1, 1, 2), 0.5, True).reshape(-1, 2)
        q = (q + 0.5) / k - 0.5 - half - np.array(shift)
        polys.append(np.round(q * [1, -1] / px_mm, 4).tolist())
    return polys


def print_edge(gray, rho):
    """Relative radius just outside the outermost printed ring (minute track), if there is one."""
    bins = np.arange(0.70, 0.965, 0.0025)
    idx = np.digitize(rho, bins)
    prof = np.array([gray[idx == i].mean() for i in range(1, len(bins))])
    dip = cv2.GaussianBlur(prof.reshape(-1, 1), (1, 21), 5).ravel() - prof
    ring = np.flatnonzero(dip > max(8, 0.45 * dip.max()))
    return bins[ring[-1]] + 0.012 if len(ring) else 0.955


def build(photo, out, spec, pinned=False, debug=False):
    out = Path(out)
    img = cv2.imread(str(photo))
    if img is None:
        raise DialError(f"cannot read {photo}")
    diameter = spec["case_diameter_mm"]
    cx, cy, cr = find_case(img)
    px_mm = cr / (diameter / 2)
    r = cr * DIAL_RATIO
    dx, dy = refine_centre(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cx, cy, r)

    n = 2 * int(np.ceil(r))
    M = np.float32([[1, 0, n / 2 - dx], [0, 1, n / 2 - dy]])
    d = cv2.warpAffine(img, M, (n, n), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    yy, xx = np.mgrid[:n, :n] - (n - 1) / 2
    rho = np.hypot(xx, yy) / r
    inside = rho < 0.99

    light = np.median(cv2.cvtColor(d, cv2.COLOR_BGR2GRAY)[inside & (rho < 0.9)]) > 140
    gray = cv2.cvtColor(d, cv2.COLOR_BGR2GRAY)
    hands = {"pinned": pinned, "source": Path(photo).name, "main": [], "sub": []}
    removed = np.zeros((n, n), np.uint8)
    shadow = np.zeros((n, n), bool)
    if "blu" in (spec.get("hands_color") or "").lower() and "blue" not in (spec.get("dial_color") or "").lower():
        m = blue_mask(d) * (rho < 0.97).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        # fill pinion holes, keep open shapes such as a crescent counterweight open
        for c, hh in zip(*_holes(m)):
            if cv2.contourArea(c) < (0.9 * px_mm) ** 2:
                cv2.drawContours(m, [c], -1, 1, -1)
        cnt, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        hub = np.unravel_index(np.argmax(np.where(rho < 0.12, dist, 0)), dist.shape)
        main_id = lab[hub]
        if main_id:
            par = np.array([hub[1] - (n - 1) / 2, hub[0] - (n - 1) / 2])  # hands float above the dial: parallax
            hands["main"] = outlines(gray, lab == main_id, px_mm, par)
            keep = lab == main_id
            for i in range(1, cnt):
                if i != main_id and stats[i, cv2.CC_STAT_AREA] > (0.7 * px_mm) ** 2:
                    hands["sub"] += outlines(gray, lab == i, px_mm, par * 0.5)
                    hub_i = np.unravel_index(np.argmax(np.where(lab == i, dist, 0)), dist.shape)
                    c = (np.array([hub_i[1], hub_i[0]]) - (n - 1) / 2 - par * 0.5) / px_mm
                    hands.setdefault("sub_centres", []).append([round(float(c[0]), 3), round(float(-c[1]), 3)])
                    keep |= lab == i
            disc = lambda mm: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(mm * px_mm) + 1,) * 2)
            removed = cv2.dilate(keep.astype(np.uint8), disc(0.14))
            shadow = cv2.dilate(keep.astype(np.uint8), disc(1.3)) > 0

    f = d.astype(np.float32)
    if light:
        # Illumination = local paper white. A closing ignores thin dark print; masked hands are filled from it.
        kk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(2.4 * px_mm) | 1,) * 2)
        fill = f.copy()
        fill[~inside] = np.median(f[(rho > 0.9) & inside], 0)
        fill[removed > 0] = 0
        bg = cv2.GaussianBlur(cv2.morphologyEx(fill, cv2.MORPH_CLOSE, kk), (0, 0), 0.8 * px_mm)
        paper = np.median(f[(rho < 0.9) & (removed == 0)], 0)
        ratio = f / np.maximum(bg, 1)
        ratio[removed > 0] = 1.0
        # soft cast shadows sit above ~0.8 of paper white; print is far darker
        t = np.clip(ratio / 0.86, 0, 1)
        ratio = np.where(ratio > 0.55, np.maximum(ratio, t ** 1.5), ratio).clip(0, 1)
        ratio = np.where(shadow[..., None] & (ratio > 0.5), 1.0, ratio)
        # Outside the minute track a photo shows the reflective inner bezel wall; keep only the
        # small print at 6 o'clock and restore plain dial elsewhere.
        edge = print_edge(gray, rho)
        foot = (np.abs(np.arctan2(xx, yy)) < np.radians(17)) & (rho < 0.952)
        # Repair the minute track where hand tips crossed it, using its 6-degree repeat.
        turns = [cv2.warpAffine(ratio.astype(np.float32), cv2.getRotationMatrix2D(((n - 1) / 2,) * 2, t, 1), (n, n))
                 for t in (-12, -6, 6, 12)]
        track = (cv2.dilate(removed, disc(0.1)) > 0) & (rho > edge - 0.05) & (rho < edge) if removed.any() else removed > 0
        ratio = np.where(track[..., None], np.median(turns, 0), ratio)
        ratio = np.where(((rho > edge) & ~foot)[..., None], 1.0, ratio)
        tex = ratio * np.minimum(paper / paper.max() * 240, 240)
    else:
        tex = f
        if removed.any():
            tex = cv2.inpaint(d, removed, 5, cv2.INPAINT_TELEA).astype(np.float32)

    # beyond the dial edge, extend the rim colour so filtering never picks up the bezel
    if not light:
        tex[~inside] = np.median(tex[(rho > 0.93) & inside], 0)
    tex = cv2.resize(tex, (TEX, TEX), interpolation=cv2.INTER_LANCZOS4)
    tex = tex + 0.7 * (tex - cv2.GaussianBlur(tex, (0, 0), 2.0))
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "dial.png"), tex.clip(0, 255).astype(np.uint8))
    hands["dial_radius_mm"] = round(float(r / px_mm), 3)
    hands["photo_px_per_mm"] = round(float(px_mm), 3)
    hands["dial_offset_mm"] = [round(float((dx - cx) / px_mm), 3), round(float((dy - cy) / px_mm), 3)]
    (out / "hands.json").write_text(json.dumps(hands))
    if debug:
        v = img.copy()
        cv2.circle(v, (round(cx), round(cy)), round(cr), (0, 0, 255), 2)
        cv2.circle(v, (round(dx), round(dy)), round(r), (0, 200, 0), 2)
        cv2.imwrite(str(out / "debug_circles.png"), v)
    return hands


def _holes(m):
    cs, h = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    inner = [c for c, x in zip(cs, h[0] if h is not None else []) if x[3] >= 0]
    return inner, inner


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("photo")
    ap.add_argument("watch_dir")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args()
    spec = json.loads((Path(a.watch_dir) / "spec.json").read_text())
    h = build(a.photo, a.watch_dir, spec, pinned=True, debug=a.debug)
    print({k: (len(v) if k in ("main", "sub") else v) for k, v in h.items()})
