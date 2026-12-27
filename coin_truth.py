"""Ground truth for testing only: 3D pose of a 24 mm coin lying on the wrist.

The app never uses this. The bare metal face has almost no colour, while the rim reflects skin, so a
strict chroma threshold isolates the face; the rim then decides which of the two mirror tilts is real.
Camera frame: X right, Y up, looking down -Z, mm.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares

RADIUS = 12.0


def face_outline(p, f, c, m=240):
    n = np.array([p[3], p[4], np.sqrt(max(1 - p[3] ** 2 - p[4] ** 2, 1e-6))])
    a = np.cross(n, [1, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    t = np.linspace(0, 2 * np.pi, m, endpoint=False)
    P = p[:3] + RADIUS * (np.cos(t)[:, None] * a + np.sin(t)[:, None] * b)
    return np.c_[c[0] - f * P[:, 0] / P[:, 2], c[1] + f * P[:, 1] / P[:, 2]], n


def polar(poly, centre, ang):
    d = poly - centre
    a, r = np.arctan2(d[:, 1], d[:, 0]), np.hypot(d[:, 0], d[:, 1])
    o = np.argsort(a)
    return np.interp(ang, a[o], r[o], period=2 * np.pi)


def find_coin(rgb, f, c):
    """Full-resolution RGB. Returns dict(centre, normal, face, rms_px, rim_px) or None."""
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    ch = cv2.GaussianBlur(lab[..., 1] + .5 * lab[..., 2], (0, 0), 2)
    long_side = max(rgb.shape[:2])
    k = np.ones((9, 9), np.uint8)
    # it must sit against skin: a good part of a thin surrounding ring is strongly coloured
    best = None
    for level in (4, 3, 2, 1):  # a grey floor can touch the coin at the higher levels
        cs, _ = cv2.findContours(cv2.morphologyEx((ch < level).astype(np.uint8), cv2.MORPH_OPEN, k), cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_NONE)
        for ct in cs:
            if not .05 < np.ptp(ct[:, 0, 0]) / long_side < .3:
                continue
            (x, y), (d1, d2), ang = cv2.fitEllipse(ct)
            fill = cv2.contourArea(ct) / (np.pi * d1 * d2 / 4)
            ring = cv2.ellipse2Poly((int(x), int(y)), (int(d1 / 2 + 45), int(d2 / 2 + 45)), int(ang), 0, 360, 3)
            ring = ring[(ring >= 0).all(1) & (ring[:, 0] < rgb.shape[1]) & (ring[:, 1] < rgb.shape[0])]
            if .97 < fill < 1.03 and len(ring) and (ch[ring[:, 1], ring[:, 0]] > 8).mean() > .4:
                best = ct if best is None or len(ct) > len(best) else best
        if best is not None:
            break
    if best is None:
        return None
    pts = best[:, 0].astype(float)
    (x, y), (d1, d2), ang = cv2.fitEllipse(best)
    mid = np.array([x, y])
    th = np.linspace(-np.pi, np.pi, 360, endpoint=False)
    seen = polar(pts, mid, th)
    # width of the half-coloured band outside the face, per direction: wide on the visible-rim side
    band = np.zeros(len(th))
    for i, a in enumerate(th):
        q = mid + np.outer(seen[i] + np.arange(0, 60), [np.cos(a), np.sin(a)])
        v = ch[np.clip(q[:, 1].astype(int), 0, ch.shape[0] - 1), np.clip(q[:, 0].astype(int), 0, ch.shape[1] - 1)]
        band[i] = np.argmax(v > 9.5) if (v > 9.5).any() else np.nan
    z = -f * 2 * RADIUS / max(d1, d2)
    tilt = np.arccos(min(min(d1, d2) / max(d1, d2), .999))
    minor = np.radians(ang if d1 < d2 else ang + 90)
    def side(a):
        v = band[np.abs((th - a + np.pi) % (2 * np.pi) - np.pi) < .6]
        return np.nanmedian(v) if np.isfinite(v).mean() > .5 else 0.0  # no skin beyond: background, not rim

    fits = []
    for s in (1, -1):
        n = s * np.sin(tilt) * np.array([np.cos(minor), -np.sin(minor)])
        p0 = [-(x - c[0]) * z / f, (y - c[1]) * z / f, z, *n]
        r = least_squares(lambda p: polar(face_outline(p, f, c)[0], mid, th) - seen, p0, loss="soft_l1", x_scale=[1, 1, 5, .1, .1])
        face, n = face_outline(r.x, f, c)
        rim = side(np.arctan2(n[1], -n[0]))  # the rim shows opposite to where the normal leans
        fits.append({"centre": r.x[:3], "normal": n, "face": face, "rms_px": float(np.sqrt(np.mean(r.fun ** 2))), "rim_px": float(rim)})
    fits.sort(key=lambda r: -r["rim_px"])
    fits[0]["other_rim_px"] = fits[1]["rim_px"]
    fits[0]["other_normal"] = fits[1]["normal"]
    return fits[0]


def remove_coin(rgb, coin):
    """Cover the coin, its rim and its shadow with skin cloned from further up the arm.

    The patch is a circle for every photo, so its shape says nothing about the coin's tilt.
    """
    from wrist_pose import arm_mask
    k = 750 / rgb.shape[1]
    small = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    size = np.ptp(coin["face"], axis=0).max() * k
    cx, cy = coin["face"].mean(0) * k
    cy += .08 * size  # rim and shadow fall below the face
    # follow the arm's upper outline, on both sides of the coin
    top = np.argmax(arm_mask(small) > 0, axis=0)
    x = np.r_[np.arange(int(max(5, cx - 1.7 * size)), int(cx - .75 * size)), np.arange(int(cx + .75 * size), int(cx + size))]
    slope = np.polyfit(x, top[x], 1)[0]
    step = 1.35 * size / np.hypot(1, slope)
    src = cv2.warpAffine(small, np.float32([[1, 0, step], [0, 1, step * slope]]), small.shape[1::-1],
                         borderMode=cv2.BORDER_REFLECT)
    m = np.zeros(small.shape[:2], np.uint8)
    cv2.circle(m, (round(cx), round(cy)), round(.66 * size), 255, -1)
    # match brightness: spread the difference just outside the patch over the patch (cv2.seamlessClone fails here)
    ring = ((cv2.dilate(m, np.ones((25, 25), np.uint8)) > 0) & (m == 0)).astype(np.float32)
    diff = small.astype(np.float32) - src
    ring[np.abs(diff).max(-1) > 45] = 0  # outline mismatch, not lighting
    blur = lambda z: cv2.GaussianBlur(z, (0, 0), .25 * size)
    fill = np.clip(src + blur(diff * ring[..., None]) / (blur(ring)[..., None] + 1e-6), 0, 255)
    a = cv2.resize(cv2.GaussianBlur(m, (0, 0), 3), rgb.shape[1::-1])[..., None] / 255.
    fill = cv2.resize(fill, rgb.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    return np.clip(fill * a + rgb * (1 - a), 0, 255).astype(np.uint8)
