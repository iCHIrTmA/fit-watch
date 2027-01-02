"""What a straight-on product photo on a plain background says about the watch around the dial: the case's true edge, the outline of
its lugs and the look of its strap. Measured from the picture's silhouette, so it works for every brand and needs no Claude.

    python photo_shape.py data/watches/SPB495J1      (adds it to a saved watch)
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

EDGE = 19.45 / 20.15  # bezel edge / case edge in watch_model's profile
BRACELETS = ("bracelet", "steel", "metal", "mesh", "titanium", "oyster", "jubilee")


def silhouette(img, alpha=None):
    """Watch = True. alpha: the picture's own transparency, which is exact. None if the background is not plain."""
    h, w = img.shape[:2]
    if alpha is not None and .1 < (alpha < 20).mean() < .9:
        m = (alpha > 127).astype(np.uint8)
    else:
        rim = np.r_[img[:4, :6].reshape(-1, 3), img[:4, -6:].reshape(-1, 3), img[-4:, :6].reshape(-1, 3), img[-4:, -6:].reshape(-1, 3)].astype(int)
        if rim.std(0).max() > 4:
            return None
        pad = cv2.copyMakeBorder(img, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=tuple(map(float, np.median(rim, 0))))
        ff = np.zeros((h + 6, w + 6), np.uint8)
        tol = (5,) * 3
        cv2.floodFill(pad, ff, (0, 0), 0, tol, tol, 4 | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8))
        m = (ff[3:-3, 3:-3] == 0).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    m = lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    return m if .05 < m.mean() < .9 else None


def case_radius(mask, c, r, crown_left=False):
    """Distance (px) from the dial centre to the case edge on the side without a crown."""
    a = np.radians(np.arange(-12, 13, 1.0) + (0 if crown_left else 180))
    rr = np.arange(.6 * r, 1.8 * r, .5)
    x, y = (c[0] + np.outer(np.cos(a), rr)).round().astype(int), (c[1] + np.outer(np.sin(a), rr)).round().astype(int)
    h, w = mask.shape
    on = mask[y.clip(0, h - 1), x.clip(0, w - 1)] & (x > 1) & (x < w - 2) & (y > 1) & (y < h - 2)
    if x.min() < 2 and on[:, rr < c[0] - 3].all():  # the picture ends before the case does
        return None
    d = [rr[np.flatnonzero(o)[-1]] if o.any() else np.nan for o in on]
    return float(np.nanmedian(d)) if np.isfinite(d).any() else None


def rows(mask, c, r):
    """For each row: how far the watch reaches to the left and right of the centre (px, nan = touches the picture's side)."""
    h, w = mask.shape
    x0, x1 = max(0, int(c[0] - 1.5 * r)), min(w, int(c[0] + 1.5 * r))
    m = mask[:, x0:x1]
    some = m.any(1)
    left, right = np.argmax(m, 1) + x0, x1 - 1 - np.argmax(m[:, ::-1], 1)
    L, R = np.where(some & (left > 1), c[0] - left, np.nan), np.where(some & (right < w - 2), right - c[0], np.nan)
    return L, R


def measure(img, mask, c, r, spec):
    """({"tip": mm, "lugs": [[y, x], ...] in mm from the centre outwards} or {}, px per mm), where the picture doesn't show it."""
    h = len(mask)
    px = r / (spec["case_diameter_mm"] / 2)
    L, R = rows(mask, c, r)

    def at(sign, d):
        y = np.round(c[1] + sign * d).astype(int)
        ok = (y > 1) & (y < h - 2)
        y = y.clip(0, h - 1)
        return np.where(ok, L[y], np.nan), np.where(ok, R[y], np.nan)
    d = np.arange(.03 * r, 1.75 * r, 1.0)
    plain = np.clip((.95 - d / r) / .2, 0, 1)  # near the middle only the side without crown and pushers counts
    lug_w, halves, tips = spec["lug_width_mm"] * px, [], {}
    for sign in (-1, 1):  # towards 12 and towards 6
        a, b = at(sign, d)
        free = b if spec.get("crown_side") == "left" else a
        x = np.where(np.isfinite(a) & np.isfinite(b), (a + b) / 2, np.nan)
        x = np.where(plain == 1, free, plain * free + (1 - plain) * x)
        far = x[d > 1.32 * r]
        far = far[np.isfinite(far)]
        if len(far) < 8:
            continue
        # the tip: the last place where the outline steps in from the lugs to the strap
        strap = float(np.median(far[:max(8, int(.25 * r))]))
        wide = np.flatnonzero(x > strap + max(.055 * r, 3))
        if not len(wide) or not .30 * lug_w < strap < .62 * lug_w or not 1.06 * r < d[wide[-1]] < 1.42 * r:
            continue
        tips[sign] = d[wide[-1]]
        k = slice(0, wide[-1] + 1)
        y, x = d[k], x[k]
        ok = np.isfinite(x)
        x = np.interp(y, y[ok], x[ok])
        # bright steel can melt into a white background: fill such dents in the outline
        w = np.ones((1, int(.32 * r) | 1), np.uint8)
        x = cv2.morphologyEx(np.r_[x[w.size:0:-1], x, np.full(w.size, x[-1])].astype(np.float32)[None], cv2.MORPH_CLOSE, w)[0, w.size:-w.size]
        halves.append((y[-1], np.interp(np.linspace(0, 1, 48), (y - y[0]) / (y[-1] - y[0]), [np.median(x[max(0, i - 3):i + 4]) for i in range(len(x))])))
    if not halves:
        return integrated(img, c, r, spec, px, d, [at(-1, d), at(1, d)]), px
    if len(halves) == 2 and abs(halves[0][0] - halves[1][0]) > .25 * r:  # unequal when the camera stood a little low or high
        return {}, px
    tip = np.mean([h[0] for h in halves]) / px
    out = {"tip": round(float(tip), 2), "tips": tips, "lugs": [[round(float(a), 3), round(float(b), 3)] for a, b in
                                                  zip(np.linspace(d[0] / px, tip, 48), np.mean([h[1] for h in halves], 0) / px)]}
    return out, px


def integrated(img, c, r, spec, px, d, sides):
    """A case without free lugs that runs straight into its bracelet: no step in the outline. Returns {} if it is not one."""
    with np.errstate(all="ignore"):
        x = np.nanmean(np.array([a for s in sides for a in s]), 0) if all(np.isfinite(s[0]).sum() > r for s in sides) else None
    free = sides[1][1 if spec.get("crown_side") == "left" else 0]
    if x is None:
        return {}
    w = np.clip((.95 - d / r) / .2, 0, 1)
    x = w * free + (1 - w) * x
    if spec.get("lug_to_lug_mm") and "lug_to_lug_mm" not in spec.get("estimated_fields", []):
        tip = spec["lug_to_lug_mm"] / 2 * px
    else:  # the seam between case and bracelet: the strongest straight line across
        g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 1).astype(np.float32)
        half, e = int(.3 * r), np.abs(np.diff(g, axis=0))
        k = np.arange(int(.93 * r), int(1.3 * r))
        line = sum(np.percentile(e[np.clip(int(c[1]) + s * k, 0, len(e) - 1), int(c[0]) - half:int(c[0]) + half], 25, axis=1) for s in (-1, 1))
        tip = float(k[np.argmax(line)])
    if not .9 * r < tip < 1.45 * r:
        return {}
    at = lambda q: float(np.interp(q, d[np.isfinite(x)], x[np.isfinite(x)]))
    if not .4 * r < at(tip) < .98 * r or at(tip + .08 * r) < .88 * at(tip) or 2 * at(tip) < .9 * spec["lug_width_mm"] * px:
        return {}
    t = np.linspace(d[0], tip, 48)
    return {"tip": round(tip / px, 2), "tips": {1: tip, -1: tip}, "lugs": [[round(a / px, 3), round(at(a) / px, 3)] for a in t],
            "band_mm": round(2 * at(tip + .03 * r) / px, 2)}


def strap_picture(img, mask, c, r, tips, px, width_mm, slack=.2):
    """The strap as photographed, straightened: (picture, mm of strap it shows). The longer visible half is used."""
    h = len(mask)
    L, R = rows(mask, c, r)
    best = None
    for sign in (1, -1):
        y = np.arange(tips.get(sign, 1.36 * r) + .9 * px, 2.9 * r)
        row = np.round(c[1] + sign * y).astype(int)
        row = row[(row > 2) & (row < h - 3)]
        if len(row) < 6 * px:
            continue
        l, q = L[row], R[row]
        good = np.isfinite(l) & np.isfinite(q) & (np.abs(l + q - width_mm * px) < slack * width_mm * px)
        n = len(good) if good.all() else int(np.argmin(good))
        if n >= 6 * px and (best is None or n > 1.25 * best[0]):
            best = n, row[:n], l[:n], q[:n]
    if best is None or px < 5:
        return None
    n, row, l, q = best
    if row[-1] < h - 6 and row[-1] > 5 and n > 8.5 * px:  # the strap's end bends away into its own shadow
        n -= int(2.8 * px)
    rim = np.array([np.r_[img[y, int(c[0] - .97 * a):int(c[0] - .88 * a)], img[y, int(c[0] + .88 * b):int(c[0] + .97 * b)]].mean(0) for y, a, b in zip(row[:n], l, q)])
    rim = cv2.blur(rim.astype(np.float32), (1, max(1, int(.5 * px))))
    off = np.abs(rim - np.median(rim, 0)).max(1) > 45  # a shadow or the background beside a rounded end
    tail = np.flatnonzero(off[int(.6 * n):])
    if len(tail) and int(.6 * n) + tail[0] > 6.6 * px:
        n = int(.6 * n) + int(tail[0] - .6 * px)
    n = min(n, int(45 * px))
    row, l, q = row[:n], l[:n], q[:n]
    k = 31
    smooth = lambda v: np.convolve(np.pad(v, k // 2, mode="edge"), np.ones(k) / k, "valid")
    l, q = smooth(l) - .02 * r, smooth(q) - .02 * r
    W, H = 512, max(64, round(n / px * 512 / width_mm))
    v = np.linspace(0, n - 1, H)
    lo, hi, yy = (np.interp(v, np.arange(n), z.astype(float)) for z in (l, q, row))
    u = np.linspace(0, 1, W)[None]
    X = (c[0] - lo)[:, None] * (1 - u) + (c[0] + hi)[:, None] * u
    Y = np.repeat(yy[:, None], W, 1)
    wide = (l + q + .04 * r) / px  # mm, from the lugs on
    widths = [[round(float(i / px), 1), round(float(wide[int(i)]), 2)] for i in np.linspace(0, n - 1, 8)]
    return cv2.remap(img, X.astype(np.float32), Y.astype(np.float32), cv2.INTER_CUBIC), n / px, widths


def surface(tex, mm_high, width_mm):
    """Take the studio's light off the strap, keep its colour, scales, grain and stitches. -> (picture, #rrggbb)"""
    f = tex.astype(np.float32) + 1
    y = f.mean(2)
    ppm = tex.shape[1] / width_mm
    base = cv2.GaussianBlur(y, (0, 0), 3.2 * ppm, borderType=cv2.BORDER_REFLECT)
    level = float(np.median(y))
    out = f * (level / base)[..., None] ** .85
    limit = level * 2.4 + 22  # glints on glossy leather; the render makes its own
    lum = out.mean(2)
    out *= np.minimum(1, (limit + .25 * np.maximum(lum - limit, 0)) / np.maximum(lum, 1))[..., None]
    mid = np.median(tex.reshape(-1, 3), 0)
    return out.clip(0, 255).astype(np.uint8), "#%02x%02x%02x" % tuple(int(v) for v in mid[::-1])


def links(tex, high):
    """One to a few whole links of a bracelet, evenly lit -> (picture, mm it shows, repeats?)."""
    H, W = tex.shape[:2]
    mm = high / H
    f = tex.astype(np.float32) + 1
    y = f.mean(2)
    # link length: how far the bracelet has to be moved along itself to match
    e = cv2.GaussianBlur(np.abs(np.diff(y, axis=0)), (0, 0), sigmaX=6, sigmaY=max(.12 / mm, 1))
    e -= cv2.blur(e, (1, int(8 / mm) | 1))
    lags = np.arange(int(2.2 / mm), min(int(14 / mm), int(.6 * H)))
    fit = np.array([float((e[k:] * e[:-k]).mean() / np.sqrt((e[k:] ** 2).mean() * (e[:-k] ** 2).mean())) for k in lags]) if len(lags) > 5 else np.array([0])
    tall, best = H, int(np.argmax(fit))
    repeat = fit[best] > .3
    if repeat:
        for part in (3, 2):  # a multiple fits as well: prefer the single link
            k = int(round(lags[best] / part))
            near = np.abs(lags - k) <= max(2, .04 * k)
            if near.any() and fit[near].max() > .82 * fit[best]:
                best = int(np.flatnonzero(near)[np.argmax(fit[near])])
                break
        p = int(lags[best])
        tall = p * max(1, min(int(.94 * H) // p, 4))
    base = cv2.GaussianBlur(y, (0, 0), sigmaX=.35 * W, sigmaY=6 / mm, borderType=cv2.BORDER_REFLECT)
    out = f * (np.median(y) / base)[..., None] ** .8
    level = float(np.median(out.mean(2)))
    if level > 90:  # a metal's own colour; the render adds light and dark. Dark coatings stay as they are
        out *= 186 / level
    # gold links look almost white where the studio lamps hit them: give them their metal's colour back
    soft = cv2.GaussianBlur(f, (0, 0), 1.2 / mm * .3)
    warm = np.clip(((soft[..., 2] - soft[..., 0]) / soft[..., 2] - .12) / .12, 0, 1)
    if (warm > .5).mean() > .08:
        tone = metal_tone(tex[warm > .5])
        tint = np.array({"rose": (.60, .72, 1), "yellow": (.50, .77, 1)}.get(tone, (1, 1, 1)), np.float32)
        gold = out.max(2, keepdims=True) * tint
        out = out * (1 - .8 * warm[..., None]) + .8 * warm[..., None] * gold
    out = np.where(out > 215, 215 + (out - 215) * .4, out)
    return out[:tall].clip(0, 255).astype(np.uint8), tall * mm, bool(repeat)


def metal_tone(px):
    """Name of the metal in these pixels (BGR) for watch_model.METALS, or None for steel."""
    if len(px) < 30:
        return None
    b, g, r = np.median(px.astype(np.float32), 0)
    if max(b, g, r) < 48:
        return "black"
    if (r - b) / max(r, 1) < .2:
        return None
    return "rose" if (g - b) / (r - b) < .48 else "yellow"


def centre_tone(tex):
    """"gold" when only the middle links of a bracelet are gold, else None."""
    f = tex.astype(np.float32)
    warm = lambda a: float(np.median((a[..., 2] - a[..., 0]) / np.maximum(a[..., 2], 1)))
    W = tex.shape[1]
    mid, side = warm(f[:, int(.40 * W):int(.60 * W)]), warm(np.concatenate([f[:, int(.05 * W):int(.2 * W)], f[:, int(.8 * W):int(.95 * W)]], 1))
    return "gold" if mid > .2 and side < .55 * mid else None


def apply(img, out, spec, c, r, mask=None):
    """Add what the photo (BGR) shows to spec and write strap.png. c, r: dial centre and case edge in px."""
    out = Path(out)
    (out / "strap.png").unlink(missing_ok=True)
    spec.pop("shape", None)
    spec["strap"].pop("texture_mm", None)
    for k in ("centre", "widths", "repeats"):
        spec["strap"].pop(k, None)
    mask = silhouette(img) if mask is None else mask
    if mask is None or not r:
        return False
    m, px = measure(img, mask, c, r, spec)
    if m:
        spec["shape"] = {"lugs": m["lugs"]} | ({"integrated": True} if "band_mm" in m else {})
        if "lug_to_lug_mm" in spec.get("estimated_fields", []):
            spec["lug_to_lug_mm"] = round(2 * m["tip"], 1)
    metal = any(w in (spec["strap"].get("type") or "").lower() for w in BRACELETS)
    got = strap_picture(img, mask, c, r, m.get("tips", {}), px, m.get("band_mm") or spec["lug_width_mm"], .35 if metal else .2)
    if got:
        tex, high, widths = got
        if max(w for _, w in widths) < 1.12 * (m.get("band_mm") or spec["lug_width_mm"]):
            spec["strap"]["widths"] = widths
        if metal:
            named = (spec["strap"].get("color") or "").lower()
            tone = centre_tone(tex) or ("gold" if "steel" in named and "gold" in named else None)
            if tone:
                spec["strap"]["centre"] = tone
            pic, high, repeats = links(tex, high)
            cv2.imwrite(str(out / "strap.png"), pic)
            spec["strap"] |= {"texture_mm": round(high, 2), "repeats": repeats}
        else:
            pic, colour = surface(tex, high, spec["lug_width_mm"])
            cv2.imwrite(str(out / "strap.png"), pic)
            spec["strap"] |= {"hex": colour, "texture_mm": round(high, 1)}
    # crown: seen beside the case
    y, x = np.mgrid[:len(mask), :mask.shape[1]]
    side = (x - c[0]) * (-1 if spec.get("crown_side") == "left" else 1)
    tone = metal_tone(img[mask & (side > 1.05 * r) & (side < 1.13 * r) & (np.abs(y - c[1]) < .06 * r)])
    spec.setdefault("shape", {})
    if tone:
        spec["shape"]["crown"] = tone
    return bool(m)


if __name__ == "__main__":
    import dial_texture
    for d in map(Path, sys.argv[1:]):
        spec = json.loads((d / "spec.json").read_text())
        img = cv2.imread(str(d / "product.jpg"))
        a = cv2.imread(str(d / "mask.png"), 0)
        mask = a > 127 if a is not None else silhouette(img) if img is not None else None
        if mask is None:
            print(d.name, "no plain photo")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        try:
            k = dial_texture.find_case(img)
        except dial_texture.DialError as e:
            print(d.name, e)
            continue
        c = dial_texture.locate_centre(gray, *k)
        r = case_radius(mask, c, k[2], spec.get("crown_side") == "left")
        ok = apply(img, d, spec, c, r, mask)
        (d / "spec.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False))
        print(d.name, "lugs" if ok else "no lugs", r and round(r), round(k[2]), spec["lug_to_lug_mm"], spec["strap"])
