"""Lay a rendered watch over the photo: clipped to the arm, blended in linear light, with matching softness and grain."""
import cv2
import numpy as np

from lighting import to_linear, to_srgb


def smooth_edge(mask, px):
    """0..1 ramp inside the mask, reaching 1 at `px` from its edge."""
    d = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    return np.clip(d / px, 0, 1)


def grain_level(plate, mask):
    """Luma noise of the photo itself (sRGB units of 255), from its high-pass over smooth skin."""
    y = cv2.cvtColor(plate, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hp = np.abs(y - cv2.GaussianBlur(y, (0, 0), 1.2))
    v = hp[mask > 0]
    return float(np.clip(1.4826 * np.percentile(v, 35) * 1.48, .5, 4)) if v.size else 1.5


def composite(plate, arm, out, seed=0):
    """plate: sRGB uint8. arm: 0/1 mask at plate size. out: result of render_worker.render()."""
    H, W = plate.shape[:2]
    x0, y0 = out["origin"]
    rgba = out["rgba"]
    h, w = rgba.shape[:2]
    k = max(H, W) / 2016
    sl = np.s_[y0:y0 + h, x0:x0 + w]
    rgba = cv2.GaussianBlur(rgba, (0, 0), .5 * k)
    cover = out["cover"].astype(np.float32) / 255
    # shadows only fall on skin; the watch itself may stand proud of the arm's outline
    keep = np.maximum(smooth_edge(cv2.erode(arm, np.ones((3, 3), np.uint8)), 4 * k)[sl], cv2.GaussianBlur(cover, (0, 0), .7 * k))
    # fade out toward the crop's edges so no rectangle shows, except where the photo itself ends
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    big = np.float32(1e6)
    edge = np.minimum.reduce([xx if x0 > 0 else big + xx, (w - 1 - xx) if x0 + w < W else big + xx,
                              yy if y0 > 0 else big + yy, (h - 1 - yy) if y0 + h < H else big + yy])
    ramp = np.clip(edge / (35 * k), 0, 1)
    keep = keep * np.maximum(ramp * ramp * (3 - 2 * ramp), cover > .5)
    a = np.clip(rgba[..., 3], 0, 1) * keep
    rgb = rgba[..., :3] * keep[..., None]
    base = to_linear(plate[sl] / 255)
    res = to_srgb(rgb + base * (1 - a[..., None])) * 255

    rng = np.random.default_rng(seed)
    s = grain_level(plate, arm)
    n = rng.normal(0, s, (h, w, 1)) + cv2.GaussianBlur(rng.normal(0, s * .9, (h, w, 3)).astype(np.float32), (0, 0), .8 * k)
    res += n * (cover * a)[..., None]
    final = plate.copy()
    final[sl] = np.clip(res, 0, 255).round().astype(np.uint8)
    return final
