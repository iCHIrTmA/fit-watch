"""Photo + pose -> an environment light that matches the photo.

The wrist itself is the light probe: its shape is known from the pose, so the brightness across it tells
where the main lamp is and how strong it is against the fill light. The rest of the environment is the blurred
photo below, a plain ceiling above, and the dark shape of the photographer behind the camera.
World axes = camera axes, so the zenith (+Z) is behind the camera.
"""
import cv2
import numpy as np

LAMP_RADIUS = 8.0   # deg; matches the soft edge of the coins' real shadows
LAMP_MIN = 35       # deg above the dial; a lower lamp would leave the dial in the bezel's shadow
GLARE_GAP = 24      # deg kept between the lamp and the direction the dial mirrors to the camera
SKIN_ALBEDO = .42   # luminance; sets the exposure, since skin and light level cannot be told apart
MOST_LIGHT = 1.2  # light on the dial, 1 = white paper at the photo's white
LUMA = np.array([.2126, .7152, .0722])


def to_linear(x):
    x = np.asarray(x, np.float32)
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def to_srgb(x):
    x = np.clip(x, 0, None)
    return np.where(x <= .0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - .055)


def directions(h):
    """Unit vectors for an equirectangular map in Blender's layout, first row = nadir."""
    v, u = np.meshgrid((np.arange(h) + .5) / h, (np.arange(2 * h) + .5) / (2 * h), indexing="ij")
    el, az = (v - .5) * np.pi, (.5 - u) * 2 * np.pi  # checked against a test render
    return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1).astype(np.float32)


def probe(lin, pose, scale):
    """Fit brightness = fill + key * max(0, n.l) over the visible skin where the watch will sit.
    lin = linear photo at `scale` x the pose's resolution. Returns (key direction, key, fill, skin colour)."""
    from wrist_pose import project
    w, R, h_w = pose["wrist"], pose["R"], lin.shape[:2]
    t = np.linspace(0, 2 * np.pi, 361)[:-1]
    c, s = np.cos(t), np.sin(t)
    e = 2.2  # the lit surface is rounder than the outline model
    yz = np.c_[w["half_width"] * np.sign(c) * np.abs(c) ** (2 / e), w["half_depth"] * np.sign(s) * np.abs(s) ** (2 / e)]
    n = np.c_[np.sign(yz[:, 0]) * np.abs(yz[:, 0] / w["half_width"]) ** (e - 1) / w["half_width"],
              np.sign(yz[:, 1]) * np.abs(yz[:, 1] / w["half_depth"]) ** (e - 1) / w["half_depth"]]
    n /= np.linalg.norm(n, axis=1)[:, None]
    centre = pose["t"] - R[:, 2] * (w["half_depth"] - w["sink"])
    P = centre + yz[:, :1] * R[:, 1] + yz[:, 1:] * R[:, 2]
    N = n[:, :1] * R[:, 1] + n[:, 1:] * R[:, 2]
    facing = np.einsum("ij,ij->i", N, -P / np.linalg.norm(P, axis=1)[:, None]) > .3
    cols = []
    for dx in np.linspace(-14, 14, 15):
        q = project(P + dx * R[:, 0], pose["f_px"] * scale, (h_w[1], h_w[0])).round().astype(int)
        q[:, 0], q[:, 1] = q[:, 0].clip(0, h_w[1] - 1), q[:, 1].clip(0, h_w[0] - 1)
        cols.append(lin[q[:, 1], q[:, 0]])
    rgb = np.median(cols, axis=0)[facing]
    y, m = rgb @ LUMA, n[facing]
    best = None
    for a in np.radians(np.arange(0, 181, 3)):  # lamps are above the skin, never under the arm
        lam = np.clip(m @ [np.cos(a), np.sin(a)], 0, None)
        A = np.c_[np.ones(len(y)), lam]
        x = np.linalg.lstsq(A, y, rcond=None)[0]
        if x[1] < 0 or x[0] < .1 * y.mean():
            x = np.array([.1 * y.mean(), max((lam @ (y - .1 * y.mean())) / max(lam @ lam, 1e-6), 0)])
        err = ((A @ x - y) ** 2).sum()
        if best is None or err < best[0]:
            best = err, a, x
    _, a, (fill, key) = best
    a = np.clip(a, np.radians(LAMP_MIN), np.radians(180 - LAMP_MIN))
    d = np.cos(a) * R[:, 1] + np.sin(a) * R[:, 2]
    d = clear_glare(d / np.linalg.norm(d), R[:, 2], -pose["t"] / np.linalg.norm(pose["t"]))
    top = rgb[y > np.percentile(y, 50)].mean(0)
    return d, float(key), float(fill), top / (top @ LUMA) * SKIN_ALBEDO


def clear_glare(lamp, dial, to_camera):
    """Move the lamp just enough that its reflection doesn't white out the dial."""
    mirror = 2 * (dial @ to_camera) * dial - to_camera
    off = np.arccos(np.clip(lamp @ mirror, -1, 1))
    gap = np.radians(GLARE_GAP)
    if off >= gap:
        return lamp
    side = lamp - (lamp @ mirror) * mirror
    if np.linalg.norm(side) < 1e-3:
        side = np.cross(mirror, [0, 0, 1.0]) + 1e-6
    return np.cos(gap) * mirror + np.sin(gap) * side / np.linalg.norm(side)


def environment(photo, pose, h=256):
    """photo: sRGB uint8 of any size. Returns (HDR map h x 2h x 3 linear, first row = nadir, info)."""
    k = 400 / max(photo.shape[:2])
    lin = to_linear(cv2.resize(photo, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) / 255)
    s = lin.shape[1] / pose["size"][0]
    key_dir, key, fill, skin = probe(lin, pose, s)

    # surroundings without the arm, blurred; stretched so the photo's edges cover the lower hemisphere
    m = cv2.dilate(cv2.resize(pose["mask"], lin.shape[1::-1], interpolation=cv2.INTER_NEAREST), np.ones((15, 15), np.uint8))
    keep = (1 - m).astype(np.float32)[..., None]
    blur = lambda x: cv2.GaussianBlur(x, (0, 0), 22, borderType=cv2.BORDER_REPLICATE)
    mean = (lin * keep).sum((0, 1)) / keep.sum()
    around = (blur(lin * keep) + .02 * mean) / (blur(np.repeat(keep, 3, 2)) + .02)
    d = directions(h)
    z = np.minimum(d[..., 2], -.25)
    f = pose["f_px"] * s
    x = np.clip(lin.shape[1] / 2 - f * d[..., 0] / z, 0, lin.shape[1] - 1).astype(np.float32)
    y = np.clip(lin.shape[0] / 2 + f * d[..., 1] / z, 0, lin.shape[0] - 1).astype(np.float32)
    env = cv2.remap(around.astype(np.float32), x, y, cv2.INTER_LINEAR)

    up = np.clip((d[..., 2:] + .1) / .5, 0, 1)
    up = up * up * (3 - 2 * up)
    warm = np.array([1.06, 1.0, .90], np.float32)
    env = env * (1 - up) + up * warm * (mean @ LUMA) * 1.15
    # photographer and phone: a dark body over the camera, leaning toward the bottom of the picture
    body = np.exp(-((d[..., 0] / .42) ** 2 + ((d[..., 1] + .35) / .55) ** 2) ** 2) * (d[..., 2] > 0)
    env *= (1 - .82 * body[..., None])
    env = cv2.GaussianBlur(env, (0, 0), h / 90, borderType=cv2.BORDER_REPLICATE)

    # surroundings keep the brightness the photo recorded; the lamp makes up the rest on lit skin
    dom = (np.cos((np.arange(h) + .5) / h * np.pi - np.pi / 2) * (np.pi / h) ** 2)[:, None]
    cosang = d @ key_dir.astype(np.float32)
    rad = np.radians(LAMP_RADIUS)
    lamp = np.clip((cosang - np.cos(rad * 1.15)) / (np.cos(rad * .85) - np.cos(rad * 1.15)), 0, 1)
    env += lamp[..., None] * warm * (key / SKIN_ALBEDO * np.pi / (lamp * dom).sum())
    # a cut-out or studio photo has a pure white background: taken as light, it would wash out a pale dial
    on_dial = float(((env @ LUMA) * np.clip(d @ pose["R"][:, 2], 0, None) * dom).sum() / np.pi)
    white = float((keep[..., 0] * (lin.min(-1) > .9)).sum() / keep.sum())
    if white > .4:
        env *= min(1, MOST_LIGHT / on_dial)
    return env.astype(np.float32), {"key_dir": key_dir, "key": key, "fill": fill, "skin": skin, "on_dial": on_dial, "white": white}
