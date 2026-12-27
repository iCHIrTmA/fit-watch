"""Photos + watch -> finished images.

    python run_order.py data/test/wrist/IMG_0419.jpeg --watch SPB495J1 --wrist-cm 17.8 --out out/day2_IMG_0419.jpg
"""
import argparse
import json
import time
from pathlib import Path

import render_worker  # imports bpy first
import cv2
from PIL import Image

import composite
import lighting
import watch_lookup
import wrist_pose


def find_watch(name):
    d = Path("data/watches") / name
    if (d / "spec.json").exists():
        return json.loads((d / "spec.json").read_text()), d
    spec, d, _ = watch_lookup.lookup(name)
    return spec, Path(d)


def make(photo, spec, watch_dir, wrist_mm=None, flat_mm=None, long_side=2016, samples=64, vision=True, roll=None):
    """One photo -> (finished sRGB image, pose, seconds per stage)."""
    T, t = {}, time.time()

    def lap(name):
        nonlocal t
        T[name], t = time.time() - t, time.time()

    rgb, f = wrist_pose.load(photo)
    lap("load")
    pose = wrist_pose.estimate(rgb, f, wrist_mm, flat_mm, vision, roll)
    lap("wrist pose")
    k = min(1, long_side / max(rgb.shape[:2]))
    plate = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    size = plate.shape[1::-1]
    env, light = lighting.environment(plate, pose)
    lap("lighting")
    out = render_worker.render(spec, watch_dir, pose, env, light["skin"], size, samples)
    T["scene build"], T["render"], T["read back"] = out["build_s"], out["render_s"], out["read_s"]
    t = time.time()
    arm = (cv2.GaussianBlur(cv2.resize(pose["mask"] * 255, size, interpolation=cv2.INTER_CUBIC), (0, 0), 1.5) > 127).astype("uint8")
    final = composite.composite(plate, arm, out)
    lap("composite")
    pose["light"] = light
    return final, pose, T


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--watch", default="SPB495J1")
    ap.add_argument("--wrist-cm", type=float)
    ap.add_argument("--flat-mm", type=float)
    ap.add_argument("--out", help="output file (one photo) or folder")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--long", type=int, default=2016)
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--roll", type=float, help="override the wrist roll in degrees (debugging)")
    a = ap.parse_args()
    t0 = time.time()
    spec, wd = find_watch(a.watch)
    t_watch = time.time() - t0
    for p in a.photos:
        t1 = time.time()
        stem = Path(p).stem
        dst = Path(a.out or "out")
        dst = dst if dst.suffix else dst / f"day2_{stem}.jpg"
        try:
            img, pose, T = make(p, spec, wd, a.wrist_cm and a.wrist_cm * 10, a.flat_mm, a.long, a.samples, not a.no_vision, a.roll)
        except wrist_pose.PoseError as e:
            print(f"{stem}: rejected - {e}")
            continue
        t2 = time.time()
        dst.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img).save(dst, quality=94, subsampling=0)
        T["save"] = time.time() - t2
        L = pose["light"]
        print(f"{dst}  roll {pose['roll']:.0f} deg ({pose['roll_source']}), {pose['px_per_mm'] * a.long / max(pose['size']):.2f} px/mm, "
              f"key/fill {L['key']:.2f}/{L['fill']:.2f}")
        if pose.get("vision_error"):
            print("  vision unavailable:", pose["vision_error"][:70])
        print("  " + "  ".join(f"{n} {s:.1f}s" for n, s in {"watch lookup": t_watch, **T}.items()) + f"  | total {time.time() - t1 + t_watch:.1f}s")
