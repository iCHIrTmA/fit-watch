"""Photos + watch -> 10 finished images, from the command line.

    python run_order.py data/test/wrist/IMG_0419.jpeg --watch SPB495J1 --wrist-cm 17.8 --out out/order
    ... --preview               only draw a disc where the watch would sit, and print the roll
    ... --tilt -10              turn the dial 10 degrees back toward the camera
"""
import argparse
import time
from pathlib import Path

from PIL import Image

import agent
import disc_roll
import fit
import watch_lookup
import wrist_pose


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--watch", default="SPB495J1")
    ap.add_argument("--wrist-cm", type=float)
    ap.add_argument("--flat-mm", type=float)
    ap.add_argument("--out", default="out/order", help="folder")
    ap.add_argument("--images", type=int, default=agent.IMAGES, help="total images; spare slots become close-ups")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--roll", type=float, help="roll in degrees, instead of estimating it")
    ap.add_argument("--tilt", type=float, default=0, help="correction added to the roll (+ turns the dial away from the camera)")
    ap.add_argument("--disc-pick", action="store_true", help="roll from one Claude disc comparison per photo")
    ap.add_argument("--force", action="store_true", help="use photos whose back of the wrist was not recognised")
    ap.add_argument("--preview", action="store_true")
    a = ap.parse_args()
    circ = a.wrist_cm and a.wrist_cm * 10
    agent.renderer.start()

    t0 = time.time()
    spec, watch_dir, _ = watch_lookup.lookup(a.watch)
    t1 = time.time()
    found = agent.analyse(a.photos, circ, a.flat_mm, roll=a.roll, tilt=a.tilt, disc_pick=a.disc_pick, force=a.force)
    t2 = time.time()
    good = []
    for path, (rgb, _, pose) in zip(a.photos, found):
        if isinstance(pose, Exception):
            print(f"{Path(path).stem}: rejected - {pose}")
            continue
        good.append((rgb, pose))
        print(f"{Path(path).stem}: roll {pose['roll']:.0f} (base {pose['base_roll']:.1f} from {pose['roll_source']}), {pose['seconds']:.1f}s")
        if a.preview:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            Image.fromarray(disc_roll.preview(rgb, pose, radius=spec["case_diameter_mm"] / 2)).save(Path(a.out) / f"preview_{Path(path).stem}.jpg", quality=90)
    print(f"watch lookup {t1 - t0:.1f}s   load + pose {t2 - t1:.1f}s for {len(a.photos)} photos")
    if a.preview or not good:
        return
    names, T = agent.render_order(good, spec, watch_dir, a.out, total=a.images, samples=a.samples)
    print("  ".join(f"{k} {v:.1f}s" for k, v in T.items()))
    print(f"{len(names)} images in {a.out}, {time.time() - t0:.1f}s in all")
    v = fit.assess(spec, circ, a.flat_mm)
    print(v["headline"] + ". " + " ".join(v["points"]))


if __name__ == "__main__":
    main()
