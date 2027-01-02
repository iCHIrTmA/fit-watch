# fit-watch — project brief for Claude Code

fit-watch is a personal agent that lives on a Fly.io Sprite. A visitor gives it
**any watch** (official product link, model/reference number, or pasted specs) plus
**photos of their wrist** (and optionally their wrist measurements). The agent
researches the watch, builds it in 3D at true scale, and returns **10 photorealistic
images of that watch on their wrist**, plus a short **fit verdict** (does it overhang,
how it wears, thickness under a cuff).

This is a **prototype for the Fly.io Hack-mas hackathon**, not a product.

---

## 1. Hard constraints

- **Deadline:** submit on **Dec 28 or Dec 29, 2026** (hackathon closes Jan 1, 11:59 pm PST).
- **Hackathon rules:** must run on a Sprite, must use at least one Sprites connector,
  and all project code must be written during Hack-mas (from Dec 26, 00:00 PST).
  Write all code fresh. Do not copy older prototype scripts; this brief only carries
  measurements and lessons, not code.
- **Output:** images only (no video). **10 images per order.**
  1–10 wrist photos in → one full image per photo; spare slots are filled with
  close-up crops/variants of those renders (e.g. a tighter crop on the watch head,
  a second hand position).
- **Wait time:** target **≤ 60 s** from submit to all 10 images; **hard cap 90 s**.
  Lower render quality before exceeding 60 s. Use Replicate (GPU) **only** if CPU
  rendering cannot meet 90 s (current measurements say it can — see §2).
- **Realism is the product.** Correct true-to-spec dimensions, real dial print,
  believable steel/glass/leather, lighting that matches the photo, contact with skin.
- **Public, no payments, no accounts.** Needs rate limiting and auto-deletion of uploads.
- **Scale:** no coin/card required. Use the visitor's measurements (wrist circumference
  and/or flat wrist width). If none are given, estimate (see §7).

## 2. Environment (already set up)

- Sprite: `fit-watch-agent` (Sprites 2, region iad). 8 vCPU, ~8 GB usable RAM,
  99 GB disk. Ubuntu ("resolute"). `free` misreports memory (shows ~7 GB "used");
  real allocation of 3 GB works fine.
- System Python is 3.14 → **do not use it for Blender**. Use the venv:
  `source ~/fitwatch-env/bin/activate` (Python 3.13.18, created with uv).
- Installed in the venv: `bpy 5.3.1` (Blender as a Python module), `opencv-contrib-python 5.1`,
  `mediapipe 1.5`, `numpy 2.5`, `fastapi`, `uvicorn`, `pillow`, `requests`.
  Do **not** install `opencv-python-headless` alongside (conflicts with mediapipe's opencv-contrib).
- apt libs already installed for bpy/cv2: libx11-6 libxrender1 libxxf86vm1 libxfixes3 libxi6
  libxkbcommon0 libsm6 libice6 libgl1 libegl1 libglib2.0-0t64.
- **Render benchmark:** Cycles CPU, 700×700, 24 samples + OIDN denoise, metal sphere +
  glass disc → **2.3 s**. Expect a full watch scene at 3–4× that (≈7–10 s per image).
- **Free plan: 3 Sprites total.** Plan: `fit-watch-agent` (web + agent + also renders),
  `fit-watch-render-1`, `fit-watch-render-2` (forked from a checkpoint of a prepared
  render Sprite). A fork copies the **disk only**, not memory or processes, so each
  worker starts its render server at boot (systemd unit) and pre-imports bpy.
- Keep a Sprite awake during a job (`sprite-env keep-awake --for 10m`), otherwise it
  can sleep ~30 s after activity stops.

## 3. Connectors (Fly Sprites gateway)

Keys never enter the Sprite. Call:

```
http://sprite.internal/v1/gateway/<provider>/<connection_id>/<path>
```

No Authorization header; the gateway identifies the Sprite. List what this Sprite can
use: `GET http://sprite.internal/v1/gateway/list` (`connections[]` with `provider`, `id`, `gateway_base_url`).
Read `gateway_base_url` from that list at startup — don't hard-code ids. The provider name is
`anthropic` (API key; the linked-billing `claude` connector got stuck on a token refresh and was removed). (`https://api.sprites.dev/v1/gateway` returns 404 from inside the Sprite.)

- **Anthropic** → `/v1/messages` (header `anthropic-version: 2023-06-01`).
  Models: `claude-sonnet-5-5` for spec extraction + vision (picking/validating the
  face-on product photo); `claude-haiku-5-5` for chat replies and the fit verdict.
- **Firecrawl** → only `POST /v2/scrape`, `POST /v2/search`, `POST /v2/map` are forwarded.
  Gateway timeout 120 s. Free plan 1,000 credits/month: scrape = 1 credit/page,
  search = 2 credits/10 results. Cache everything.

## 4. User flow / UI

Single page (served by FastAPI on the agent Sprite, public service URL):
1. Watch box (one free-text field): URL, reference number, or pasted spec text.
   Optional: upload watch photos.
2. Wrist photos: 1–10 images. Guidance text: back of the left wrist, hand visible,
   good light, phone ~20–30 cm away, sharp focus.
3. Optional measurements: wrist circumference (cm or in) and flat wrist width (mm).
4. Submit → live progress (looking up watch → analysing photos → rendering n/10) →
   gallery of 10 images (download each / zip) + chat panel showing the spec sheet the
   agent found and its fit verdict. Visitor can ask follow-up questions in chat.

## 5. Architecture / files

```
fit-watch/
  app.py            FastAPI: routes, upload handling, job state (SQLite), static UI, rate limit
  agent.py          orchestration: run lookup ∥ wrist analysis, dispatch renders, collect, chat
  gateway.py        connector discovery + thin clients for Anthropic and Firecrawl
  watch_lookup.py   any input → WatchSpec JSON + product images; cache by reference number
  dial_texture.py   face-on product photo → dial.png (hands removed) + hands outline polygons
  watch_model.py    bpy: parametric watch from WatchSpec (+ dial texture, hands, strap)
  wrist_pose.py     photo + measurements → camera intrinsics + 4×4 watch pose + wrist proxy params
  lighting.py       photo → equirect HDR environment for Cycles
  render_worker.py  resident bpy server on each Sprite: receives job, renders cropped RGBA PNG
  composite.py      plate + render → final JPEG (strap clipping, grain, sharpness match)
  fit.py            fit verdict from WatchSpec + wrist measurements
  static/           index.html, app.js, styles.css
  data/watches/<ref>/  spec.json, product.jpg, dial.png, hands.json (cache)
  data/jobs/<id>/      uploads + outputs (delete after 24 h)
```

### WatchSpec (JSON)

```json
{
  "brand": "Seiko", "model": "Presage Craftsmanship Series", "reference": "SPB495J1",
  "case_shape": "round",
  "case_diameter_mm": 40.2, "lug_to_lug_mm": 48.0, "thickness_mm": 12.1,
  "lug_width_mm": 20, "crystal": "dual-curved sapphire",
  "case_finish": "polished", "case_color": "steel",
  "dial_color": "white enamel", "hands_color": "blued",
  "strap": {"type": "leather", "color": "black", "stitching": "grey"},
  "crown_side": "right",
  "product_image_url": "...", "source_urls": ["..."],
  "estimated_fields": ["lug_to_lug_mm"]
}
```

Missing lug-to-lug → estimate ≈ 1.19 × diameter for a round dress case; flag it as
estimated. Prototype scope: **round watches on straps or bracelets** (chronographs included).

## 6. The watch model (lessons from the SPB495 prototype)

Coordinate frame (watch local): **X → 3 o'clock (toward the hand), Y → 12 o'clock,
Z → out of the dial; origin = centre of the caseback where it touches skin. Units mm**
(set `scene.unit_settings.scale_length = 0.001` so depth of field is physical).
On a left wrist: crown points toward the hand, 12 o'clock points away from the wearer.

Reference proportions measured for the SPB495 (40.2 mm, 48 mm L2L, 12.1 mm, 20 mm lugs).
Scale these: radii by diameter/40.2, heights by thickness/12.1, lug length by L2L/48.

- **Case** = lathe (revolve) of profile (r, z), polished steel:
  `(0,0) (13,0) (15.5,0.2) (16.8,0.7) (17.3,1.3) (17.5,2.0) (17.6,2.25) (18.4,2.3) (18.6,2.33)
  (19.3,2.6) (19.8,3.15) (20.05,3.95) (20.15,4.9) (20.12,5.9) (20.0,6.7) (19.75,7.4) (19.55,7.8)
  (19.45,7.93) (19.32,8.04) (18.6,8.9) (18.0,9.55) (17.8,9.76) (17.68,9.86) (17.58,9.88) (17.5,9.84)
  (17.47,9.6) (17.46,8.0) (17.4,7.62) (16.9,7.56)` — wide sloped polished bezel, curved mid-case,
  stepped caseback. Use ~192 segments, edge-split ~38°.
- **Dial** disc r = 17.45 at z = 7.62, planar UVs, image texture. Material: base = texture,
  roughness 0.3, **coat weight 1.0, coat roughness 0.02** (glossy enamel), tiny noise bump on coat.
  Dial radius ≈ 0.865 × case radius in plan view.
- **Hands**: real geometry, not a textured card. Extrude the hand outlines from the dial
  photo: main hands at z 8.15–8.35, subdial hand 7.66–7.80, central pinion. Blued steel:
  base (0.012, 0.045, 0.26), metallic 1.0, roughness 0.10, light coat. (Bright blue looks fake.)
  If hands can't be isolated by colour/contrast, leave them printed in the dial texture.
- **Crystal**: **thin** dual-curved shell (not a solid block — a solid box crystal made a
  distorted grey band across the dial). Outer surface centre z 11.6 → edge 10.96 at r 16.9,
  short wall to z 9.9 at r 17.45; inner surface ≈ 0.9 mm below, parallel. Glass: transmission 1,
  roughness 0, IOR 1.5. **`visible_shadow = False`** on the crystal (otherwise the dial goes dark).
- **Lugs**: 4 extruded side profiles (y, z), thickness in x from 10.05 to 12.95 (strap gap =
  lug width): `(14,2.9) (14,7.95) (16.5,7.9) (18.5,7.55) (20.5,6.85) (22.3,5.85) (23.5,4.85)
  (24,3.95) (23.92,3.05) (23.45,2.45) (22,2.22) (20,2.36) (18,2.6)`. Bevel 0.75 mm, 6 segments,
  angle-limited; edge-split 32°. Spring bar at y = ±21.5, z ≈ 3.9.
- **Crown**: fluted onion crown at z = 5.0 on +X (tip at 23.1 mm, measured from the official photo;
  the earlier 25.2 was too long): lathe along X of
  `(0,19.95) (2.85,19.95) (3.25,20.15) (3.38,20.5) (3.38,21.55) (3.3,21.95) (3.05,22.4) (2.52,22.77)
  (1.57,23.0) (0,23.08)`, radius × (1 + 0.045·cos 24θ) on the cylindrical part; stem r 1.25.
- **Steel**: base (0.66, 0.66, 0.67), metallic 1, roughness from noise mapped 0.055–0.11
  (avoids CG-perfect highlights).
- **Strap**: mesh swept along a path from the spring bar, Bézier into an offset curve of the
  wrist cross-section, then following the wrist down; rounded-rect section, width = lug width
  tapering −2 mm over 45 mm, thickness 3.7 → 3.0 mm (padded at lugs). Black calf: base 0.0075,
  roughness ~0.45–0.65 (noise), specular 0.13, pores = Voronoi on **object** coordinates (UV
  coordinates stretch it), wrinkle noise bump, glossier painted edges (v < 0.02 or > 0.98),
  grey stitches 2 mm from edges (dash 2.4 mm, 68 % thread, colour 0.2).
- **Wrist proxy** (shadow catcher + occluder + skin reflections): superellipse cross-section
  in (y, z), extruded along X: half-width from measured flat wrist width (≈ 26.5 mm for a
  178 mm wrist), half-depth ≈ 22.5 mm, exponent 3.2, centre z = −depth + 0.7 (watch presses
  0.7 mm into skin). `is_shadow_catcher = True`; base colour = skin colour sampled from the
  photo (sRGB → linear, × 0.85) so polished steel reflects the right skin tone.

### Day 1 lessons (Dec 26)

- The profiles above really measure 40.3 mm across and 11.6 mm tall, so `watch_model.py` scales
  radii by diameter/40.3 and heights by thickness/11.6 (not 40.2 and 12.1).
- Lugs flare toward the case: about 0.18 mm of extra width per mm. Straight lugs don't match the photo.
- Import `bpy` before `bmesh`/`mathutils`.
- Dial: a soft cast shadow pulls the Hough circle off centre; refine on sharp edges only. Correct
  hand outlines for parallax and take them from luma at sub-pixel level (colour masks are jagged).
- Only blued hands on non-blue dials are extracted; other hands stay printed in the dial texture.
- Timings: new lookup 4–14 s, cached 0 s; studio render 1200², 96 samples = 28.9 s;
  700², 48 samples = 6.6 s.

### Orders without wrist photos or size (Dec 29)

Only the watch is required. No measurement typed in: `wrist_pose.AVERAGE` = 177 mm around, 56 mm across (order has `average: true`, and the
fit verdict says so). That is the mean of the 1,432 white men aged 25-40 in ANSUR II (US Army 2012; mean 176.7, median 177, SD 8.9). The 56 mm
is FLAT_RATIO x 177; NHANES III has 58-59 mm for white men in their 20s and 30s, but across the wrist bones, not where a watch sits.
The page defaults to inches (both boxes; cm and mm when switched), so the placeholders in `static/` say 7 in and 2.2 in. Without photos the app uses
`data/samples/*.jpg` (two of the user's own photos, used with their permission, git-ignored) as an example wrist. They go through the normal
pose code with the visitor's measurements, so the watch comes out at the right size. The order has `sample: true` and the page
says it is an example wrist. If the folder is empty, the app asks for a photo.

### Placing the watch (Dec 29)

- The preview draws the real watch (`disc_roll.draw_watch`: the design picture without background, warped onto the wrist, plus a strap). Every
  visitor can move it, on example wrists too: along the arm (`shift`, mm), around the wrist (`tilt`), rotate (`twist`), by dragging or
  sliders. `wrist_pose.retilt` applies the same three numbers to preview and render; the limits are `app.LIMITS`.
- The arm's direction in the photo is measured well: photos turned by 0-330 deg give the same placement. The roll around the wrist still scatters
  by 15-30 deg against the coins. Five Claude picks per photo with the new preview pictures all lean toward the camera and are no better.
- The example photos have their roll set by eye (`SAMPLE_ROLL`), and their skin is retouched for privacy (paler, marks on the hand evened out).

### Video (Dec 29)

- `clip.py` makes a 3 s loop from example photo 2: 19 angles rendered (about 45 s), blended to 72 frames, encoded with `imageio-ffmpeg`. No Claude.
  Offered as a button on finished orders with the example wrist only; uploaded photos (fingers, busy backgrounds) are untested.
- All 11 saved watches worked. Pictures always go first: a video waits between two angles while `pictures_due` is above 0.
- Four visitors at once (cached watch): pictures after 24, 34, 43 and 53 s, videos after 92 to 194 s; alone 14 s and 47 s. Same files for all.
- An order with video adds about 1.6 GB of memory. The Blender process ends itself when its server is gone.

### Wrist photos and videos on the check page (Dec 29)

- `POST /api/orders/<id>/photos` (up to 10 photos, or one video of 100 MB; 6 uploads per order) while the order is in `preview`. The first upload replaces
  the example wrist, later ones are added. The order has `adding: true` meanwhile and can't be rendered; `photo_set` counts up when the photos change.
- `wrist_video.py`: first 20 s, 18 frames, the two sharpest of each third are measured, up to three stills are kept. HDR is tone-mapped. ffmpeg is held to the
  MP4/MOV or WebM reader and local files, so a disguised playlist can't open addresses. Tested with videos made from the example photos, not a real phone video.

### Any wrist photo works (Dec 29)

- User's rule: wrist photos must be painless; assume, don't refuse. Only pictures without a real arm are refused, and then the example wrist is shown, so an
  order never stops there. There is no "Use anyway" button any more.
- `easy_arm` keeps the old path (left forearm, back of the wrist, no Claude). Anything else: Claude (`point_out`, one call, about 3 s) gives the arm's edges at the
  watch position, the hand and the side; `outline_near` refines the edges with GrabCut or assumes a straight arm; without Claude, `from_landmarks`.
- Claude mixes up left and right. Hand landmarks that all agree were right on every photo checked, so they decide. On a right wrist the watch is turned round
  (`pose["arm"]`), and the visitor has a "Turn round" button (twist near 180).
- Landmark roll is unreliable there, so it is held to 5 deg. Small wrists (mirror pictures) are cropped and measured again (`agent.closer`); small photos are enlarged.
- Cut-out photos: a pure white background is not a lamp, so `lighting.environment` caps the light on the dial there (`MOST_LIGHT`); other photos are unchanged.
- Tested on 23 stock and forum pictures with an arm (inner side, right arms, tattoos, mirror pictures, dark skin): all placed. A watch already worn is only partly covered.

### Loading watch (Dec 29)

- Every waiting state shows one inline SVG (`.clock` in `index.html`, copied by `clockCopy`), inspired by the Credor Eichi II (user's choice): white dial in a soft halo (no strap, lugs or crown), blue
  markers, crescent on the seconds hand, no brand name. CSS turns the seconds hand once in 60 s without ticking; the other hands move at true speed.

### Page look (Dec 30)

- User's choice: minimal and dreamy, matched to the loading watch. White porcelain, thin lines in `--blue` (#23408e, which also colours the watch), its periwinkle halo
  (`--halo`) instead of borders. The same watch runs in the first page's `.hero`. Watch (white) and wrist (blue-tinted) stay two clearly separate panels.

### Demo watch (Dec 30)

- The recorded demo uses the Credor Eichi II (`https://www.credor.com/en/lineup/detail/?no=GBLT999`). Its saved look (`data/watches/GBLT999-DEB6C0ED`) is tuned by hand and
  `pinned`: the automatic one came from a 560 px photo, with a blob for the crescent and a dotted seconds hand. Now from the page's 1000 px front photo.
- Known weakness of `dial_texture.build`: a blue logo can be taken for extra hands (it did here), and thin hand tips and specks stay in the texture.

### Case, lugs and strap from the photo (Jan 1)

- User's rule: the drawn watch must match the pasted product page for every brand, strap colour included.
- `photo_shape.py` measures the silhouette of a straight-on photo on a plain (or transparent) background: the true case edge (`measure_face` uses it, because
  crystal rings were taken for the bezel), the lug outline (`spec["shape"]["lugs"]`, built by `watch_model.measured_lug`) and the strap (`strap.png`, its colour
  in `strap.hex`; tiled by `photographed`). Two-tone bracelets: `strap.centre`. No plain photo: generic lugs and plain strap in the named colour, as before.
  `python photo_shape.py data/watches/<dir>` adds it to a saved watch.
- Photos: files named after the reference come first, files named after a sibling model are dropped (`own_photo`); SBGZ003J had got the face of SBGA415G. Up to 16 are
  fetched, 12 shown to Claude. Photos taken at an angle only help to describe the watch; they don't shape the 3D model.
- A link that leads to a list page (discontinued watch) is searched for by the reference in its address. The photos overrule the text on "round".
- Checked on all saved watches plus Tudor, NOMOS, IWC, Tissot, Longines and three Grand Seikos. Weak: Casio MDV-106 (slightly angled photo: bezel print uneven).

### Metal bracelets and integrated cases (Jan 1)

- Bracelets come from the photo too: `photo_shape.links` finds the link length, keeps one to four whole links as `strap.png` and the model repeats them as metal
  (`link_metal`) on a band with the width and taper measured in mm (`strap.widths`). Without a plain photo: the generic three-piece links.
- Integrated bracelets (Tissot PRX, `shape.integrated`): no step between lugs and strap, and the stated "lug width" (11 mm) is only the inner notch. The case is a solid slab as long
  as the stated lug to lug, and the bracelet starts there at its measured width (24 mm).
- `face.bezel` can be "fluted" (ridges or screws, from the photo); `face.tone` and `shape.crown` are metals that differ from the case. "white gold" is not yellow.
- `mask.png` keeps a picture's exact outline. If the page has only pictures under 800 px, an image search adds sharper ones.
- Limits: octagonal bezels (Royal Oak) get their screws and print but a round edge; Patek Nautilus is refused as not round.

## 7. Wrist pose without a coin (riskiest part — test early)

Goal: camera intrinsics + 4×4 pose of the watch frame + wrist proxy size, per photo.

- **Intrinsics from EXIF**: iPhone 14 main camera = 5.7 mm lens, f/1.5, sensor long side
  7.59 mm → `f_px = 5.7 / 7.59 × long_side_px` (≈ 3028 px for 4032 px). Apply EXIF rotation
  first. If EXIF is missing, assume a 26 mm-equivalent lens.
- **Landmarks**: MediaPipe Hands (wrist = 0, index MCP = 5, middle MCP = 9, pinky MCP = 17).
  Use its 3D world landmarks for the back-of-hand plane orientation.
- **Arm outline**: skin mask (HSV), then morphological **opening with a ~45 px (at ~1000 px
  scale) ellipse to remove thin structures** (wooden chair legs were skin-coloured and broke
  the arm axis), keep the largest component, close small gaps, fill holes. Forearm axis =
  Huber line fit through the midpoint of the **longest skin run** in each column near the wrist.
- **Watch position**: on the forearm axis, 1.5–2.5 cm proximal to the wrist landmark (just
  above the ulnar bone), on the dorsal surface.
- **Scale**: wrist flat width (mm) vs. measured silhouette width (px) at the watch position.
  Width from measurements: use the flat width if given; else ≈ 0.31–0.32 × circumference
  (178 mm → ~56 mm). No measurements → estimate from hand landmarks (knuckle span 5–17 ≈
  80 mm adult average) and default circumference 17 cm (now 17.7, see below).
- **Orientation**: Z (dial normal) = outward normal of the dorsal wrist surface (from the
  hand-plane normal blended with the silhouette geometry), X = forearm axis toward the hand
  projected into that plane, Y = Z × X. Validate on the user's coin photos (`data/test/`):
  the 24 mm coin gives ground-truth scale and tilt — report error in mm and degrees.
- (Optional path if a coin/card IS present: fit an ellipse to the coin's **top face only**
  (drop the rim on the lower side), rotate a virtual camera to look straight at the coin to
  remove perspective skew, tilt = arccos(b/a), depth = f × 12 mm / a.)

### Day 2 lessons (Dec 27)

- Extra installs: `scipy` (venv) and apt `libgles2` (MediaPipe needs it). The hand model downloads to `data/models/`.
- MediaPipe finds these cropped hands only with a wide border (450-900 px at 1000 px scale). Across 24 padded or
  rotated copies it tells reliably that the palm or thumb side is showing, but its roll angle is off by 20-30 deg
  on the coin photos. Roll is the weak link; Claude vision is the intended source, landmarks the fallback.
- Wrist section that fits the coins: half-width = flat/2 - 1.5, depth ratio 0.74, exponent 2.8. With the right roll,
  scale is within 2 % (leave-one-out). The forearm falls 18 deg away from the camera toward the hand.
  All of this is fitted to one wrist (three photos).
- Watch centre is 38 mm up the arm from where the hand starts to widen.
- Lighting: use the skin across the wrist as the light probe; keep the surroundings at the brightness the photo
  recorded. Lamp radius 8 deg, at least 35 deg above the dial.
- Coin truth: the coin's face is nearly colourless and its rim reflects skin, so a strict chroma threshold isolates it.

### Roll by disc comparison (Dec 27)

- Asking Claude for the angle directly is erratic (-30 to 65 deg on one photo). Picking the disc that lies flat is better
  but one pick scatters by about 16 deg. Since Dec 28 the hand landmarks are the default roll and `--disc-pick` uses one pick.
- Neither meets the tilt target, so the visitor checks a disc preview and can tilt it: `estimate` once, then `retilt`.
- `cv2.seamlessClone` silently does almost nothing in this OpenCV build; `coin_truth.py` blends by hand.

## 8. Lighting, render, composite

- **Lighting**: build an equirect HDR from the photo: Blender maps u = 0.5 − atan2(y, x)/2π (measured),
  v = elevation/π + 0.5. With the camera at the origin looking down −Z, zenith = behind the
  camera (ceiling + the photographer), nadir = what's behind the arm. Wrap the blurred photo
  background around the horizon, add a soft warm-white ceiling, 1–2 lamps (estimate from
  highlights on the skin), and a **dark blob near the zenith for the photographer + phone** —
  its reflection in steel and crystal is a big realism cue. World strength ≈ 2.15 for an indoor
  ISO-400 photo; then match exposure to the plate.
- **Camera**: lens 5.7 mm, sensor fit to the long side, DOF on, focus = watch depth, f/1.5.
- **Cycles**: CPU, OIDN denoise, adaptive sampling, film transparent, Standard view transform,
  caustics off, `blur_glossy` 0.5, bounces max 10 / glossy 6 / transmission 10.
  Render only a border around the projected watch+strap bbox (pixel-aligned ints, crop on);
  record the offset. Start at 32–64 samples and tune to the time budget.
- **Composite**: 16-bit straight-alpha PNG over the plate.
  - Feather the render's alpha to 0 over ~35 px at the crop edges (else a rectangular
    shadow seam appears on the skin).
  - Final alpha = render alpha × max(arm mask, head hull). Head hull = convex hull of the
    projected case cylinder + lugs + crown (the case may legitimately rise above the wrist
    silhouette; the strap must not hang past the arm). Erode the arm mask ~5 px.
  - 0.5 px blur (× image scale) and sensor grain (σ ≈ 2.6 luma + 1.2 chroma) on inserted pixels.
- **Dial texture** (`dial_texture.py`): find the case circle (Hough), crop the dial
  (≈ 0.865 × case radius); hands = pixels differing from the dial colour (blue for blued hands)
  → dilate ~17 px → inpaint; flatten illumination by dividing by a morphological-closing +
  Gaussian background; under the hands fill with a **closing-based** level (a max/dilate fill
  left bright streaks); upscale 2× + unsharp mask. Save hand outlines (approxPolyDP) as
  polygons in mm for extrusion.

## 9. Performance plan (≤ 60 s target, 90 s cap)

| Stage | Where | Budget |
|---|---|---|
| upload + EXIF + resize to ~2,000 px long side | agent | 2–3 s |
| watch lookup (cached = 0 s; new ≈ 15–25 s) ∥ wrist pose (1–2 s/photo) | agent | ≤ 25 s |
| 10 renders split 4 / 3 / 3 across the 3 Sprites, ~7–10 s each | all | 25–35 s |
| composite + grain | agent | 1–2 s each |

Pre-build and cache a handful of popular references (SPB495J1 first). Log per-stage timings
for every job and show them in a debug panel.

### Day 3 results (Dec 28, one Sprite)

- 10 photos: 73 s in all (8 s analysis, 64 s for rendering and compositing); 1 photo with 9 close-ups: 9 s.
- 32 samples, bounces 8/4/6, watch crop at most 700 px: about 6 s per render, of which 1.7 s is fixed cost.
  `adaptive_min_samples` must be set (8); the automatic minimum is above 32. Several render processes gain about 4 %.
- Persistent data: overwriting an image's pixels is NOT picked up; give the world a new image per photo.
- The app process must not import bpy; Blender runs in a spawned process owned by `agent.Renderer`.
- iPhone JPEGs open as format "MPO". Product pages show sibling colours, so the photo must match the spec's dial colour.
- Visitors' pasted specs and links never overwrite the shared watch cache.
- The app is the Sprite's `http` service (port 8080). Automation `purge-orders` deletes expired orders hourly.

### Real watch designs (Dec 28)

- If the scraped pages have no straight-on photo, Firecrawl image search (`sources: ["images"]`) finds one. Photos with
  reflections on a dark bezel rank last (`bezel_glare`).
- Claude's coordinates on a photo are 10-20 % off. The face is measured by finding the centre and all full circles by image
  analysis; Claude only says which numbered circle is the bezel and which is the dial (`measure_face`).
- `spec["face"]` = dial ratio, bezel kind, pushers, crown; without it the SPB495 proportions apply. Printed bezels use
  `bezel.png`. Bracelets are always drawn as three-piece links. Hands stay printed in the dial unless blued.
- New lookups and chat need Anthropic credit; cached watches don't.

### Never a blank watch (Dec 29)

- The dial centre was sometimes found beside the real one, which cut numbers off. `locate_centre` tries several starting circles.
- `check_design`: Claude compares the cut-out dial with the photo (complete, hands visible, same watch). Unchecked dials are deleted and
  `build_watch` raises without `dial.png`. Order of sources: visitor's pictures, exact version, closest version (`spec["design"]` = yours / exact / similar).
- No design: the order waits in stage `design` with its wrist photos in memory, and the visitor adds links, details or pictures
  (`POST /api/orders/<id>/design`, 6 per order, also after rendering, for about an hour). Results go to `model<n>/` in the order, never to the shared cache.
- YouTube: title, description/transcript, cover and the three frames at `i.ytimg.com/vi/<id>/maxres1-3.jpg`. The video is not downloaded.
- Without Firecrawl credit, links are read directly; searching by name is not possible. Without Anthropic, only cached watches work.

### Reading whole product pages (Dec 29)

- Scrape with `onlyMainContent: False`: "main content" drops folded sections, which is where makers keep technical data (Omega).
- `readable` keeps every passage about sizes however far down it is; `hidden_facts` adds JSON-LD and script data; title and address count too.
- Sizes a pasted page lacks are searched for on the web (`fill_gaps`) before anything is estimated or asked.
- Some makers' servers (Omega, Hamilton) never answer the Sprite directly: after one timeout, stop trying.

### Pictures from sites that refuse downloads (Dec 29)

- Omega's and Hamilton's servers never send their pictures to the Sprite, so the right photo was known but could not be fetched. The scrape now also returns a
  full-page screenshot (same 1 credit). `pictures_on` lets Claude point at the watch photos on it and cuts them out (`<page>#photo1`). Order: the page's
  pictures, then its screenshot, then image search.
- `linked_images` collects every picture address in the page's code (lazy-loaded galleries too); the ten best are tried.

### Addresses (Dec 29)

- The app: https://fit-watch-agent-3fj7.sprites.app (Sprite name + organisation code; the long `http--...` address works too).
- https://fit-watch.fly.dev only forwards there (`redirect/`, one small Fly machine that sleeps when idle). It must stay a redirect: behind a proxy all
  visitors would share one address and so one order limit.

## 10. Safeguards (public demo)

Per-IP rate limit (10 orders/hour), daily global cap, Sprite spend limit,
max 10 photos × 15 MB, reject photos with no hand/wrist detected, delete
`data/jobs/*` after 24 h, never log photo contents.

## 11. Milestones

- **Day 1 (Dec 26):** `python watch_lookup.py "Seiko SPB495"` and
  `python watch_lookup.py <seiko url>` → spec.json + product image + dial.png;
  `python watch_model.py data/watches/SPB495J1` → renders a studio test image of the 3D watch.
- **Day 2 (Dec 27):** `python run_order.py <photos…> --watch SPB495J1 --wrist-cm 17.8` →
  10 composited images in < 90 s on the 3 Sprites; pose error checked on the coin photos.
- **Day 3 (Dec 28):** web UI + chat + fit verdict, tune toward 60 s and realism,
  rate limits, demo recording, post on X tagging @flydotio, submit.
- **Dec 29:** buffer only.

## 12. Test data

Put in `data/test/`: the user's wrist photos (iPhone 14, 3024×4032 after EXIF rotation;
three of them have an old ₱1 coin, 24 mm, on the wrist for ground truth) and the SPB495J1
product photos (official face-on white-background image is the dial source). The user's
wrist: 7 in (178 mm) circumference, flat width ≈ 55–57 mm from the coin photos, left wrist.
