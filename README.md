# fit-watch

See any round watch on your own wrist, at true size, before you buy it.

Name a watch, and if you like add 1 to 10 photos of your wrist, its size, or both. fit-watch looks the watch up, builds it in 3D from its real
dimensions and dial, and returns 10 pictures of it on your wrist, plus a plain answer on how it fits.

**Try it:** https://fit-watch.fly.dev (opens the app on its Sprite, https://fit-watch-agent-3fj7.sprites.app)

Built for the Fly.io Hack-mas hackathon. It is a prototype: the pictures are renderings, so check the maker's specs before you buy.

## How to use it

1. **Name the watch.** Use the brand and reference number, a product or YouTube link, or pasted specs. You can add your own pictures of it.
2. **Add wrist photos.** Any photo with your wrist in it works, left or right. Best is a bare wrist, close up and in good light.
   Or type in the distance around your wrist or its width across the top. Both are optional: without
   photos you see the watch on an example wrist scaled to your size, and without a size it uses an average man's wrist (7 inches, 17.7 cm, around).
3. **Check the watch and the angle.** You see the 3D watch before anything is rendered. If it isn't right, add links, pictures, a
   YouTube video or details such as "green dial, 38 mm". The preview shows it on your wrist: drag it, or use the sliders to move, turn and rotate it. You can also add wrist photos or a short video here; from a video, up to three clear stills are used.
4. **Get 10 pictures**, a fit verdict, the spec sheet and a chat about the watch. You can still correct the watch and render again.
5. **Make a video** (example wrist only): 3 seconds of the watch on a gently moving wrist, in about a minute.

fit-watch never draws a blank watch. If it can't find the exact version, it shows the closest one and says so. If it finds no clear
picture of the dial and hands, it asks you for a link or a picture.

## How it works

| Step | What happens | Code |
|---|---|---|
| Look up | Firecrawl searches and reads pages; Claude extracts the specs and picks a straight-on photo | `watch_lookup.py`, `gateway.py` |
| Dial | Image analysis measures the face and cuts out the dial; Claude checks that it is complete and shows the hands | `dial_texture.py` |
| Watch | Blender builds case, bezel, dial, hands, crystal and strap in millimetres | `watch_model.py` |
| Wrist | MediaPipe and the arm's outline give the position, scale and angle on each photo | `wrist_pose.py`, `disc_roll.py` |
| Light | The room's light is estimated from the photo | `lighting.py` |
| Picture | Blender Cycles renders the watch and it is blended into the photo | `render_worker.py`, `composite.py` |
| Video | 19 rendered angles, blended into a 3 second loop | `clip.py` |
| Web app | FastAPI, SQLite and a page in plain JavaScript | `app.py`, `agent.py`, `static/` |

Everything runs on one Fly.io Sprite, on the CPU. Claude (Anthropic) and Firecrawl are reached through Sprites connectors, so the
code and the Sprite hold no API keys.

## Privacy and limits

- Uploaded files are deleted once they are measured. A working copy stays in memory for about an hour so you can correct the watch.
  Orders and pictures are deleted after 24 hours.
- 10 orders per hour per visitor, 60 orders per day in total. Visitor addresses are stored only as a salted hash.
- Round watches only. Bracelets are drawn with plain three-piece links.
- The angle on the wrist is an estimate, which is why you can adjust it.
- From a YouTube video it uses the title, description and a few still frames, not the whole video.

## Run it yourself

You need a Sprite with Anthropic and Firecrawl connectors, and Python 3.13 (Blender's module does not support 3.14).

```sh
uv venv --python 3.13 ~/fitwatch-env && source ~/fitwatch-env/bin/activate
uv pip install bpy opencv-contrib-python mediapipe numpy scipy fastapi uvicorn python-multipart pillow pillow-heif requests imageio-ffmpeg
python app.py                                                 # http://localhost:8080
```

From the command line:

```sh
python watch_lookup.py "Seiko SPB495"                         # specs, photo and dial
python watch_model.py data/watches/SPB495J1                   # studio picture of the 3D watch
python run_order.py wrist.jpg --watch SPB495J1 --wrist-cm 17.8  # 10 pictures in out/order
```

`CLAUDE.md` holds the full project brief, measurements and lessons learned.
