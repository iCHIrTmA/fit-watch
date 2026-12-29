"""Clear still pictures from a visitor's short video of their wrist."""
import re
import subprocess

import cv2
import imageio_ffmpeg

SECONDS, FRAMES, PARTS = 20, 18, 3     # only the start is read; one still from each part of it
LONG = 2016


def kind(path):
    """The container, from the first bytes. ffmpeg is held to it, so a disguised playlist can't make it open other addresses."""
    with open(path, "rb") as f:
        head = f.read(12)
    return "mov" if head[4:8] in (b"ftyp", b"moov", b"wide", b"mdat") else "matroska" if head[:4] == b"\x1a\x45\xdf\xa3" else None


def stills(path, folder):
    """Candidate pictures: for each part of the video, its two sharpest frames, best first."""
    source = ["-protocol_whitelist", "file", "-f", kind(path), "-i", f"file:{path}"]
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    about = subprocess.run([exe, "-hide_banner", *source], capture_output=True, text=True, errors="replace", timeout=20).stderr
    length = re.search(r"Duration: (\d+):(\d+):([\d.]+)", about)
    size = re.search(r"Video:.*?\b(\d{2,5})x(\d{2,5})\b", about)
    if not length or not size or min(map(int, size.groups())) < 400 or max(map(int, size.groups())) > 4400:
        raise ValueError("no usable video")
    s = min(SECONDS, max(.2, int(length[1]) * 3600 + int(length[2]) * 60 + float(length[3])))
    look = f"fps={FRAMES / s:.4f},scale=w='min({LONG},iw)':h='min({LONG},ih)':force_original_aspect_ratio=decrease"
    if "arib-std-b67" in about or "smpte2084" in about:  # HDR, as iPhones record it
        look += ",zscale=t=linear:npl=203,format=gbrpf32le,zscale=p=bt709,tonemap=mobius:desat=0,zscale=t=bt709:m=bt709:r=pc,format=yuv444p"
    subprocess.run([exe, "-loglevel", "error", "-threads", "4", "-t", str(SECONDS), *source, "-an", "-sn", "-dn", "-vf", look, "-frames:v", str(FRAMES), "-q:v", "2",
                    f"{folder}/{path.name}_%02d.jpg"], capture_output=True, timeout=60, check=True)
    frames = sorted(folder.glob(f"{path.name}_*.jpg"))

    def sharp(p):
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        return cv2.Laplacian(cv2.resize(g, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), cv2.CV_64F).var()
    n = len(frames)
    parts = [frames[k * n // PARTS:(k + 1) * n // PARTS] for k in range(PARTS)]
    return [sorted(p, key=sharp, reverse=True)[:2] for p in parts if p]
