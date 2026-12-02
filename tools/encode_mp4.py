"""PNG frames -> H.264 MP4 (run with ../.venv-models/bin/python, which has PyAV + libx264).
    .venv-models/bin/python tools/encode_mp4.py frames_dir out.mp4 --fps 25"""
import argparse, glob, os
import av
import numpy as np
from PIL import Image
p = argparse.ArgumentParser(); p.add_argument("frames"); p.add_argument("out"); p.add_argument("--fps", type=int, default=25)
a = p.parse_args()
files = sorted(glob.glob(os.path.join(a.frames, "*.png")))
assert files, "no frames"
w, h = Image.open(files[0]).size
c = av.open(a.out, "w"); s = c.add_stream("libx264", rate=a.fps); s.width, s.height = w - w % 2, h - h % 2
s.pix_fmt = "yuv420p"; s.options = {"crf": "26", "preset": "medium"}
for f in files:
    fr = av.VideoFrame.from_ndarray(np.asarray(Image.open(f).convert("RGB"))[:s.height, :s.width], format="rgb24")
    for pk in s.encode(fr): c.mux(pk)
for pk in s.encode(): c.mux(pk)
c.close(); print(f"{len(files)} frames -> {a.out} ({os.path.getsize(a.out)/1e6:.1f} MB)")
