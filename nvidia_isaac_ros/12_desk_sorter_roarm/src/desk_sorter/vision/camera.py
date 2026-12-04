"""Camera sources. Every source returns RGB uint8 HxWx3 from read().

  OpenCVCamera     USB webcam via cv2.VideoCapture (index or device path; resolution/fps from config/camera.yaml)
  ReplaySource     image folder (sorted *.png/*.jpg) or a video file, looped; for offline debugging of detectors
  SyntheticCamera  calls a render function (tests, mock demo with --world camera --camera synthetic)
  SimCamera        02's RoArmSim scene camera (Isaac Sim; main thread only), with its ideal CameraModel
make_camera(cfg_source, ...) builds one from the `source:` block of config/camera.yaml.
"""
import glob
import os
import threading

import numpy as np


class CameraSource:
    main_thread_only = False

    def read(self):
        raise NotImplementedError

    def close(self):
        pass


class OpenCVCamera(CameraSource):
    def __init__(self, index=0, width=1920, height=1080, fps=30, warmup_frames=5, fourcc="MJPG", autofocus=False):
        """Most 1080p USB webcams deliver 1080p at 30 fps only as MJPG. Autofocus off: focus changes move the
        image slightly, which breaks the calibration (set a fixed focus once, re-check with calibrate --check)."""
        import cv2

        self.cv2 = cv2
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"camera {index!r} did not open (macOS: allow camera access for the terminal; "
                               f"Linux: ls /dev/video*)")
        if fourcc:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        self.cap.set(cv2.CAP_PROP_FPS, int(fps))
        if not autofocus:
            self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        self.lock = threading.Lock()
        for _ in range(int(warmup_frames)):      # auto-exposure settles
            self.cap.read()
        ok, f = self.cap.read()
        if not ok:
            raise RuntimeError(f"camera {index!r} opened but returns no frames")
        self.size = (f.shape[1], f.shape[0])
        if self.size != (int(width), int(height)):
            print(f"[camera] asked for {width}x{height}, got {self.size[0]}x{self.size[1]}", flush=True)

    def read(self):
        with self.lock:
            self.cap.grab()                      # drop the buffered (stale) frame
            ok, f = self.cap.read()
        if not ok:
            raise RuntimeError("camera read failed")
        return self.cv2.cvtColor(f, self.cv2.COLOR_BGR2RGB)

    def close(self):
        self.cap.release()


class ReplaySource(CameraSource):
    def __init__(self, path, loop=True):
        import cv2

        self.cv2, self.loop = cv2, loop
        self.files, self.cap, self.i = None, None, 0
        if os.path.isdir(path):
            self.files = sorted(f for ext in ("png", "jpg", "jpeg", "bmp")
                                for f in glob.glob(os.path.join(path, f"*.{ext}")))
            if not self.files:
                raise RuntimeError(f"no images in {path}")
        elif os.path.isfile(path) and path.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
            self.files = [path]
        else:
            self.cap = cv2.VideoCapture(path)
            if not self.cap.isOpened():
                raise RuntimeError(f"cannot open video {path}")

    def read(self):
        if self.files is not None:
            f = self.files[min(self.i, len(self.files) - 1)]
            self.i = (self.i + 1) % len(self.files) if self.loop else self.i + 1
            img = self.cv2.imread(f, self.cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"unreadable image {f}")
            return self.cv2.cvtColor(img, self.cv2.COLOR_BGR2RGB)
        ok, f = self.cap.read()
        if not ok and self.loop:
            self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, 0)
            ok, f = self.cap.read()
        if not ok:
            raise RuntimeError("video ended")
        return self.cv2.cvtColor(f, self.cv2.COLOR_BGR2RGB)


class SyntheticCamera(CameraSource):
    def __init__(self, render):
        self.render = render

    def read(self):
        return self.render()


# 02 sim_env.py: scene camera = add_look_at_camera(eye=(0.40, -0.26, 0.30), target=(0.09, 0.05, 0.03), focal=15),
# rendered at IMG x IMG (256). USD default horizontal aperture 20.955 mm.
SIM_SCENE_EYE, SIM_SCENE_TARGET, SIM_SCENE_FOCAL, USD_APERTURE = (0.40, -0.26, 0.30), (0.09, 0.05, 0.03), 15.0, 20.955


class SimCamera(CameraSource):
    """Isaac scene camera via 02's RoArmSim.observe(). Touch only from the main thread (Isaac is not thread-safe)."""
    main_thread_only = True

    def __init__(self, sim):
        self.sim = sim

    def read(self):
        return np.ascontiguousarray(self.sim.observe()["scene"][..., :3])

    @staticmethod
    def model(size=256):
        """Ideal model of the scene camera (USD camera: up = world +z projected). UNVERIFIED against Isaac's render."""
        from desk_sorter.vision.geometry import CameraModel

        hfov = 2 * np.degrees(np.arctan(USD_APERTURE / 2 / SIM_SCENE_FOCAL))
        return CameraModel.look_at(SIM_SCENE_EYE, SIM_SCENE_TARGET, (size, size), hfov, up=(0, 0, 1.0))


def make_camera(src, sim=None, synthetic_render=None):
    """src: dict from camera.yaml `source:` ({kind: opencv|replay|synthetic|sim, ...}) or a CLI string: an integer
    (webcam index), a path (folder/video/image), 'sim' or 'synthetic'."""
    if isinstance(src, str):
        if src in ("sim", "synthetic"):
            src = {"kind": src}
        elif src.isdigit():
            src = {"kind": "opencv", "index": int(src)}
        elif src.startswith("/dev/"):
            src = {"kind": "opencv", "index": src}
        else:
            src = {"kind": "replay", "path": src}
    kind = src.get("kind", "opencv")
    if kind == "opencv":
        kw = {k: src[k] for k in ("index", "width", "height", "fps", "warmup_frames", "fourcc", "autofocus") if k in src}
        return OpenCVCamera(**kw)
    if kind == "replay":
        return ReplaySource(src["path"], loop=src.get("loop", True))
    if kind == "sim":
        if sim is None:
            raise ValueError("camera source 'sim' needs the Isaac backend (--backend sim)")
        return SimCamera(sim)
    if kind == "synthetic":
        if synthetic_render is None:
            raise ValueError("synthetic camera needs a render function (mock world)")
        return SyntheticCamera(synthetic_render)
    raise ValueError(f"unknown camera kind {kind!r}")
