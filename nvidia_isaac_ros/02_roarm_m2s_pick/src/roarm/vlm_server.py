"""Local vision-language model server: Qwen2.5-VL grounds a pick-and-place instruction in a camera image.

  POST /ground {"image": <base64 PNG>, "instruction": "put the red cube on the blue one"}
    -> {"pick":  {"label": "red cube",  "box": [x0, y0, x1, y1]} | null,
        "place": {"label": "blue cube", "box": [...]} | {"label": "tray", ...} | null,
        "raw": "<model text>", "ms": 1234}
  Boxes are in pixels of the image that was sent.

  ../../.venv-models/bin/python src/roarm/vlm_server.py            (runs in the models venv, not in Isaac Sim)
"""
import argparse
import base64
import io
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
parser.add_argument("--port", type=int, default=8767)
args = parser.parse_args()

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda").eval()
processor = AutoProcessor.from_pretrained(args.model)
lock = Lock()

PROMPT = """You control a small robot arm. The image is from the camera on the arm, looking down at a table.
The dark/grey shapes at the bottom of the image are the robot's own claw and arm: never select them.
Instruction: "{instruction}"
Find the object the robot must pick up, and where it must put it.
Answer with JSON only, in this format:
{{"pick": {{"label": "<object>", "bbox_2d": [x1, y1, x2, y2]}}, "place": {{"label": "<target>", "bbox_2d": [x1, y1, x2, y2]}}}}
If the place target is not visible in the image, use "place": {{"label": "<target>", "bbox_2d": null}}."""


def _box(entry, sx, sy):
    if not isinstance(entry, dict):
        return None
    b = entry.get("bbox_2d")
    out = {"label": str(entry.get("label", ""))}
    if isinstance(b, (list, tuple)) and len(b) == 4:
        out["box"] = [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]
    else:
        out["box"] = None
    return out


@torch.no_grad()
def ground(img, instruction):
    messages = [{"role": "user", "content": [{"type": "image", "image": img},
                                             {"type": "text", "text": PROMPT.format(instruction=instruction)}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[img], return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=160, do_sample=False)
    raw = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    # Qwen2.5-VL answers in pixels of the resized image it saw (multiples of 28): scale back to the sent image
    gh, gw = [int(v) for v in inputs["image_grid_thw"][0][1:]]
    sx, sy = img.width / (gw * 14), img.height / (gh * 14)
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        data = {}
    return {"pick": _box(data.get("pick"), sx, sy), "place": _box(data.get("place"), sx, sy), "raw": raw}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path != "/ground":
            self.send_error(404)
            return
        t = time.time()
        img = Image.open(io.BytesIO(base64.b64decode(req["image"]))).convert("RGB")
        with lock:
            body = ground(img, req["instruction"])
        body["ms"] = 1000 * (time.time() - t)
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


print(f"VLM server on 127.0.0.1:{args.port} ({args.model})", flush=True)
ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
