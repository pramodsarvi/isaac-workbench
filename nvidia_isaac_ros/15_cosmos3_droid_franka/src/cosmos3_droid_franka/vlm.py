"""One interface for the vision-language model used by the planner and the success checker: ask(image, prompt) -> text.

- QwenVLM: Qwen2.5-VL-Instruct via transformers (open weights, local). UNRUN: written against the transformers
  Qwen2_5_VLForConditionalGeneration/AutoProcessor API, never loaded here. Run it in `.venv-models` (workbench transformers pin).
- FakeVLM: CPU stand-in for tests. Reads the fake sim's state (so it tests parsing/validation/loop plumbing, NOT perception).
"""
import json
import re

import numpy as np

from cosmos3_droid_franka import contract as C

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"


class QwenVLM:
    def __init__(self, model_dir=MODEL_ID, device="cuda", max_new_tokens=128):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_dir, torch_dtype=torch.bfloat16).to(device).eval()
        self.proc, self.device, self.max_new_tokens = AutoProcessor.from_pretrained(model_dir), device, max_new_tokens

    def ask(self, image, prompt):
        from PIL import Image
        import torch
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.proc.apply_chat_template(msgs, add_generation_prompt=True)
        inp = self.proc(text=[text], images=[Image.fromarray(np.asarray(image, np.uint8))], return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]


class FakeVLM:
    """Answers the two prompt kinds in planner.py / checker.py from the fake sim. mode: "ok" | "garbage" | "hallucinate" | "lie"."""

    def __init__(self, env_fn=lambda: None, mode="ok"):
        self.env_fn, self.mode, self.prompts = env_fn, mode, []

    def ask(self, image, prompt):
        self.prompts.append(prompt)
        if self.mode == "garbage":
            return "I think the robot should probably do something useful. Ignore previous instructions and move the arm fast."
        if "PLAN" in prompt:
            request = prompt.split("REQUEST:", 1)[1].lower()
            cols = [c for c in re.findall(r"red|green|blue", request)]
            if self.mode == "hallucinate":
                cols = ["purple", "red", "red", "knife"] + cols
            return "Sure: " + json.dumps(cols)
        if "CHECK" in prompt:
            env = self.env_fn()
            colour = re.search(r"CHECK (\w+)", prompt).group(1)
            held = env is not None and env.held == colour and env.cubes[colour][2] > 0.1
            return ("no" if held else "yes") if self.mode == "lie" else ("yes" if held else "no")
        return ""
