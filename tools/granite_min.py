"""Minimal Granite test on one crop, eager attention."""
from __future__ import annotations
import json, time, sys
from pathlib import Path
from PIL import Image
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from transformers import AutoModelForImageTextToText, AutoProcessor
from docling.utils.otsl import parse_otsl_output

doc_id = "c272b5e0f77e31355dd9abb93ca48f1a4abf3990f60d34552da6329c6cdff074"
doc_dir = Path("data") / doc_id
document = json.loads((doc_dir / "document.json").read_text(encoding="utf-8"))
blocks = {b["id"]: b for p in document["pages"] for b in p["blocks"]}
roi = next(r for r in document["rois"] if r["kind"]=="table" and r["id"]=="p0001_b016")
img = Image.open(roi["image_path"]).convert("RGB")
print("image", img.size, flush=True)

art = Path(r"D:\models")
t0 = time.perf_counter()
processor = AutoProcessor.from_pretrained(art / "ibm-granite--granite-vision-4.1-4b", trust_remote_code=False)
print("processor", round(time.perf_counter()-t0,1), flush=True)
t0 = time.perf_counter()
model = AutoModelForImageTextToText.from_pretrained(
    art / "ibm-granite--granite-vision-4.1-4b",
    device_map="cpu",
    dtype=torch.bfloat16,
    attn_implementation="eager",
    trust_remote_code=False,
)
model.eval()
print("loaded", round(time.perf_counter()-t0,1), flush=True)

conv = [{"role":"user","content":[{"type":"image"},{"type":"text","text":"<tables_otsl>"}]}]
text = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[img], return_tensors="pt", padding=True, do_pad=True)
print("inputs", inputs["input_ids"].shape, flush=True)

t1 = time.perf_counter()
with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=4, use_cache=False, do_sample=False)
print("generated", out.shape, "in", round(time.perf_counter()-t1,1), flush=True)
gen = out[0, inputs["input_ids"].shape[1]:]
raw = processor.decode(gen, skip_special_tokens=True)
print("raw len", len(raw), flush=True)
print("RAW PREVIEW:", raw[:300], flush=True)
seq, cells, nr, nc = parse_otsl_output(raw)
print("parsed", nr, "x", nc, "cells", len(cells), flush=True)
