# run from the repository root
import json
import sys
from pathlib import Path

import pandas as pd
import timm
import torch
from safetensors.torch import load_file

sys.path.insert(0, "scripts")
import preprocess_lib as P  # PIL/numpy re-implementation of preprocess.json (no dghs-imgutils)

slug = "animetimm-caformer-b36"
d = Path("models") / slug
cfg = json.loads((d / "config.json").read_text())
tags = pd.read_csv(d / "selected_tags.csv")
model = timm.create_model(
    cfg.get("architecture") or cfg.get("model_name") or cfg["pretrained_cfg"]["architecture"],
    pretrained=False,
    num_classes=len(tags),
    **cfg.get("model_args", {}),
)
model.load_state_dict(load_file(str(d / "model.safetensors")), strict=True)
model.eval()

pp = P.parse_preprocess_json(json.loads((d / "preprocess.json").read_text()), key="test")
x = pp(P.load_rgb("fixtures/images/01_portrait.png"))[None]  # NCHW float32
with torch.inference_mode():
    logits = model(torch.from_numpy(x))[0]
probs = torch.sigmoid(logits).numpy()  # raw logits -> sigmoid

top = probs.argsort()[::-1][:10]
print([(str(tags["name"].iloc[i]), round(float(probs[i]), 6)) for i in top])
