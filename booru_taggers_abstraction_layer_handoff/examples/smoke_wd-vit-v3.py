# run from the repository root
import sys

import numpy as np
import onnxruntime as ort
import pandas as pd

sys.path.insert(0, "scripts")
import preprocess_lib as P

slug = "wd-vit-v3"
d = f"models/{slug}"
sess = ort.InferenceSession(f"{d}/model.onnx", providers=["CPUExecutionProvider"])
tags = pd.read_csv(f"{d}/selected_tags.csv")

# white pad square -> bicubic 448 -> BGR float32 [0,255] -> NHWC
x = P.wd_v3_preprocess(P.load_rgb("fixtures/images/01_portrait.png"), size=448, channel_order="BGR", scale="[0,255]")
probs = sess.run(None, {sess.get_inputs()[0].name: np.ascontiguousarray(x[None])})[0][0]  # sigmoid included

top = probs.argsort()[::-1][:10]
print([(str(tags["name"].iloc[i]), round(float(probs[i]), 6)) for i in top])
