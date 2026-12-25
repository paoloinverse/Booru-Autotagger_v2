# Booru-Style Taggers: Framework Grouping & Unified Abstraction Architecture

This document organizes the 17 candidate image taggers by **execution framework** so you can design a clean, minimal-dependency inference architecture with shared base classes and swappable preprocessing/tag-mapping adapters.

---

## 1. Models Grouped by Framework

> **Note on Overlap:** Several models ship weights for both PyTorch and ONNX Runtime. They are listed under their **primary/recommended** group for a unified pipeline, with cross-compatibility noted in the table.

### Group A: PyTorch + `timm` (`hf-hub:` Native) — *12 Models*
*Best choice if you want a single Python/PyTorch stack, GPU batching, BF16/FP16 autocast, and optional pre-logits embedding extraction.*

| Model | Gated | Preprocessing Profile | Tag Metadata File | Also Supports ONNX? |
| :--- | :--- | :--- | :--- | :--- |
| `animetimm/caformer_b36.dbv4-full` | Yes | `preprocess.json` (RGB, white `PadToSize` + resize) | `selected_tags.csv` | Yes |
| `animetimm/convnextv2_huge.dbv4-full` | Yes | `preprocess.json` (RGB, white `PadToSize` + resize) | `selected_tags.csv` | No |
| `animetimm/eva02_large_patch14_448.dbv4-full` | Yes | `preprocess.json` (RGB, white `PadToSize` + resize) | `selected_tags.csv` | Yes |
| `animetimm/swinv2_base_window8_256.dbv4-full` | Yes | `preprocess.json` (RGB, white `PadToSize` + resize) | `selected_tags.csv` | Yes |
| `animetimm/vit_giantopt_patch16_siglip_384.dbv4-full` | Yes | `preprocess.json` (RGB, white `PadToSize` + resize) | `selected_tags.csv` | No |
| `animetimm/eva_giant_patch14_560.dbv4-full` | Yes | `preprocess.json` (RGB, white `PadToSize` + resize) | `selected_tags.csv` | No |
| `SmilingWolf/wd-eva02-large-tagger-v3` | No | WD v3 (448×448, white square pad, **BGR**) | `selected_tags.csv` | Yes (Dynamic Batch) |
| `SmilingWolf/wd-vit-large-tagger-v3` | No | WD v3 (448×448, white square pad, **BGR**) | `selected_tags.csv` | Yes (Dynamic Batch) |
| `SmilingWolf/wd-swinv2-tagger-v3` | No | WD v3 (448×448, white square pad, **BGR**) | `selected_tags.csv` | Yes (Dynamic Batch) |
| `SmilingWolf/wd-convnext-tagger-v3` | No | WD v3 (448×448, white square pad, **BGR**) | `selected_tags.csv` | Yes (Dynamic Batch) |
| `SmilingWolf/wd-vit-tagger-v3` | No | WD v3 (448×448, white square pad, **BGR**) | `selected_tags.csv` | Yes (Dynamic Batch) |
| `ashen-sensored/wd-eva02-tagger-2026-canary` | No | WD v3-compatible (`wdv3-timm`) | `selected_tags.csv` | No |

* **Unified Abstraction Layer (`TimmTaggerBackend`):**
  * **Core Dependencies:** `torch`, `torchvision`, `timm`, `safetensors`, `huggingface_hub`, `pillow`, `pandas`.
  * **Model Loading:** `timm.create_model(f"hf-hub:{repo_id}", pretrained=True).eval().to(device)`.
  * **Forward Pass:** Batched `torch.Tensor` `[B, 3, H, W]` → `torch.sigmoid(logits)` (with optional `model.forward_features(x)` / `model.forward_head(feats, pre_logits=True)` for embeddings).
  * **Pluggable Adapters Needed:**
    1. `Preprocessor`: Either `WDPreprocessor` (square pad + BGR) or `AnimeTimmPreprocessor` (parses `preprocess.json` directly into standard `torchvision.transforms`).
    2. `TagDecoder`: Standard CSV reader for `selected_tags.csv`.

---

### Group B: ONNX Runtime (`onnxruntime`) — *3 ONNX-First Models (+8 Cross-Compatible)*
*Best choice for lightweight deployment, C++/Rust/Python parity, or avoiding custom PyTorch model code (especially for `camie-tagger-v2`).*

| Model | Gated | Input Tensor Layout | Tag Metadata File | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `Redstonexs/danbooru-tagger-v1` | No | **NCHW** `[B, 3, 448, 448]`, BGR | `selected_tags.csv` | Primary distribution is ONNX |
| `cella110n/cl_tagger` | No | ONNX (`model.onnx` / `model_optimized.onnx`) | `tag_mapping.json` | ONNX-only; verify dynamic batch axis on load |
| `Camais03/camie-tagger-v2` | No | **NCHW** RGB (`camie-tagger-v2.onnx`) | `camie-tagger-v2-metadata.json` | **Recommended path** to avoid custom PyTorch repo code |
| *(Cross-listed)* 5× `SmilingWolf/wd-*-tagger-v3` | No | **NHWC** `[B, 448, 448, 3]`, BGR | `selected_tags.csv` | Official dynamic-batch ONNX |
| *(Cross-listed)* 3× `animetimm/*.dbv4-full` | Yes | **NCHW** RGB (per `preprocess.json`) | `selected_tags.csv` | `caformer_b36`, `eva02_large_patch14_448`, `swinv2_base_window8_256` |

* **Unified Abstraction Layer (`OnnxTaggerBackend`):**
  * **Core Dependencies:** `onnxruntime` (or `onnxruntime-gpu`), `numpy`, `pillow`, `huggingface_hub`, `pandas`.
  * **Model Loading:** `ort.InferenceSession(onnx_path, providers=...)`.
  * **Forward Pass:** Batched `np.ndarray` → `session.run(None, {input_name: batch})[0]`. (Note: inspect whether the specific ONNX graph already includes a trailing `Sigmoid` node or outputs raw logits).
  * **Pluggable Adapters Needed:**
    1. `LayoutAdapter`: Handles `NHWC` vs `NCHW` and `RGB` vs `BGR` channel ordering.
    2. `TagDecoder`: Supports both `selected_tags.csv` and JSON schemas (`tag_mapping.json`, `camie-tagger-v2-metadata.json`).

---

### Group C: Custom PyTorch / Specialized Backbones — *2 Models (+1 Gated)*
*Models that cannot be loaded via `timm` and require custom architecture code or specialized wrappers.*

| Model | Gated | Architecture / Backbone | Resolution & Preprocessing | Required Stack |
| :--- | :--- | :--- | :--- | :--- |
| `pixai-labs/pixai-tagger-v1.0` | No | Finetuned **SAM3** backbone + custom callable wrapper | 1008×1008 (pad without stretching) | `torch` (BF16 + FP32 sigmoid) + PixAI/SAM3 wrapper code |
| `cella110n/cl_tagger_v2` | Yes | **SigLIP2** SoViT-400m/14 | `[B, 3, 384, 384]`, `mean=std=0.5` | *Runtime blocked by gate* (either `onnxruntime` → move to Group B, or `torch`/`transformers`) |
| *(Optional PyTorch path)* `Camais03/camie-tagger-v2` | No | Custom ViT + tag-refinement head (143M) | RGB | `torch`, `safetensors`, `pyyaml`, repo `app/` or `training/` code *(use Group B ONNX instead if possible)* |

* **Unified Abstraction Layer (`CustomModelAdapter`):**
  * Wrap each model in a thin adapter implementing the same `predict_batch(images: list[PIL.Image]) -> list[dict[str, float]]` interface as Groups A and B.
  * Keep `pixai-tagger-v1.0` isolated in its own adapter due to its SAM3 dependency and 1008×1008 resolution.
  * Once you unlock `cella110n/cl_tagger_v2`, check its repo tree: if it ships an `.onnx` file, route it straight into **Group B (`OnnxTaggerBackend`)** with a SigLIP2 preprocessor (`mean=0.5, std=0.5`).

---

## 2. Assessment: Can `dghs-imgutils` Be Replaced for `animetimm`?

**Short Answer: Yes—your assumption is completely correct.** You do **not** need `dghs-imgutils` in your dependency tree to run any `animetimm` model.

### Maintenance & Ecosystem Status
* `dghs-imgutils` last published a PyPI release (`0.19.0`) in **September 2025**. Compared to core vision libraries (`torchvision`, `Pillow`, `timm`), it is a niche, anime-specific utility bundle with a much heavier transitive dependency footprint than needed for simple tagger inference.

### What `animetimm` Actually Uses from `dghs-imgutils`
In the official `animetimm` PyTorch inference examples, `dghs-imgutils` is only imported for **two convenience functions**:

1. **`imgutils.data.load_image(...)`**
   * **What it does:** Opens an image path/URL/bytes and converts it to RGB (compositing alpha channels onto a white background).
   * **Standard replacement:** ~5 lines of `Pillow` (`PIL.Image`).
2. **`imgutils.preprocess.create_torchvision_transforms(json.load(f)['test'])`**
   * **What it does:** Reads the repo's `preprocess.json` and constructs a standard `torchvision.transforms.Compose([...])` pipeline.
   * **The only non-standard op:** `PadToSize(size=(H, W), interpolation=bilinear, background_color=white)`, which performs aspect-ratio-preserving resize/letterboxing onto a white canvas. Every other step (`Resize`, `ToTensor`, `Normalize`) is already native `torchvision.transforms`.
   * **Standard replacement:** Write a ~20-line JSON-to-`torchvision.transforms` parser in your `AnimeTimmPreprocessor` with a tiny `PIL`-based `PadToSize` callable.

### Recommendation
Drop `dghs-imgutils` entirely and depend only on **`torch` + `torchvision` + `timm` + `Pillow` + `huggingface_hub` + `pandas`**. This keeps all 12 models in **Group A** running on a single, actively maintained, standard PyTorch stack.