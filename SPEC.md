# Booru Dataset Tagger — Capabilities & Technical Specifications

> **SPEC.md — the living specification (promoted 2026-12-25 from `classifier_specifications_proposal.md`, original archived at `old/classifier_specifications_proposal.md`; see `DECISION_LOG.md` D-011).**
> This file is the source of truth for *what the application must do*. Change it only together with a `DECISION_LOG.md` entry.
> Model-specific facts (loader, preprocessing recipe, tag metadata, rating indices, threshold sources, embedding dimension, measured cost) stay in `booru_taggers_abstraction_layer_handoff/` — linked here, never copied. The build plan is `PLAN.md` + `plan/NN_*.md`; the design is `DESIGN.md`.

This document provides a complete breakdown of the features, architecture, and implementation suggestions for the **Booru Dataset Tagger**. The application is a native desktop GUI built on **PySide6 (Qt 6)** — chosen over an HTML/CSS/JS web shell because of the number of elements it has to handle (§1.2, *GUI*).

**1.1** lists what the application offers to the user, **1.2** how it is built. Anything that is specific to one model — loader, preprocessing recipe, tag metadata, rating indices, threshold source, embedding dimension, measured cost — is owned by the abstraction layer in `./booru_taggers_abstraction_layer_handoff/` and is only summarised here. Two appendices keep the superseded preprocessing procedure (A) and the design decisions confirmed for this revision (B).

## 1.1 What It Offers (User Capabilities)

### Models, storage and hardware

* **Multi-Model Ensemble Autotagging:** Run one or multiple booru tagging models simultaneously and combine their predictions into a single deduplicated, confidence-ranked tag list.
* **Built-In & Custom Model Support with Explicit Preprocessing Controls:**
  * Includes 17 pre-configured HuggingFace models, as defined in the ./booru_taggers_abstraction_layer_handoff folder.
  * Seamlessly handles per-model configuration controls, ensuring accurate preprocessing for all models. Specifications and documentation available in the ./booru_taggers_abstraction_layer_handoff folder
* **Local Model Storage with Smart Inspection:**
  * Model storage is a default directory (`./models/`) or any directory the user selects in the GUI; the choice is passed to the abstraction layer, which owns downloading and caching.
  * If a user-selected directory already contains models that were downloaded independently (an earlier run, `hf download`, the handoff's `download_models.py`), a smart inspection locates and validates the known models inside it: they are listed as ready and reused, never re-downloaded.
  * Folders that look like a model but do not validate are reported with the reason (missing weights, tag metadata mismatch, unknown architecture) instead of being silently ignored.
* **CPU / GPU Selection and Configuration:**
  * Detects and manages the extant configuration — a saved configuration is loaded and validated against the current machine — and detects the hardware: every NVIDIA GPU (index, name, VRAM), the CPU and the available RAM.
  * The user selects which GPUs are used and in which order — the same for CPU (thread count) and RAM (budget) — and which of them has priority.
  * For smaller models the default is CPU; for the huge / giant and generally big, slow models the suggestion is GPU first, derived from the abstraction layer's measured cost table (§1.2, *Devices, placement and batching*).
  * AMD GPU support (ROCm / DirectML) is routed through the same interface but sits behind an experimental flag, off by default: it is not assured to work, and a failure asks the user to file a bug report (no AMD hardware was available for testing).

### Dataset, images and tag review

* **Dataset Tree Navigation:** On loading a configured or user-selected dataset directory, the application builds a tree view of folders and files that is expandable, collapsible and scrollable.
* **Flexible Multi-Selection:** Images and/or entire folders (tree nodes) can be selected or deselected in any combination for processing; a folder node's state propagates to the files below it (checked / unchecked / partially checked).
* **Per-Image Tag Views with Undo/Redo:** Each image file brings its own tags view — manually editable, and dynamically updated whenever data for that image is available in memory from the latest inference run. Manual edits are undone with `Ctrl+Z` and redone with `Ctrl+Y`; an edited tag is pinned — it overrides the dynamic updates and blocks them for that tag alone, while the other tags of the image keep updating — and the pin is released when that tag's edits are fully undone.
* **Safe Image Handling:** Reliably processes images with non-ASCII / Unicode file paths and cleanly composites transparent RGBA PNGs onto a solid white background prior to inference (the two recipes that drop alpha instead are noted in §1.2).

### Tag control

* **Granular Thresholding & Refined Dynamic MCut:**
  * Per-model static confidence thresholds (`0.0000` to `1.0000`) via precision spinboxes and non-linear sliders — one value per model and, inside a model, one per tag category (a master control sets all categories at once).
  * GUI: on setting a new threshold value for a model, if there are results on display, the results are updated immediately to the new threshold.
  * Where a model ships calibrated thresholds, its own artifacts are exposed first as the defaults (per-tag, per-category or one operating point); where it ships none, the threshold acts in post-processing on the sigmoid probabilities.
  * Optional **MCut Dynamic Thresholding** to automatically determine the optimal cutoff per image using midpoint gap calculation. (overrides manual threshold update)
* **Category Filtering & Tag Topology:**
  * Toggle 7 tag categories (`General Attributes`, `Quality`, `Characters`, `Copyright/Series`, `Content Ratings`, `Meta`, `Model Specs`). Pulls eventual extra categories from the abstraction layer, per model.
  * Enforces a strict output hierarchy (`General` $\rightarrow$ `Quality` $\rightarrow$ `Characters` $\rightarrow$ `Others`) and caps output to a configurable maximum tag count (`10`–`300`, default `75`).
* **Negative Substring Filtering:** Drop any predicted tag containing user-defined negative substrings (case-insensitive).
* **Positive Tag Promotion:** A `+ Add` button accepts one or more comma-separated tags, each line carrying its own coefficient. The coefficient raises that tag's score proportionally so the tag can be promoted past a threshold it would otherwise miss. A large coefficient would push a score above 1.0, so promoted scores are asymptotically capped past 0.9 and therefore never reach 1.0. A promoted tag wins over the negative list: a conflicting negative entry is dropped from it.
* **Per-Node List Immunity (file / folder):** Every file and folder node in the dataset tree carries two independent checkboxes — *immune to the negative list* and *immune to the positive list* — and the toggle is inherited downwards, so a folder can be exempted in one click while a single file inside it opts back in. Immunity only switches a list off for that image; the lists themselves stay global — no per-file or per-folder lists.

### Execution

* **Dual Execution Modes with Cancellation & Concurrency:**
  * **Local Batch Mode:** Scan a user selectable folder (flat or recursive), generate tags asynchronously with progress tracking and a **Cancel Batch** button for graceful interruption, review/edit tags in-place, preview images, and batch-export `.txt` caption files.
  * **MCP HTTP Server Mode:** Expose the loaded model ensemble as a concurrent MCP endpoint for external AI agents or orchestrators, with non-blocking background model initialization. Accepts single image requests encoded as base64 or local files in absolute path form (the latter only resolve when the client sees the same filesystem). The endpoint binds where the user says: loopback only by default, a chosen physical interface (LAN), or `0.0.0.0` for all interfaces, each with its own port — §1.2. A request states which data to return and may carry its own promoted positives and negative substrings; the response can include the tag list and the embeddings. The endpoint is unauthenticated by design: limiting its exposure to trusted internal networks and internal clients is the operator's responsibility.
* **Configurable Batch Inference:** Where the abstraction layer allows it for the loaded model(s), the inference batch size is user-configurable — per model, because batching is a property of the backend (measured on all 17 models, §1.2).
* **Multi-Model / Multi-Device Scheduling:** Any number of models can be selected, loaded and used across multiple GPUs or GPU(s) + CPU, concurrently or serially. The user chooses where each model is loaded; the application suggests a reasonable configuration.

### Export and persistence

* **Embedding Export:** Where a model outputs embeddings explicitly, the embedding can be saved separately as a JSON file — one file per image, user-selectable name or a default derived from the image filename. A file may hold several embeddings at once, each with its width/dimension and the model that produced it. Works in local batch mode and in MCP mode.
* **Raw Score Export (opt-in, off by default):** The raw, unfiltered tags/logits of every active model can also be exported to a separate file, one per image. Caveat: such a file is big — 10,861 to 108,139 scores per model per image — hence not a default.
* **Complete Configuration Persistence:** Save and load full engine configurations (`.json`) — including MCut state, recursive scan toggle, custom local model paths, model storage directory, device selection and priority, per-model batch sizes and placement, positive tag list, per-node list immunity, export options, per-model preprocessing settings, and MCP bind addresses/ports — as well as negative tag lists (`.txt`).

## 1.2 How It Does It (Technical Implementation)

The abstraction layer supplies one dense-score pipeline with five small swappable parts: `TaggerBackend` (load + `predict_batch`), `Preprocessor` (image $\rightarrow$ tensor), `LayoutAdapter` (NCHW/NHWC, RGB/BGR, scale, mean/std), `TagDecoder` (names, categories, rating indices, sigmoid policy, threshold policy) and the optional `EmbeddingCapability`.

### Models: fetching, storage, inspection

* **Model Fetching & Caching (`InferenceEngine`):**
  * `HF_HOME` / `--local-dir` are derived from the configured model storage directory, one sub-folder per model slug — `models/$MODEL_NAME/`, the layout the handoff's `download_models.py` produces (handled by the abstraction layer).
  * 7 of the 17 repos are gated (`gated: auto`): the token is GUI-configurable or read from `HF_token.txt` / `HF_TOKEN` and never logged.
  * Downloads are resumable and verified per file (size against the manifest), matching the status model of `reports/download_manifest.json`.
  * Models downloading, gated models download, inference initialization and usage, data preprocessing, models management by family/type and configuration: handled by a modular abstraction layer, specifications provider externally to this document, in ./booru_taggers_abstraction_layer_handoff/
* **Smart inspection of a user-selected model directory:**
  * Every sub-folder is matched against the known signatures — `model.safetensors` + `preprocess.json` + `selected_tags.csv` (animetimm), `model.onnx` + `selected_tags.csv` (WD v3), `cl_tagger_1_02/tag_mapping.json` (cl-tagger), `camie-tagger-v2-metadata.json` (camie), `config.json` + `tagger_pipeline.py` (pixai), `onnx/model_prob.onnx` (danbooru), `v2_01a/model_vocabulary.json` + `model.onnx.data` (cl-tagger-v2).
  * Validation = expected primary weights present + file sizes within tolerance of the manifest + tag metadata parses to the expected `n_tags` (10,861 WD v3 · 12,476 animetimm · 16,473 ashen · 24,000 danbooru · 30,877 pixai · 51,213 cl-tagger · 70,527 camie · 108,139 cl-tagger-v2).
  * States reported to the GUI: `ready` · `incomplete` (with the list of missing files) · `unknown` (offered as a custom model if it has a weights file) · `invalid` (metadata mismatch).
  * A HuggingFace cache layout (`models--<org>--<repo>/snapshots/<rev>/`) is recognised as well, so an existing cache can be linked instead of copied. Inspection is read-only: it never moves or deletes files.

### Preprocessing and layout (owned by the abstraction layer)

* **Image $\rightarrow$ tensor is per model, never inferred from the graph.** Seven distinct recipes were measured: letterbox + white pad (animetimm), pad-square white + BGR `[0,255]` (WD v3), pad-square + BGR `[-1,1]` (danbooru), pad-square + BGR $\pm0.5$ (cl-tagger), LANCZOS aspect 512 + pad (124,116,104) + ImageNet (camie), stretch 384 $\pm0.5$ (cl-tagger-v2), pad-without-stretch 1008 + zero pad $\pm0.5$ (pixai).
* **Layout:** only WD v3 is NHWC (`[B,448,448,3]`); the other 16 are NCHW. Target sizes run 384–1008 px.
* **Alpha:** 15 of the 17 recipes composite RGBA onto white; camie-tagger-v2 and cl-tagger-v2 call `convert('RGB')` and drop alpha (repo behaviour, reproduced as-is).
* **Sigmoid policy is per model** (`output_kind`): WD v3 ONNX and danbooru `model_prob.onnx` already include sigmoid; the rest emit raw logits. Applying sigmoid twice (or never) silently corrupts every score.
* **Rating tags are never assumed:** indices 0–3 (animetimm, WD v3, ashen, cl-tagger), 20–23 (camie), 30873–30876 in s/g/q/e order (pixai), scattered (cl-tagger-v2), none (danbooru).
* **Unicode-safe reading** survives from the original procedure: images are opened through a byte-safe path (`np.fromfile` + `cv2.imdecode(..., IMREAD_UNCHANGED)`, or PIL on a file object), so non-ASCII names work regardless of locale.
* The earlier single-recipe procedure (tensor-shape sniffing, one `/255` switch, white compositing for everything) is superseded by the above and kept in **Appendix A** for reference.

### Decoding, thresholds and MCut

* **Refined MCut & Ensemble Reranking (`InferenceEngine.predict`):**
  * **MCut:** Filters probabilities $\ge 0.05$, sorts descending, computes adjacent probability gaps $p_i - p_{i+1}$, and sets the dynamic threshold at the exact midpoint of the maximum gap:
    $$\text{dynamic\_thresh} = \frac{p_{\text{cut}} + p_{\text{cut}+1}}{2.0}$$
    This ensures tags below the largest probability drop are cleanly excluded.
  * **Ensemble Averaging:** Accumulates scores per tag across all active sessions, computes the arithmetic mean per tag, sorts descending by average score within each category bin, and concatenates bins in fixed priority order.
* **Threshold resolution — per model, per category.** The GUI keeps one threshold per model and, inside it, one per tag category (a master control sets all categories at once). Defaults come from the model's own artifacts, in the granularity that matches the control:
  * **Per-category artifact** $\rightarrow$ fills the per-category controls directly (animetimm `thresholds.csv` — general / character / rating; pixai `config.json` — general .17 / character .27 / copyright .24 / style .15 / meta .17 / rating .41).
  * **Else one operating point** $\rightarrow$ the same value for every category of that model (danbooru 0.38 macro-F1 / 0.73 micro-F1; camie 0.4918 macro / 0.6143 micro).
  * **Per-tag `best_threshold`** (animetimm `selected_tags.csv`, cl-tagger-v2 `model_tag_metrics.npz`) $\rightarrow$ offered as an optional per-tag layer for the two models that ship it — on by default when the model has no per-category artifact (cl-tagger-v2) — and when enabled it overrides the category value for the tags that have one.
  * **The user value** for a model and category always overrides the default.
  * **Otherwise post-processing** — the 7 models with no artifact (WD v3 $\times$5, ashen, cl-tagger) use the value as a plain cut on the sigmoid probability.
  * MCut, when enabled, overrides all of the above for the image; the per-model values are left untouched and come back when MCut is switched off.

### Positive tag promotion

* **Where it applies:** after per-model sigmoid/`output_kind` handling and after the ensemble average, before the threshold comparison — one boost per tag per image, regardless of how many models produced the tag.
* **MCut first:** the dynamic threshold is computed from the un-promoted scores, so a promotion cannot move the MCut cutoff; it only lifts a tag relative to it.
* **The boost:** with $p$ the aggregated probability and $c \ge 0$ the line's coefficient, $s = p \cdot (1 + c)$ (so $c = 0$ is a no-op and $c = 1$ doubles the score), then the cap
  $$\text{promoted}(s) = \begin{cases} s & s \le 0.9 \\ 0.9 + 0.1\left(1 - e^{-(s-0.9)/0.1}\right) & s > 0.9 \end{cases}$$
  which is monotone, continuous with matching slope at 0.9, and tends to 1.0 without ever reaching it.
* **Entry rules:** the tag must exist in the vocabulary of at least one loaded model (there is no logit to raise otherwise) — rejected at entry with a warning; matching is on the exact tag name, case-insensitive.
* **Collision with the negative list:** the promoted tag wins. The conflicting entry is removed from the negative list automatically — announced in the status bar, undoable in the list editor — so the two lists never contradict each other.
* **Afterwards** a promoted tag behaves like any other tag: category bin, ordering, maximum tag count.
* **Persistence and MCP:** stored in the configuration as `positives: [{"tag": ..., "coefficient": ...}]`, and accepted per request in MCP mode.

### List immunity (file / folder checkboxes)

* **Two flags per node:** `immune_negatives` and `immune_positives`, independent of each other, both off by default (the lists apply).
* **Inheritance:** a folder's flags apply to every descendant; a child may override either flag; the checkbox shows a tri-state (checked / unchecked / partially checked). The effective value is the nearest ancestor-or-self that sets the flag.
* **Effect:** `immune_negatives` skips the negative substring filter for that image; `immune_positives` applies no promotion to that image (the tag is scored normally).
* **Storage:** `{"relative_path": {"immune_negatives": true, "immune_positives": false}}` in the configuration, relative to the dataset root so the dataset can be moved; only nodes that differ from the inherited default are written.
* **No per-node lists:** the negative list (`.txt`) and the positive list (`positives` in the config) stay global — only the on/off immunity is per node, which keeps one place to edit a tag rule.

### GUI (PySide6 / Qt 6)

* **Framework:** PySide6, chosen over an HTML/CSS/JS shell because the workload is dominated by large element counts — a tree of thousands of files, per-image tag views, vocabulary pickers of 10.8k–108k entries and 17 model rows of controls. Qt's model/view classes are virtualised (only visible rows are created), give native multi-selection and keyboard handling, and need no browser/JS bridge; PySide6 is LGPLv3 (PyQt would be GPL or commercial).
* **Dataset tree:** `QTreeView` over a lazily populated `QAbstractItemModel` (children read from disk on expand), checkable items with tri-state propagation — one selection checkbox plus the two list-immunity checkboxes — a `QSortFilterProxyModel` for the extension/name filter, and a selection resolved to a `set[Path]` (folders are expanded at run time, not at selection time).
* **Per-image tag view:** a `QTableWidget` / `QTableView` bound to a per-image tag model (tag · score · source model · origin `auto`/`manual`), with a custom `WordWrapDelegate` for long tag lists and a standalone `PreviewWindow` using aspect-ratio-preserving `QPixmap` scaling. Only rows above threshold are materialised, so the view is bounded by the max tag count (10–300), not by the vocabulary.
* **Undo/redo:** a `QUndoStack` per image, one `QUndoCommand` per tag edit (add, remove, rename, score change); `createUndoAction()` / `createRedoAction()` are bound to `Ctrl+Z` / `Ctrl+Y`. A tag with at least one applied command is *pinned*: the automatic refresh skips it and keeps updating the other tags of the image; undoing the last applied command of that tag releases the pin and the tag resumes following the inference data.
* **Tags are elements, not substrings:** the tag list is an element model (tag · score · source model · origin) and the comma-separated text box is a view over it. A text commit is parsed and diffed against the element list into per-tag commands, so an edit attaches to a tag element wherever it sits in the comma-separated text, and a reordering or a whitespace change creates no command.
* **Threading:** inference stays off the UI thread on `QThread` workers; results arrive as queued signals, and per-image refreshes are coalesced so a finished batch does not flood the event loop.

### Devices, placement and batching

* **Detection:** `torch.cuda.device_count()` / `get_device_name(i)` / `mem_get_info(i)` for NVIDIA GPUs (`pynvml` or `nvidia-smi` when torch has no CUDA build), `onnxruntime.get_available_providers()` for `CUDAExecutionProvider` / `TensorrtExecutionProvider` / `ROCMExecutionProvider` / `DmlExecutionProvider` / `CPUExecutionProvider`, `os.cpu_count()` and `psutil.virtual_memory()` for CPU/RAM.
* **Placement model:** each model carries an ordered device preference list, e.g. `["cuda:0", "cuda:1", "cpu"]`; torch backends `.to(device)`, ONNX Runtime via a provider list with a `device_id` per provider, always ending in `CPUExecutionProvider`. CPU threads: `torch.set_num_threads(n)` and `SessionOptions.intra_op_num_threads` / `inter_op_num_threads`, default = physical cores.
* **Budgets:** measured peak RSS at batch 1 runs 1.7–9.9 GB; a load is warned about (or refused) when the estimated peak exceeds the RAM budget or the selected GPU's free VRAM. Batch size multiplies the activation share.
* **Experimental AMD support:** the ROCm / DirectML providers are offered only when the experimental flag is on (`experimental_amd`, off by default); those devices are labelled *experimental* in the device list, and a load failure raises a dialog asking for a bug report instead of falling back silently.

**Placement suggestions** — measured on 12 CPU threads, CPU-only sandbox, batch 1. GPU timings were not measured, so the CPU cost is used as a size proxy:

| model (slug) | group | params | CPU s/img | peak RSS | suggested default |
|---|---|---:|---:|---:|---|
| `wd-vit-v3` | A | 95 M | 6.18 | 2.1 GB | CPU (default) |
| `wd-convnext-v3` | A | 99 M | 6.35 | 2.3 GB | CPU (default) |
| `wd-swinv2-v3` | A | 98 M | 7.98 | 2.3 GB | CPU (default) |
| `camie-tagger-v2` | B | 143 M | 8.64 | 1.9 GB | CPU (default) |
| `animetimm-caformer-b36` | A | 134 M | 15.77 | 1.9 GB | CPU (default) |
| `animetimm-swinv2-base-256` | A | 100 M | 15.78 | 1.7 GB | CPU (default) |
| `cl-tagger-v2` | B | 553 M | 21.72 | 2.8 GB | either (CPU preselected) |
| `wd-eva02-large-v3` | A | 315 M | 28.62 | 5.0 GB | either (CPU preselected) |
| `cl-tagger` | B | n/a | 29.36 | 2.9 GB | either (CPU preselected) |
| `wd-vit-large-v3` | A | 315 M | 31.39 | 4.8 GB | GPU first |
| `danbooru-tagger-v1` | B | 329 M | 37.48 | 5.5 GB | GPU first |
| `ashen-wd-eva02-2026-canary` | A | 321 M | 45.34 | 3.1 GB | GPU first |
| `animetimm-eva02-large-448` | A | 317 M | 45.62 | 3.2 GB | GPU first |
| `animetimm-convnextv2-huge` | A | 693 M | 56.00 | 6.5 GB | GPU first |
| `animetimm-vit-giantopt-siglip-384` | A | 1.18 B | 88.62 | 9.9 GB | GPU first |
| `animetimm-eva-giant-560` | A | 1.03 B | 110.41 | 8.8 GB | GPU first |
| `pixai-tagger-v1` | C | 486 M | 154.67 | 3.3 GB | GPU first |

Rule: $< 20$ CPU s/img $\rightarrow$ CPU default; $20$–$30$ $\rightarrow$ either, CPU preselected; $\ge 30$ $\rightarrow$ GPU first. Full table: `reports/cpu_profile.json`.

* **Scheduling:** concurrent = one worker per device with a model pinned to it; serial = a single queue. The ensemble merge is order-independent (mean per tag), so the schedule does not change the result.
* **Batching:** `TaggerBackend.predict_batch()` takes `[B, ...]` and returns dense `[B, n_classes]` float32. Dynamic batching is measured on **17/17** models: ONNX sessions give exactly 0.0 difference vs batch 1 (WD v3, danbooru, cl-tagger, camie), cl-tagger-v2 1.9e-6, torch float32 5.7e-6–1.8e-5. The two giant animetimm models were verified in a dedicated single-process check (`scripts/check_batching.py`, batch-2 vs two singles on fixtures 01+02, `reports/batching_check.json`): eva-giant-560 5.7e-6, vit-giantopt-siglip-384 1.5e-5. Default batch size 1, clamped to what the RAM/VRAM budget allows.

### Exports

* **Embeddings:** `EmbeddingCapability.extract(batch) -> [B, dim]`, one JSON file per image:

  ```json
  {
    "image": "01_portrait.png",
    "embeddings": [
      {"model": "wd-vit-v3", "dim": 768, "vector": [0.0137, -0.0421]},
      {"model": "animetimm-caformer-b36", "dim": 768, "vector": [0.0091, 0.0204]}
    ]
  }
  ```

  * 13/17 models expose embeddings: 6 animetimm (768–2816-d via timm `pre_logits`; 3 of them also expose an `embedding` output in ONNX), 5 WD v3 (768/1024-d, **torch weights only** — exporting them means loading `model.safetensors` with timm in addition to the ONNX session), ashen (1024-d), pixai (1024-d, forward hook on the `model.head` input). The 4 ONNX-only Group B models (danbooru, cl-tagger, camie, cl-tagger-v2) expose none and are listed as "no embeddings" rather than as an error.
  * Default name `<image_stem>.embeddings.json`, next to the caption or in a chosen export folder; only the ticked models are included. Values rounded to 6 decimals; an optional float16 base64 form is ~4× smaller.
* **Raw scores:** per image and per model the full dense vector — `{"model": ..., "n_classes": ..., "scores": [...]}` — as `.npz` by default (float16 + the tag-name array), because 108,139 floats per model per image is ~1 MB of text; JSON is available but off by default. Thresholds, category filters and negative substrings are *not* applied: this is the pre-filter record.
* **In MCP mode** both exports are written to the configured export folder and the response carries their paths.

### MCP HTTP server

Exposes the loaded ensemble with non-blocking background initialisation; concurrent requests are queued per device. The listener binds to the addresses enabled in the GUI (below) — loopback only by default. Absolute-path image requests only work when the client sees the same filesystem (see 1.1).

**Bind addresses and ports**

* The listener is configured as a list of entries `{"address": ..., "port": ..., "enabled": ...}`; several may be active at once. The candidates are enumerated from the host: localhost (loopback `127.0.0.1`, `::1`), the localnet address of every physical interface (name, IPv4 and IPv6 address, up/down state) and the wildcards `0.0.0.0` (all IPv4) / `::` (all IPv6).
* **Default: loopback only**, one shared port value (e.g. `8765`) unless a per-address port is set.
* `0.0.0.0` / `::` is a bind, not a destination — clients connect to the machine's real address. Enabling it together with a specific address of the same family on the same port is refused in the GUI, because the second bind cannot succeed.
* **No authentication, by design.** Binding beyond loopback is an explicit act: the entry is marked *exposed* and the GUI warns that the endpoint is unauthenticated, leaving the responsibility to limit the exposure to trusted internal networks and internal clients to the MCP operator. No OAuth/OAuth2 — or any other authentication scheme — is implemented for the MCP endpoint.
* Changing the list rebinds only the listener — the loaded models stay in memory; the change takes effect on **Apply**.
* Interfaces are enumerated when the panel opens and on **Refresh**; entries are matched by interface name, so a DHCP address change keeps the setting.

**Request**

```json
{
  "image": {"path": "/abs/path/to/01_portrait.png"},
  "return": ["tags_csv", "tags", "embeddings"],
  "positives": [{"tag": "1girl", "coefficient": 1.0}],
  "negatives": ["watermark", "text"],
  "threshold": {"mode": "mcut"},
  "models": ["wd-vit-v3", "camie-tagger-v2"]
}
```

`image` is `{"path": ...}` or `{"b64": ...}`; `return` is any subset of `tags_csv`, `tags`, `embeddings`, `raw` (default `tags_csv` + `tags`); `threshold` is `{"mode": "mcut"}` or `{"mode": "static", "value": 0.35}`; `models` defaults to all loaded models.

**Response**

```json
{
  "tags_csv": "1girl, solo, apron, long_sleeves",
  "tags": [{"tag": "1girl", "score": 0.9731, "category": "general", "promoted": false}],
  "embeddings": [{"model": "wd-vit-v3", "dim": 768, "vector": [0.0137, -0.0421]}],
  "raw": []
}
```

`tags_csv` follows the same hierarchy and ordering as the batch `.txt` export; `tags` carries only entries above the effective threshold; `raw` holds file paths (never the dense vector inline).

### Asynchronous batching & cancellation (`TaggerWorker`)

* Runs inference on a `PySide6.QtCore.QThread`, emitting `progress`, `diag`, and `finished` signals to keep the GUI responsive.
* A **Cancel Batch** UI button sets `worker._is_running = False`, allowing the worker loop to exit cleanly between images.

### Configuration persistence

* One versioned `.json` document: engine (model storage directory, active models, per-model and per-category thresholds, MCut on/off, category toggles, max tag count, recursive scan, negative substrings file, `positives`, per-node list immunity), hardware (ordered devices, priority, CPU threads, RAM budget, per-model placement and batch size, `experimental_amd`), exports (embeddings on/off + folder + name template, raw on/off + container), MCP (per-interface bind list — address, port, enabled — and the default `return` set) and the dataset directory.
* Device entries are validated on load against the current machine — a stale `cuda:1` is reported, not silently kept.

---

## Appendix A — Legacy preprocessing procedure (superseded)

> **Status: superseded by §1.2, *Preprocessing and layout*.** Kept for reference only. Four points of the procedure below contradict the measured per-model behaviour of the abstraction layer: (1) target size and layout are *not* read from `sess.get_inputs()[0].shape` — each model has its own resize/pad recipe (384–1008 px) and only WD v3 is NHWC; (2) normalisation is not a single `/255.0` switch — measured scales are `[0,255]`, `[0,1]`, `[-1,1]` and $\pm0.5$, with ImageNet / CLIP mean-std for several models; (3) RGBA is not always composited on white — camie-tagger-v2 and cl-tagger-v2 drop alpha; (4) `cv2.resize(..., INTER_AREA)` is not universal — the measured recipes use bicubic, LANCZOS or bilinear, with letterbox, pad-square, stretch and pad-without-stretch modes. The Unicode-safe file reading and the RGB/BGR channel handling do survive.

[data handling and preprocessing section begin] (old procedure, see if not in contrast with the abstraction layer)

* Inspects input tensor metadata (`sess.get_inputs()[0].shape`) to dynamically determine target `(width, height)` (fallback `448x448`) and tensor layout (`NCHW` vs. `NHWC`).
* Reads images safely across Unicode paths via `np.fromfile` and `cv2.imdecode(..., cv2.IMREAD_UNCHANGED)`. If an alpha channel is present (4-channel RGBA), composites the image onto a solid white background.
* Resizes images via OpenCV (`cv2.resize` with `INTER_AREA`), applies per-model color space conversion (`RGB` or `BGR`), casts to `float32`, and applies `/ 255.0` normalization strictly when enabled by the model's explicit metadata/checkbox.

[data handling and preprocessing section end]

## Appendix B — Design decisions confirmed (2026-12-24)

The points that were open at the first merge, plus the two MCP decisions taken after it, and where each landed:

| # | question | decision | section |
|---|---|---|---|
| 1 | positive-list scope | the lists stay global; per-node immunity is two checkboxes per file/folder (negative list, positive list), inherited downwards — no per-node lists | §1.1 *Per-Node List Immunity*, §1.2 *List immunity* |
| 2 | promotion vs negatives | the promoted tag wins; the conflicting entry is removed from the negative list automatically | §1.2 *Positive tag promotion* |
| 3 | promotion curve | knee at 0.9, asymptote at 1.0 (never reaches 1.0); $c = 1$ doubles the score | §1.2 *Positive tag promotion* |
| 4 | AMD | experimental flag, off by default; a failure asks for a bug report | §1.1 *CPU / GPU Selection*, §1.2 *Devices* |
| 5 | calibrated thresholds | per model and per category within a model; the model's own artifacts are exposed first (per-category, else one operating point, per-tag layer optional), otherwise the value acts in post-processing | §1.1 *Thresholding*, §1.2 *Decoding, thresholds and MCut* |
| 6 | raw export container | `.npz` (float16 + tag names), JSON optional | §1.2 *Exports* |
| 7 | undo granularity | only the edited tag is blocked (pinned); tags are elements of the list, not substrings of the text | §1.1 *Per-Image Tag Views*, §1.2 *GUI* |
| 8 | batch size | measured on 17/17 after the 2026-12-23 handoff update (`reports/batching_check.json`) | §1.2 *Batching* |
| 9 | MCP bind addresses | user-selectable list: localhost, the localnet address of each physical interface, `0.0.0.0` / `::` for all; one port each, loopback only by default | §1.1 *MCP HTTP Server Mode*, §1.2 *MCP HTTP server* |
| 10 | MCP authentication | none, by design (no OAuth/OAuth2); a warning on network exposure, the operator limits exposure to trusted internal networks and clients | §1.1 *MCP HTTP Server Mode*, §1.2 *Bind addresses and ports* |
