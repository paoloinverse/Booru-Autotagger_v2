# Booru Dataset Tagger — Capabilities & Technical Specifications

This document provides a complete breakdown of the features, architecture, and implementation suggestions for the **Booru Dataset Tagger**


# 1.1 What It Offers (User Capabilities)
* **Multi-Model Ensemble Autotagging:** Run one or multiple booru tagging models simultaneously and combine their predictions into a single deduplicated, confidence-ranked tag list.
* **Built-In & Custom Model Support with Explicit Preprocessing Controls:**
  * Includes 17 pre-configured HuggingFace models, as defined in the ./booru_taggers_abstraction_layer_handoff folder. 
  * Seamlessly handles per-model configuration controls, ensuring accurate preprocessing for all models. Specifications and documentation available in the ./booru_taggers_abstraction_layer_handoff folder
* **Safe Image Handling:** Reliably processes images with non-ASCII / Unicode file paths and cleanly composites transparent RGBA PNGs onto a solid white background prior to inference.
* **Granular Thresholding & Refined Dynamic MCut:**
  * Per-model static confidence thresholds (`0.0000` to `1.0000`) via precision spinboxes and non-linear sliders. 
* GUI: on setting a new threshold value for a model, if there are results on display, the results are updated immediately to the new threshold
  * Optional **MCut Dynamic Thresholding** to automatically determine the optimal cutoff per image using midpoint gap calculation. (overrides manual threshold update)
* **Category Filtering & Tag Topology:**
  * Toggle 7 tag categories (`General Attributes`, `Quality`, `Characters`, `Copyright/Series`, `Content Ratings`, `Meta`, `Model Specs`). Pulls eventual extra categories from the abstaction layer, per model. 
  * Enforces a strict output hierarchy (`General` $\rightarrow$ `Quality` $\rightarrow$ `Characters` $\rightarrow$ `Others`) and caps output to a configurable maximum tag count (`10`–`300`, default `75`).
* **Negative Substring Filtering:** Drop any predicted tag containing user-defined negative substrings (case-insensitive).
* **Dual Execution Modes with Cancellation & Concurrency:**
  * **Local Batch Mode:** Scan a user selectable folder (flat or recursive), generate tags asynchronously with progress tracking and a **Cancel Batch** button for graceful interruption, review/edit tags in-place, preview images, and batch-export `.txt` caption files.
  * **MCP HTTP Server Mode:** Expose the loaded model ensemble as a concurrent local MCP endpoint for external AI agents or orchestrators, with non-blocking background model initialization. Accepts single image requests encoded as base64 or local files in absolute path form (works only if the machine is the same, on localhost)
* **Complete Configuration Persistence:** Save and load full engine configurations (`.json`)—including MCut state, recursive scan toggle, custom local model paths, per-model preprocessing settings, and Agent IP/Port—as well as negative tag lists (`.txt`).

### 1.2 How It Does It (Technical Implementation)
* **Model Fetching & Caching (`InferenceEngine`):**
  * Overrides `HF_HOME` to `--local-dir ./models/$MODEL_NAME` style for local weight storage (handled by the abstraction layer)
  * models downloading, gated models download (requiring token, GUI configurable or via file), inference initialization and usage, data preprocessing, models management by family/type and configuration: handled by a modular abstraction layer, specifications provider externally to this document, in ./booru_taggers_abstraction_layer_handoff/

 [data handling and preprocessing section begin] (old procedure, see if not in contrast with the abstraction layer)

  * Inspects input tensor metadata (`sess.get_inputs()[0].shape`) to dynamically determine target `(width, height)` (fallback `448x448`) and tensor layout (`NCHW` vs. `NHWC`).
  * Reads images safely across Unicode paths via `np.fromfile` and `cv2.imdecode(..., cv2.IMREAD_UNCHANGED)`. If an alpha channel is present (4-channel RGBA), composites the image onto a solid white background.
  * Resizes images via OpenCV (`cv2.resize` with `INTER_AREA`), applies per-model color space conversion (`RGB` or `BGR`), casts to `float32`, and applies `/ 255.0` normalization strictly when enabled by the model's explicit metadata/checkbox.

[data handling and preprocessing section end]

* **Refined MCut & Ensemble Reranking (`InferenceEngine.predict`):**
  * **MCut:** Filters probabilities $\ge 0.05$, sorts descending, computes adjacent probability gaps $p_i - p_{i+1}$, and sets the dynamic threshold at the exact midpoint of the maximum gap:
    $$\text{dynamic\_thresh} = \frac{p_{\text{cut}} + p_{\text{cut}+1}}{2.0}$$
    This ensures tags below the largest probability drop are cleanly excluded.
  * **Ensemble Averaging:** Accumulates scores per tag across all active sessions, computes the arithmetic mean per tag, sorts descending by average score within each category bin, and concatenates bins in fixed priority order.
* **Asynchronous Batching & Cancellation (`TaggerWorker`):**
  * Runs inference on a `PySide6.QtCore.QThread`, emitting `progress`, `diag`, and `finished` signals to keep the GUI responsive.
  * A **Cancel Batch** UI button sets `worker._is_running = False`, allowing the worker loop to exit cleanly between images.
  * Uses a custom `WordWrapDelegate` on the `QTableWidget` and a standalone `PreviewWindow` with aspect-ratio-preserving `QPixmap` scaling.

  