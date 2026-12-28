# DESIGN.md — how the Booru Dataset Tagger is built

**Status (2026-12-28): subplans 01–10 implemented; design written from `SPEC.md` §1.2.** This file mirrors the code and is updated in the same session as a code change. It answers *how*: modules, interfaces, data flow, threading, file formats, persistence schema, error handling. *What* the application must do is `SPEC.md`; *what is built when* is `PLAN.md` + `plan/NN_*.md`; *why a choice was made* is `DECISION_LOG.md` (cited as D-0NN).

Model-specific facts (loader, preprocessing recipe, tag metadata, rating indices, threshold artifacts, embedding dimension, measured cost) are **not** repeated here — they are read from the bundled spec cards (`src/booru_dataset_tagger/data/specs/`, a byte-identical copy of the handoff's `reports/specs/*.json`, D-015) and explained in `booru_taggers_abstraction_layer_handoff/`.

## 1. Architecture at a glance

```
                 +------------------------------------------------------------+
                 |  gui/  (PySide6, main thread)                              |
                 |  MainWindow · DatasetTree · TagView + UndoStack · panels   |
                 +-------------------------------+----------------------------+
                                                 | signals / slots (queued)
                 +-------------------------------v----------------------------+
                 |  core/engine.py  InferenceEngine                           |
                 |  load/unload models · predict(image) · predict_batch(...)  |
                 |  one lock per device (D-027)                              |
                 +----+---------------------+--------------------+------------+
                      |                     |                    |
   +------------------v------+  +-----------v---------+  +-------v--------------+
   | core/pipeline.py        |  | core/backends/*     |  | core/exports.py      |
   | pure decision pipeline  |  | OnnxBackend         |  | captions .txt        |
   | thresholds · MCut ·     |  | TimmBackend         |  | embeddings .json     |
   | ensemble · promotion ·  |  | TransformersBackend |  | raw .npz             |
   | negatives · bins        |  +-----------+---------+  +----------------------+
   +-------------------------+              |
                                +-----------v------------+
                                | core/preprocess.py     |
                                | core/layout.py         |
                                | core/decoders.py       |
                                | core/embeddings.py     |
                                | core/adapters.py       |
                                +------------------------+
   +------------------------+   +------------------------+   +--------------------+
   | core/model_store.py    |   | core/download.py       |   | mcp/server.py      |
   | inspection/validation  |   | HF download + token    |   | HTTP + JSON-RPC    |
   +------------------------+   +------------------------+   +--------------------+
   +------------------------+   +------------------------+   +--------------------+
   | core/devices.py        |   | core/config.py         |   | core/model_specs.py|
   | detection/placement    |   | versioned JSON         |   | registry           |
   +------------------------+   +------------------------+   +--------------------+
```

**Dependency rule:** `core/pipeline.py`, `core/preprocess.py`, `core/layout.py`, `core/decoders.py` are pure (numpy/PIL, no Qt, no I/O beyond reading model metadata); `gui/` and `mcp/` are thin adapters over `core/engine.py`. Nothing in `core/` imports `PySide6` at module level except `core/worker.py` (the `QThread` worker); `core/config.py` imports `PySide6.QtCore.QSettings` **inside** its last-used-path helpers only, so `import core.config` loads no Qt (subprocess-guarded in `tests/test_config.py`).

## 2. Package layout (D-013)

```
src/booru_dataset_tagger/
  __init__.py            __version__
  __main__.py            python -m entry -> app.main()
  app.py                 QApplication bootstrap, config load, MainWindow
  paths.py               app config/log dirs, default model dir
  logsetup.py            logging config + secret redaction filter
  core/
    model_specs.py       ModelSpec dataclasses + loader from data/specs/
    registry.py          MODEL_REGISTRY (17) · capability flags · placement rule
    categories.py        canonical category map + order (D-016)
    interfaces.py        TaggerBackend / Preprocessor / LayoutAdapter protocols
    preprocess.py        Unicode-safe load + the 7 recipes
    layout.py            LayoutAdapter.apply()
    backends/
      onnx_backend.py    ort.InferenceSession (external-data aware)
      timm_backend.py    timm.create_model + safetensors
      transformers_backend.py  pixai trust_remote_code pipeline
      factory.py         spec.loader.framework -> backend instance
    decoders.py          5 TagDecoder implementations, sigmoid policy
    thresholds.py        artifact parsing + resolution (D-005, D-030)
    embeddings.py        EmbeddingCapability implementations (D-019)
    adapters.py          slug -> AdapterBundle(backend, preprocessor, layout, decoder, embedding)
    model_store.py       ModelStore.inspect(): ready/incomplete/unknown/invalid
    download.py          snapshot_download + token resolution + manifest verify
    devices.py           DeviceProbe, DeviceList, placement, budgets, schedule
    pipeline.py          pure decision pipeline (Section 4)
    engine.py            InferenceEngine
    worker.py            TaggerWorker(QThread)
    config.py            AppConfig schema, load/save/validate
    exports.py           captions, embeddings JSON, raw npz
  mcp/
    server.py            ThreadingHTTPServer + bind list
    protocol.py          request/response schema + JSON-RPC framing
  gui/
    main_window.py       MainWindow, menus, status bar
    dataset_model.py     QAbstractItemModel + proxy + 3 checkboxes
    tag_model.py         per-image element model, undo commands, pinning
    preview.py           PreviewWindow (aspect-preserving QPixmap)
    controller.py        InferenceController: worker lifetime, coalesced updates
    panels/              thresholds, categories, positives, negatives,
                         models, devices, mcp, run
  data/
    __init__.py          bundled-data package marker
    specs/*.json         17 spec cards (D-015)
    models.yaml  cpu_profile.json  download_manifest.json  batching_check.json
    hf_inventory.json    per-file HF API sizes (recon/hf_inventory.json; model_store)
    INDEX.json           sha256 per bundled file
scripts/                 sync_model_specs.py  check_env.py  download_models.py
                         load_check.py  capability_check.py  pipeline_check.py
```

## 3. The abstraction layer (five parts)

### 3.1 Model facts — `core/model_specs.py`, `core/registry.py`

`ModelSpec` is a typed view of one spec card (`tagger_spec/v1`):

```python
@dataclass(frozen=True)
class ModelSpec:
    slug: str; repo: str; group: Literal["A","B","C"]; gated: bool; license: str
    n_classes: int
    loader: LoaderSpec          # framework, arch, weights_file, custom_code, ...
    preprocess: PreprocessSpec  # resize_mode, target_size, interpolation, pad_color,
                                # alpha, channel_order, scale, mean, std
    input_layout: Literal["NCHW","NHWC"]
    output_kind: Literal["logits","probs"]   # sigmoid_included from the card
    tags: TagSpec               # file, format, n_tags, categories, rating_indices, thresholds
    embeddings: EmbeddingSpec   # available, dim, method
    batching: BatchingSpec      # dynamic_batch, max_abs_diff
    runtime: RuntimeSpec        # cpu_seconds_per_image, peak_rss_mb, ...
```

`MODEL_REGISTRY: dict[str, ModelSpec]` is built once from `data/specs/` + `data/models.yaml`. `registry.py` also owns the capability flags used by the UI (`has_embeddings`, `has_threshold_artifacts`, `is_gated`, `suggested_device`) and the placement rule (<20 CPU-s/img → CPU; 20–30 → either; ≥30 → GPU first). `ModelSpec` also carries the final `group` resolved from the card facts (`cl-tagger-v2` is B although `group_guide` is C), `files`, `input_name`/`input_shape`, `output_names`/`main_output`/`auxiliary_outputs`, `gotchas` and the raw card; `TagSpec.thresholds` is a typed `ThresholdSpec` and `TagSpec.category_map` is the canonical mapping from `core/categories.py`.

### 3.2 `TaggerBackend` — `core/interfaces.py`, `core/backends/`

```python
class TaggerBackend(Protocol):
    slug: str
    output_kind: Literal["logits", "probs"]
    n_classes: int
    def load(self, local_dir: Path, spec: ModelSpec) -> None: ...
    def predict_batch(self, batch: np.ndarray) -> np.ndarray: ...   # [B, n_classes] float32
    def close(self) -> None: ...
```

| backend | used by | notes |
|---|---|---|
| `OnnxBackend` | 5 WD v3, danbooru, cl-tagger, camie, cl-tagger-v2 | provider list from `core.devices.build_ort_providers` — `(name, options)` tuples with `device_id`, always ending in `("CPUExecutionProvider", {})` (default here: `["CPUExecutionProvider"]`); `ort.InferenceSession(<local_dir>/<weights_file>)` so external data (`cl-tagger-v2`) resolves from the local dir; `intra_op_num_threads` = CPU threads; output index chosen per spec (camie: `refined_predictions` = outputs[1], parsed from `main_output`); `predict_batch` returns the main output as `[B, n_classes]` float32 |
| `TimmBackend` | 6 animetimm, ashen | `timm.create_model(arch, pretrained=False, num_classes=n, **model_args)` + `safetensors.torch.load_file` + `load_state_dict(strict=True)`; `torch.inference_mode()`; `device: str = "cpu"` — `model.to(device)` at `load()`, input moved to the device in `predict_batch()`, output back on CPU (threaded through `create_backend` / `build_adapter`); `forward_head(forward_features(x), pre_logits=True)` for embeddings (subplan 06) |
| `TransformersTrustRemoteCodeBackend` | pixai | `AutoModel.from_pretrained(local_dir, trust_remote_code=True, local_files_only=True)` + `AutoImageProcessor.from_pretrained(...)`; `device: str = "cpu"` — `model.to(device)` at `load()`, input moved to the device in `predict_batch()`, output back on CPU; the repo's `tagger_pipeline.py`; a forward hook on `model.head` input gives the 1024-d embedding (subplan 06) |

`factory.py` maps `spec.loader.framework` → backend class (`onnxruntime` 9, `timm` 7, `transformers` 1); `adapters.py` maps slug → `AdapterBundle` (backend, preprocessor, layout, decoder, embedding capability) exactly as in `docs/abstraction_layer_findings.md` §4. The heavy runtimes are imported lazily inside `load()` — importing the factory imports no runtime (guarded by a test). `core/backends/common.py` resolves the weights path from the card: cl-tagger-v2's `loader.weights_file` carries a note (`v2_01a/model.onnx (+ model.onnx.data)`) and only the path part is used; onnxruntime resolves the `.data` file next to the graph.

### 3.3 `Preprocessor` + `LayoutAdapter` — `core/preprocess.py`, `core/layout.py`

```python
class Preprocessor(Protocol):
    target_size: tuple[int, int]
    def __call__(self, image: Image.Image) -> np.ndarray: ...   # float32 HWC, raw [0, 255]

@dataclass(frozen=True)
class LayoutAdapter:
    layout: Literal["NCHW", "NHWC"]
    channel_order: Literal["RGB", "BGR"]
    scale: Literal["[0,255]", "[0,1]", "[-1,1]"]
    mean: tuple[float, ...] | None
    std: tuple[float, ...] | None
    def apply(self, tensor: np.ndarray) -> np.ndarray: ...   # HWC (H,W,3) or (B,H,W,3) -> NCHW/NHWC
```

* **Image loading is Unicode-safe**: `path.read_bytes()` → `PIL.Image.open(io.BytesIO(...))` (the legacy `np.fromfile` + `cv2.imdecode` trick is replaced by the PIL equivalent, same guarantee).
* **Alpha** is decided by the recipe, not globally: `composite_on_white` (15 recipes) or `drop` (camie, cl-tagger-v2 — `convert('RGB')`).
* **Recipes** (one per family, parameterised by the spec card): `letterbox_pad_to_size` (animetimm, from the repo's `preprocess.json` via `PreprocessJsonAdapter`, which validates the parsed target size / normalize stats / interpolation / pad colour against the card), `pad_to_square_white` (WD v3, danbooru, cl-tagger, ashen), `letterbox_aspect_preserve` with pad (124,116,104) (camie), `stretch` (cl-tagger-v2), `resize_then_center_pad` (pixai). Interpolation per spec card (bicubic / LANCZOS / bilinear).
* **`LayoutAdapter` is separate from resizing**: the preprocessor returns raw `float32` HWC pixels in `[0, 255]`; channel order, scale, mean/std and the NCHW/NHWC transpose happen in `apply()`. `mean`/`std` present → `(x/255 - mean)/std`; otherwise `scale` applies directly (`[0,255]` keep, `[0,1]` ÷255, `[-1,1]` → −1..1). The 5 WD v3 cards are NHWC, the other 12 NCHW.
* The pixai `resize_then_center_pad` uses a float32 numpy reimplementation of torchvision's antialias bilinear filter (`resize_bilinear_antialias`) because the repo's `RescalePadProcessor` resizes the `[0,1]` tensor with `torchvision.transforms.functional.resize`; PIL's `Image.BILINEAR` differs by up to 2 grey levels (≈4e-3 probability change), the numpy filter matches torchvision to float32 precision.
* The reference implementation is the handoff's `scripts/preprocess_lib.py` (PIL+numpy, no imgutils, no OpenCV — D-014); the output of all 16 non-pixai recipes is pixel-identical to the handoff reference on the 6 fixtures, and pixai's matches its `RescalePadProcessor` to < 1e-6.

### 3.4 `TagDecoder` — `core/decoders.py`

```python
class TagDecoder(Protocol):
    slug: str
    names: list[str]                  # index -> tag
    categories: np.ndarray            # index -> canonical category id (D-016), dtype object
    rating_indices: dict[str, int]    # rating name -> index (may be empty)
    def decode(self, raw: np.ndarray, *, apply_sigmoid: bool) -> np.ndarray: ...  # [B, n] float32
    def threshold_artifacts(self) -> ThresholdArtifacts: ...
```

Five implementations, dispatched by the tag metadata file of the card (`build_decoder(spec, local_dir)`):

| decoder | models | metadata | notes |
|---|---|---|---|
| `SelectedTagsCsvDecoder` | animetimm ×6, WD v3 ×5, ashen, danbooru (13) | `selected_tags.csv` via stdlib `csv` (D-014) | integer `category` codes (0/4/9; danbooru 0 only) → canonical ids via `categories.json` (animetimm) / the card's `categories`; animetimm's `best_threshold` column is the per-tag layer |
| `TagMappingJsonDecoder` | cl-tagger | `cl_tagger_1_02/tag_mapping.json` `{"<idx>": {"tag", "category"}}` | labels `Rating/General/Meta/Character/Copyright/Artist/Model/Quality` |
| `CamieMetadataDecoder` | camie | `camie-tagger-v2-metadata.json` `dataset_info.tag_mapping.idx_to_tag` + `tag_to_category` | 7 lowercase categories; ratings 20–23 (`rating_general` … `rating_explicit`) |
| `PixaiConfigDecoder` | pixai | `config.json` `tags[]` + `tags_split` (`[["general", 15043], …]`, 6 categories incl. `style`) | ratings 30873–30876 in s/g/q/e order; the same file carries `category_best_threshold` |
| `ModelVocabularyJsonDecoder` | cl-tagger-v2 | `v2_01a/model_vocabulary.json` `idx_to_tag` + `tag_to_category` | scattered ratings (explicit 12672, general 15632, questionable 34491, sensitive 37462) |

Each reads its metadata file from the model's local dir and the expected `n_tags` from the spec: a count mismatch raises `TagCountMismatchError(slug, expected, found)` (the caller marks the model `invalid`; not a crash); an unknown category label/code raises `DecoderError` (never a silent drop); the card's `tags.rating_tags` indices are verified against the metadata names (`RatingTagMismatchError`).

`decode()` applies the sigmoid policy: `apply_sigmoid = (spec.output_kind == "logits")` (`decoders.sigmoid_policy(spec)`). WD v3 ONNX and danbooru `model_prob.onnx` are `probs` and must **not** be sigmoided; the sigmoid is computed in float64 and cast to float32. The decoder also carries the model's parsed `ThresholdArtifacts` (section 4.3): `thresholds.py` parses the five artifact kinds — animetimm `thresholds.csv` (+ `best_threshold` column), pixai `config.json` `category_best_threshold`, danbooru 0.38/0.73 from the card, camie `full_validation_results.json` OVERALL rows (`MACRO OPT` 0.4918 default, `MICRO OPT`/`BALANCED` 0.6143 presets), cl-tagger-v2 `v2_01a/model_tag_metrics.npz` (`best_thr` per-tag layer on by default; `tag_names` object array checked against the vocabulary; `calibration_table` float16 `[108139, 100]` parsed and exposed but **not applied**, D-029) — and the no-artifact state (`none`: WD v3 ×5, ashen, cl-tagger). Every parsed artifact is checked against the card (`verify_against_card`).

### 3.5 `EmbeddingCapability` — `core/embeddings.py`

```python
class EmbeddingCapability(Protocol):
    dim: int
    def extract(self, batch: np.ndarray) -> np.ndarray: ...   # [B, dim] float32
```

| models | class | path |
|---|---|---|
| 6 animetimm, ashen | `TimmEmbedding` | timm `forward_head(forward_features(x), pre_logits=True)` on the loaded backend's model |
| 3 animetimm with `model.onnx` (caformer-b36, eva02-large-448, swinv2-base-256) | `OnnxEmbedding` | the graph's `embedding` output (`backend.run_output(batch, "embedding")`) when the ONNX session is the active backend |
| 5 WD v3 | `WdV3TorchEmbedding` | torch weights (`config.json` architecture/num_classes/model_args + `model.safetensors`, `strict=True`), loaded lazily on the first `extract()` and released by `close()`/context exit (D-019); converts the ONNX batch (NHWC BGR `[0,255]`) to NCHW `/255` `(x − mean)/std` from `pretrained_cfg` |
| pixai | `HeadHookEmbedding` | forward hook on `model.head` input = MHAttnPool output (1024-d); L2 norm on fixture 01 = 73.6176 |
| danbooru, cl-tagger, camie, cl-tagger-v2 | — | none — reported as *no embeddings* |

**Attachment.** `build_embedding(spec, backend, local_dir)` returns a capability bound to the *same backend instance* the caller loads (`core.adapters.AdapterBundle`), or `None` for the 4 ONNX-only Group B models. Nothing loads at build time: the timm/ONNX/pixai capabilities resolve `backend.model` / `backend.run_output` at `extract()` time (the backends expose read-only `model`, `session`, `input_name`, `output_names()`, `run_output()` accessors), and `WdV3TorchEmbedding` creates its torch model only on the first `extract()`. `has_onnx_alt(spec)` is true only for the 3 animetimm ONNX alt graphs (the WD v3 `model.onnx` is the primary logits-only graph). 13/17 models have a capability.

## 4. The inference pipeline — `core/pipeline.py`

Pure functions over numpy arrays; no Qt, no model objects. One `ImageResult` per image.

### 4.1 Per-model scoring

1. preprocess (PIL → float32 tensor) → layout (channel order, scale, mean/std, NCHW/NHWC) → `backend.predict_batch(batch)` → `[B, n_classes]` float32.
2. `decoder.decode(raw, apply_sigmoid=output_kind == "logits")` → dense probabilities in `[0,1]`.

### 4.2 Ensemble average

For every tag name `t` in the union of the active models' vocabularies:
`score(t) = mean over the active models whose vocabulary contains t of p_m(t)` (D-017). Single-model runs reduce to that model's vector. The merge is order-independent (the mean), so the schedule (concurrent / serial) never changes the result.

`core.pipeline.ensemble_average(per_model)` validates the `ModelOutput`s, sorts the active models by slug, accumulates in float64 and returns an `EnsembleEntry(tag, score, category, sources)` per tag; `sources` lists the contributing slugs in ascending order. The merged `TagResult` takes its **category and vocabulary spelling** from the first active model in ascending slug order whose vocabulary contains the tag (D-033 — the 17 vocabularies disagree for 4,470 shared tag names, e.g. `asian` is `general` in animetimm/WD v3/camie and `meta` in cl-tagger/cl-tagger-v2); the rule is a pure function of the set of active models, so shuffling `per_model` or running concurrently never changes a row.

### 4.3 Threshold resolution (D-005, D-030)

Per model `m`, canonical category `c`, tag index `i` — first match wins:

1. **per-tag layer**, if enabled for `m` and `i` has a `best_threshold` (animetimm, cl-tagger-v2);
2. **user value** for `(m, c)` (the control in the threshold panel);
3. **artifact per-category** value (animetimm `thresholds.csv`, pixai `config.json`);
4. **artifact operating point** (danbooru 0.38 macro / 0.73 micro; camie 0.4918 macro / 0.6143 micro — the macro value is the default, the other is offered as a preset);
5. **0.5** (models with no artifact: WD v3 ×5, ashen, cl-tagger).

`thresholds.resolve(model, tag_index, user_values, per_tag_layer) -> float` is a pure function; the panel calls it to show effective values. `model` is the decoder (anything with `categories`, `threshold_artifacts()` and optionally `slug`); `user_values` maps canonical category ids (or `(slug, category)` pairs, which win) to the user's value, `None`/absent = unset; `per_tag_layer=None` uses the artifact's default (on only for cl-tagger-v2, off for animetimm) and `True`/`False` overrides it. `ThresholdArtifacts` carries `kind` (`per_category+per_tag`, `per_category`, `operating_point`, `per_tag`, `none`), `per_category`, `operating_point`, `profiles` (named presets: danbooru `macro_f1`/`micro_f1`, camie `MACRO OPT`/`MICRO OPT`/`BALANCED`), `per_tag` (float32, NaN where missing), `per_tag_column`, `per_tag_enabled_by_default`, and the cl-tagger-v2 `calibration_table`/`calibration_method` (exposed, never applied).

`core.pipeline.resolve_threshold(model, tag_index, user_values, per_tag_layer)` wraps it for one tag and `resolve_thresholds(model, user_values, per_tag_layer)` returns the whole `[n_tags]` float64 vector; `model` is a decoder or a `ModelOutput` (whose `artifacts` carry the model's `ThresholdArtifacts`, `None` = artifact-free 0.5). A user value overrides the artifact default and clearing it (absent / `None`) restores the artifact value. In the pipeline the comparison is the D-017 rule: each active model compares **its own** probability with **its own** resolved threshold (a `(slug, category)` pair in `user_values` wins over the bare category; `PredictOptions.per_tag_layers` toggles the per-tag layer per slug), a tag is emitted when at least one model clears its own threshold, and a request-level `static_threshold` (MCP `{"mode": "static", "value": ...}`) replaces every model's resolved threshold for that request.

### 4.4 MCut (dynamic threshold)

When enabled it replaces the threshold comparison for the image and overrides the per-model values (which are left untouched and come back when MCut is off). Computed on the **un-promoted** ensemble scores (the whole union of the active vocabularies, before promotion, negatives and categories):

```
p = [s for s in scores if s >= 0.05], sorted descending
if len(p) >= 2:  k = argmax(p[i] - p[i+1]);  dynamic_thresh = (p[k] + p[k+1]) / 2
else:            dynamic_thresh = 0.5 (documented fallback)
```

`core.pipeline.mcut(scores)` defines the edge cases: fewer than two values >= 0.05 (empty, single value, all below the floor) -> 0.5; all values equal -> the common value (every gap is 0, `argmax` picks index 0); tied largest gaps -> the first gap in descending order, i.e. the one at the highest scores (`np.argmax` returns the first index). `evaluate_pipeline(per_model, request) -> PipelineOutcome(tags, mcut_threshold)` records the cutoff (`None` when off) for `ImageResult.mcut_threshold`; `run_pipeline(per_model, request)` returns just the `list[TagResult]`. With MCut on, a non-promoted tag is emitted when its ensemble score is >= the cutoff; a promoted tag is kept regardless.

### 4.5 Positive promotion (D-003)

Applied after the ensemble average and before the threshold comparison; once per tag per image regardless of how many models produced it; skipped for images with `immune_positives`.

```
s = p * (1 + c)
promoted = s                                  if s <= 0.9
promoted = 0.9 + 0.1 * (1 - exp(-(s-0.9)/0.1)) if s > 0.9
```

A promoted tag is kept even when it would miss the threshold; its reported score is the promoted score and it is flagged `promoted`. Entry validation: the tag must exist in the vocabulary of at least one loaded model (exact name, case-insensitive) or the entry is rejected with a warning.

`core.pipeline.promote(score, coefficient)` is the pure curve: `c = 0` is the identity (including above the knee — the cap exists only to absorb a boost), `c = 1` doubles below the knee, the slope is 1 at 0.9 on both sides, and when a huge boost makes the float64 tail round to exactly 1.0 the result is clamped to `math.nextafter(1.0, 0.0)` so the asymptote is never reached. `validate_positives(positives, vocabularies)` returns `PositiveValidation(valid, rejected, warnings)`: valid entries are `(vocabulary_spelling, coefficient)` pairs, rejected entries carry a message, and a tag not in any loaded vocabulary (or an empty tag / invalid coefficient) is rejected with a warning. The collision with the negative list stays an entry-time rule of the list editor (D-002); the per-image filter is mechanical.

### 4.6 Negatives and immunity

`immune_negatives` on the image (nearest ancestor-or-self in the dataset tree, D-001) skips the negative substring filter for that image. The filter drops any tag whose name **contains** a negative substring, case-insensitive. `immune_positives` skips §4.5 for that image. The lists themselves are global.

`core.pipeline.effective_flags(path, immunity_map, *, root=None) -> ImmunityFlags` resolves each flag independently to the nearest ancestor-or-self entry that sets it (`False` when none does; a child overrides its folder; an entry may carry both keys or only one). Paths are relative to the dataset root: backslashes become `/`, `.`/`..` and repeated separators collapse, the root is the empty key (`""` or `"."`); an absolute path is made relative to `root` when given and rejected otherwise, map keys must be relative, and paths escaping the root are rejected. `filter_negatives(tags, negatives, *, immune=False)` skips the filter when `immune`; empty/whitespace negatives are ignored.

### 4.7 Categories, ordering, max tag count (D-016)

1. category toggles drop disabled categories (canonical id, plus per-model extras);
2. bins in canonical order: `general → quality → character → copyright → rating → meta → model → extras (alphabetical)`;
3. within a bin, descending score (ties broken by tag name ascending);
4. truncate to `max_tags` (10–300, default 75).

The caption text is the same list joined with `", "`.

`core.pipeline.apply_categories(tags, enabled)` accepts `None` (all), a collection of canonical ids, a single id, or the config's `{category: bool}` mapping; an unknown id raises `ValueError` (D-016). `order_and_cap(tags, max_tags)` applies the bins and the cap **after** the category and negative filters; `max_tags=None` means no cap (internal, used by the recorded-output check), while the user-configurable 10–300 range is clamped by `clamp_max_tags` / the config and GUI layers (`DEFAULT_MAX_TAGS = 75`). A promoted tag behaves like any other tag from here on.

### 4.8 Result objects

```python
@dataclass
class ModelOutput:
    slug: str; probs: np.ndarray; names: list[str]; categories: np.ndarray
    embedding: np.ndarray | None = None
    artifacts: ThresholdArtifacts | None = None   # from the decoder; None = 0.5 default

@dataclass
class TagResult:
    tag: str; score: float; category: str; promoted: bool; sources: tuple[str, ...]

@dataclass
class ImageResult:
    path: Path
    tags: list[TagResult]
    per_model: dict[str, ModelOutput]
    mcut_threshold: float | None = None
    errors: list[str] = field(default_factory=list)

@dataclass
class PredictOptions:                 # the request type of §5 (DESIGN §5 calls it PredictOptions)
    user_thresholds: Mapping[Any, float] | None = None       # category or (slug, category) -> value
    per_tag_layers: Mapping[str, bool | None] | None = None  # slug -> bool; None = artifact default
    mcut: bool = False
    enabled_categories: Collection[str] | Mapping[str, bool] | None = None  # None = all
    max_tags: int | None = 75                                # 10–300; None = no cap (internal)
    positives: Sequence[tuple[str, float] | Mapping[str, Any]] = ()
    negatives: Sequence[str] = ()
    immune_negatives: bool = False
    immune_positives: bool = False
    static_threshold: float | None = None                    # request-level override; MCut wins if both

@dataclass
class PipelineOutcome:
    tags: list[TagResult]
    mcut_threshold: float | None = None
```

`ImageResult.per_model` keeps the dense vectors so the raw export and a threshold change never need a second inference run. `ModelOutput.probs` is the 1-D `[n_tags]` float32 vector (a `[1, n_tags]` row is squeezed); `ModelOutput.artifacts` carries the decoder's `ThresholdArtifacts` so re-filtering an `ImageResult` needs no decoder lookup. `evaluate_pipeline(per_model, request)` returns the `PipelineOutcome` (tags + recorded cutoff); `run_pipeline(per_model, request)` returns the `list[TagResult]`. The engine (subplan 09) fills `ImageResult` from the outcome and the per-model outputs.

## 5. `InferenceEngine` and `TaggerWorker`

`core/engine.py` is pure Python + numpy + PIL (no Qt; importing it imports neither PySide6 nor torch/onnxruntime/psutil — guarded by `tests/test_engine.py::test_engine_import_does_not_import_qt_or_the_heavy_runtimes`). `core/worker.py` is the only module in `core/` that imports PySide6 (DESIGN §1).

```python
@dataclass(frozen=True)
class LoadedModel:
    slug: str; device: str; batch_size: int = 1
    state: Literal["ready", "error"] = "ready"
    error: str | None = None
    threads: int | None = None
    @property
    def ok(self) -> bool: ...        # state == "ready"

class ResultStore:                   # thread-safe: the worker writes, the GUI reads
    def update(self, result: ImageResult) -> None: ...          # upsert by path
    def update_many(self, results: Iterable[ImageResult]) -> None: ...
    def replace(self, results: Iterable[ImageResult]) -> None:  # whole-store swap (older paths dropped)
    def clear(self) -> None: ...
    def get(self, path) -> ImageResult | None: ...
    def paths(self) -> list[Path]; def results(self) -> list[ImageResult]
    def items(self) -> list[tuple[Path, ImageResult]]; __len__, __contains__, __iter__

class InferenceEngine:
    # PredictOptions lives in core/pipeline.py (user_thresholds, per_tag_layers,
    # mcut, enabled_categories, max_tags, positives, negatives, immune flags,
    # static_threshold); predict() calls evaluate_pipeline() for the tags and the
    # recorded mcut_threshold.
    def __init__(self, *, device_list: DeviceList | None = None, probe=None,
                 ram_budget_mb: float | None = None, cpu_threads: int | None = None,
                 model_root: Path | None = None,
                 bundle_factory: Callable[..., AdapterBundle] | None = None,   # default adapters.build_adapter
                 confirm_budget: Callable[[BudgetCheck], bool] | None = None,
                 amd_bug_report_hook: Callable[[AmdBugReport], None] | None = None,
                 experimental_amd: bool = False,
                 schedule_mode: Literal["concurrent", "serial"] = "concurrent") -> None: ...
    def load_model(self, slug: str, device: str | Sequence[str], batch_size: int = 1) -> LoadedModel: ...
    def unload_model(self, slug: str) -> None: ...
    def loaded(self) -> list[LoadedModel]: ...          # ready models, sorted by slug
    def status(self, slug: str) -> LoadedModel | None: ...   # ready or error record
    def errors(self) -> dict[str, str]: ...             # slug -> error message
    def predict(self, image, *, request: PredictOptions | None = None,
                with_embeddings: bool = False,
                models: Sequence[str] | None = None) -> ImageResult: ...
    def predict_batch(self, images, *, request: PredictOptions | None = None,
                      progress: Callable[[int, int], None] | None = None,
                      cancel: Callable[[], bool] | None = None,
                      with_embeddings: bool = False,
                      models: Sequence[str] | None = None) -> Iterator[ImageResult]: ...
    def refilter(self, result: ImageResult, request: PredictOptions | None = None) -> ImageResult: ...
    results: ResultStore                               # the batch path commits here
    schedule_mode: Literal["concurrent", "serial"]     # settable property
```

* **Model lifecycle.** `load_model(slug, device, batch_size=1)` resolves the device preference with `devices.resolve_device` (a device id or an ordered list; unavailable devices fall back to `"cpu"`), clamps the batch size with `devices.clamp_batch_size` (default 1, never below 1), then runs `devices.budget_check` at the clamped size: `refuse` → error state; `warn` → the injectable `confirm_budget(BudgetCheck) -> bool` callback must confirm (no callback / `False` → error state, message suffixed `(not confirmed)`). The adapter is built through `bundle_factory(slug, model_dir, threads=..., providers=..., device=...)` (default `adapters.build_adapter`): ONNX frameworks get `providers=devices.build_ort_providers(device, probe, experimental_amd=device_list.experimental_amd)`, the torch backends get `device=device`; `threads` defaults to `device_list.default_cpu_threads()` (physical cores, approved 2026-12-27). `backend.load(model_dir, spec)` then loads the weights. Loading a slug that is already loaded replaces it (the old bundle is closed first); an unknown slug raises `KeyError`.
* **Error state.** Any load failure — budget refuse, unconfirmed warn, adapter/decoder exception, backend exception, experimental AMD failure — returns a `LoadedModel` with `state="error"` and the message (never raises for a known slug); the model is not loaded, its failed bundle is closed, and other models keep working. Backend load failures go through `devices.handle_load_failure(slug, device_id, exc, device_list=..., hook=amd_bug_report_hook)`: on an experimental AMD device the hook runs and `ExperimentalAmdLoadError` is raised (D-004 — **no silent CPU fallback**: the engine never retries on `cpu`); elsewhere the error is re-raised and captured into the error state. `status(slug)` returns the error record, `errors()` maps slug → message, `unload_model` removes it.
* **Unload.** `unload_model(slug)` pops the model and its record, acquires the device lock (waiting for an in-flight backend call), calls `bundle.close()` (backend + embedding capability) and releases the device-lock entry when no model remains pinned to that device.
* **Probe snapshot.** `budget_check` and `build_ort_providers` read a `ProbeResult`; when the caller passes a `DeviceList` without a probe, the engine rebuilds the snapshot from the list (`probe_result_from_device_list`); `InferenceEngine(probe=...)` or no device list at all (live `devices.probe_system()`) also work.
* **Per-device locks (D-027).** One `threading.Lock` per device id (`_device_locks`), created at load and held by a model's `_ModelEntry`; every `backend.predict_batch` call (and the embedding `extract` next to it) runs under its device's lock, decoding runs outside it. Two concurrent callers on one device serialize (`max_active == 1`), two devices do not block each other (`max_active == 2`). A result is never yielded while the lock is held, and the worker emits its signals only after the engine call returns — no lock is held while emitting to the GUI.
* **Inference.** `predict` runs one image through the active models; `predict_batch` is an iterator over images in windows of `max(batch_size)` images, each model running its sub-batches of at most its own budget-clamped batch size (`[B, ...]` float32, stacked after `preprocessor(image)` + `layout.apply`). Each model decodes with `decoder.decode(raw, apply_sigmoid=sigmoid_policy(spec))` and fills a `ModelOutput(slug, probs, names, categories, embedding=None, artifacts=decoder.threshold_artifacts())`; `evaluate_pipeline(per_model, request)` gives `tags` + `mcut_threshold`; the row is `ImageResult(path, tags, per_model, mcut_threshold, errors)`. `predict_batch` calls `progress(done, total)` once per yielded image. `models=[...]` restricts a call to a subset of the loaded slugs (the MCP `models` field); an unknown/unloaded slug raises `ValueError`; no loaded model raises `RuntimeError("no models loaded")`. Models stay loaded across runs and across MCP requests.
* **Errors per image.** An image that cannot be opened (`preprocess.load_image` raises) yields an `ImageResult` with empty `tags`/`per_model`, `mcut_threshold=None` and `errors=[f"{path}: {Type}: {message}"]`; the batch continues. A model failure (preprocess/layout/backend/decode) is recorded as `f"{path}: {slug}: {Type}: {message}"` in `errors` and that model is skipped for those images while the others still contribute; an embedding failure is recorded and leaves `embedding=None` without dropping the tags. If every model failed for an image the row has empty `per_model`/`tags` and `mcut_threshold=None`.
* **Cancellation.** `predict_batch` checks `cancel()` between windows: when every model uses batch size 1 a window is one image, so the in-flight image finishes completely, its complete `ImageResult` is yielded and committed, and the loop stops before the next image. With a larger batch the in-flight window (one batch) finishes and its complete results are yielded. No partial result is ever produced, and `cancel()` before the first window yields nothing.
* **Threshold re-application.** `refilter(result, request)` re-runs `evaluate_pipeline(result.per_model, request)` — `per_model` carries the dense vectors and the decoder's `ThresholdArtifacts` — so no backend is called; `path`, `per_model` and `errors` are kept, `tags` and `mcut_threshold` are recomputed, and when the image is in `results` the stored row is replaced. Works without any loaded model.
* **Results store.** `engine.results` (`ResultStore`): `predict_batch` upserts every yielded result by path, so a new run replaces the stored result for every image it processed; results of an older run whose image the new run did **not** process stay in the store until `ResultStore.replace(results)` (a new run's snapshot — the store becomes exactly those results, older paths are dropped) or `clear()`. `predict` (the single-shot / MCP path) does not touch the store.
* **Schedules.** `devices.schedule(placement_map, device_list, mode=...)` gives the pins (`plan.assignments` → `load_model(slug, device_id)`); `engine.schedule_mode` chooses how the loaded models run: `"concurrent"` = one worker thread per device group (devices in device-list order, models by slug), `"serial"` = one queue in slug order. The ensemble merge is order-independent (D-017/D-033), so both schedules give identical rows.
* **Embeddings.** `with_embeddings=True` on `predict`/`predict_batch` calls `bundle.embedding.extract(batch)` under the device lock for the models that expose an embedding capability (13/17) and stores the `[dim]` row in `ModelOutput.embedding`; models without one get `None` (no error). The temporary embedding models (WD v3's lazy torch model, pixai's head hook) are released (`embedding.close()`) when the call that requested them returns — `predict_batch` once after the whole run, `predict` after the single call. `PredictOptions` is untouched.

`TaggerWorker(QThread)` (`core/worker.py`):

```python
class TaggerWorker(QThread):
    progress = Signal(int, int)      # done, total
    diag = Signal(str)               # warnings, per-image errors
    imageResult = Signal(object)     # each complete ImageResult (queued to the GUI thread)
    finished = Signal()              # QThread's own signal: emitted once when run() returns
    def __init__(self, engine, images, request=None, *, with_embeddings=False, parent=None): ...
    def run(self): ...               # loops engine.predict_batch, emits diag / imageResult
    def request_cancel(self): self._is_running = False   # SPEC names this attribute
    is_running: bool                 # property (the `_is_running` flag)
```

* `run()` iterates `engine.predict_batch(images, request=..., progress=self.progress.emit, cancel=lambda: not self._is_running, with_embeddings=...)`; per-image errors go out as `diag` lines (the `ImageResult.errors` strings) and each result is delivered through the `imageResult` signal (DESIGN §5's "emits imageResult via callback" — a queued Qt signal, which is what the GUI's `InferenceController` consumes on its timer). An exception from the engine (e.g. no models loaded) becomes one `diag` line; `run()` always returns, so `finished` is always emitted.
* `finished` is `QThread`'s built-in signal (same name/signature as the declared one): emitting it by hand would deliver it twice, so `run()` never calls `self.finished.emit()`.
* Cancellation is graceful: `request_cancel()` sets `_is_running = False`; the engine checks it between images, the in-flight image finishes completely, its complete result is delivered and committed, the loop exits cleanly before the next image, no partial result is committed, and `finished` is still emitted. `run()` sets `_is_running = False` when it returns.
* Qt signals emitted from `run()` are queued to the receiver's thread — the worker never touches a widget. Tests drive it with a `QCoreApplication` / `QEventLoop` (`QT_QPA_PLATFORM=offscreen` is set by `tests/conftest.py`).

## 6. Devices, placement, batching, scheduling — `core/devices.py`

`core/devices.py` is pure Python over probe data: no Qt, no weight loading, and importing it imports neither torch, onnxruntime nor psutil (the heavy runtimes are imported lazily inside `SystemDeviceProbe`; guarded by `tests/test_devices.py::test_devices_import_does_not_import_the_heavy_runtimes`).

**Probe (D-025).**

```python
@dataclass(frozen=True)
class GpuInfo:
    index: int; name: str
    vram_total_mb: float | None = None; vram_free_mb: float | None = None
    kind: str = "cuda"            # "cuda" | "rocm" | "directml"

@dataclass(frozen=True)
class ProbeResult:
    cpu_logical: int; cpu_physical: int | None
    ram_total_mb: float; ram_available_mb: float
    gpus: tuple[GpuInfo, ...] = (); ort_providers: tuple[str, ...] = ()

class DeviceProbe(Protocol):
    def probe(self) -> ProbeResult: ...
```

`SystemDeviceProbe` (and `probe_system()`) is the real probe: CPU cores (`os.cpu_count()` + `psutil.cpu_count(logical=False)`), RAM (`psutil.virtual_memory()`), ORT providers (`onnxruntime.get_available_providers()`), NVIDIA GPUs (`torch.cuda.is_available()` / `device_count()` / `get_device_name(i)` / `mem_get_info(i)` → `pynvml` → `nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader,nounits` with a 5 s timeout), and AMD devices as their own kinds: ROCm from a HIP torch build (`torch.version.hip`) or `ROCMExecutionProvider`, DirectML from `DmlExecutionProvider` (a generic `rocm:0` / `directml:0` when only the provider signals the device). Every failure returns an empty list/zero — the probe never raises and never hangs. On this box the real probe returns 12 logical / 6 physical cores, 93.9 GB RAM, no GPU and `AzureExecutionProvider, CPUExecutionProvider` (`scripts/device_check.py`).

**Device list (D-021).** `DeviceEntry(id, kind, name, vram_mb, vram_free_mb, enabled, priority, available, experimental, index)`; `DeviceList(entries, cpu_logical, cpu_physical, ram_total_mb, ram_available_mb, ort_providers, experimental_amd)`. `cpu` is always present (`id="cpu"`), one entry per GPU (`cuda:0`, `cuda:1`, …), `priority` defaults to the list position and the list order is the user's order. `DeviceList.from_probe(probe, experimental_amd=False)` builds it from a snapshot; `to_config()` emits the D-021 shape `[{"id", "enabled", "priority"}, ...]` in list order; `from_config(entries, probe, experimental_amd=False)` rebuilds it: the configured order/`enabled`/`priority` are kept, a configured id the probe does not see (e.g. `cuda:1` on this box) is kept with `available=False` and never dropped, detected devices not in the config are appended enabled, and AMD entries are hidden while `experimental_amd` is off (D-004) — when on they carry `experimental=True` and `(experimental)` in `label`. `default_cpu_threads()` follows SPEC §1.2: physical cores, falling back to logical.

**Placement (D-034).** `suggest_placement(slug, device_list)` reuses `registry.suggested_device(slug)` (the 20/30 rule — `< 20` CPU-s/img → `cpu`, `20–30` → `either`, `>= 30` → `gpu`):

| suggestion | placement list |
|---|---|
| `cpu` | `["cpu"]` |
| `either` | `["cpu", *enabled GPUs in device order]` (CPU preselected) |
| `gpu` | `[*enabled GPUs in device order, "cpu"]` (GPU first, `"cpu"` fallback) |

With no enabled + available GPU every list is `["cpu"]`, and every list contains `"cpu"`. `resolve_device(preference, device_list)` returns the first enabled + available device in the list, falling back to `"cpu"`. Placement reaches the backends two ways: **torch** — `TimmBackend` / `TransformersTrustRemoteCodeBackend` take `device: str = "cpu"`, call `model.to(device)` at `load()` and move the input tensor to the device in `predict_batch()` (the output comes back on CPU); threaded through `create_backend(..., device=...)` and `build_adapter(..., device=...)`. **ONNX** — `build_ort_providers(device_id, probe, experimental_amd=False)` returns the list `OnnxBackend(providers=...)` passes straight to `ort.InferenceSession`: a list of `(name, options)` tuples with `{"device_id": n}` per GPU provider, always ending in `("CPUExecutionProvider", {})`. CUDA devices map TensorRT (when available) → CUDA → CPU; CPU gives `[("CPUExecutionProvider", {})]`; the AMD providers (`ROCMExecutionProvider`, `DmlExecutionProvider`) are included only when `experimental_amd` is on; unknown providers (e.g. `AzureExecutionProvider`) are ignored.

**Budgets.** `estimated_peak_mb(slug, batch_size)` — the measured batch-1 peak plus the activation share per extra batch item (batching multiplies the activation share, not the weights):

```text
weights_mb    = spec.loader.peak_rss_mb                       # measured RSS after load
activation_mb = max(0, spec.runtime.peak_rss_mb - weights_mb)  # the batch-1 activation share
estimate(b)   = spec.runtime.peak_rss_mb + activation_mb * (b - 1)
```

(`loader.peak_rss_mb` is the measured RSS after loading the actual weights; `size_gb` is the repo size including unused alternates, so it is not used.) `budget_check(slug, device_id, batch_size, *, ram_budget_mb, device_list, probe)` returns `BudgetCheck(slug, device_id, batch_size, estimated_mb, limit_mb, available_mb, status, message)` with `status ∈ {"ok", "warn", "refuse"}`: on CPU the budget is the user's `ram_budget_mb` (warn when exceeded, needs confirmation) and the available RAM is the hard ceiling (refuse); on a GPU the budget is the selected GPU's free VRAM (warn) and its total VRAM is the hard ceiling (refuse). An unavailable, disabled or unknown device is refused; unknown RAM/VRAM warns (cannot check).

**Batch size (D-008).** Default 1, per model. `clamp_batch_size(slug, device_id, requested, *, ram_budget_mb, device_list, probe)` returns the largest size ≤ `requested` whose `budget_check` is `ok` (binary search — the estimate is monotone), never below 1; a spec with `batching.supported == False` is pinned to 1 (all 17 support batching).

**Scheduling.** `schedule(placement_map, device_list, mode="concurrent"|"serial")` resolves each slug with `resolve_device` and returns a `SchedulePlan(mode, groups)`: `concurrent` — one `ScheduleGroup(device_id, models)` per device (devices in device-list order, models by slug), each `ScheduledModel(slug, device_id)` pinned; `serial` — one group (`device_id=None`) whose models are in slug order with their pins. The plan is data only; the per-device locks belong to subplan 09's `InferenceEngine` (D-027). The ensemble merge is order-independent (mean per tag, D-017), so both schedules give identical results (`tests/test_devices.py::test_concurrent_and_serial_schedules_produce_identical_merged_results`).

**Experimental AMD (D-004).** Off by default: AMD devices are hidden from the device list and their providers are not included in the ORT provider list. On: they are listed with `experimental=True` and `(experimental)` in `label`. `handle_load_failure(slug, device_id, error, *, device_list, hook=None)` calls the named bug-report hook (default `default_amd_bug_report_hook` logs; injectable for tests) and raises `ExperimentalAmdLoadError` on an experimental AMD device — there is no silent CPU fallback; on any other device the failure is re-raised unchanged and the hook is not called.

> **GPU paths are untested here (D-025).** This sandbox has no GPU (`torch.cuda.is_available() == False`, ORT providers `AzureExecutionProvider, CPUExecutionProvider`). Device enumeration, provider mapping, placement, budgets and the torch `.to(device)` calls are exercised with fake probes, fake provider lists and fake torch/timm/transformers modules (`tests/test_devices.py`, `tests/test_backends.py`); no CUDA / TensorRT / ROCm / DirectML execution was run.
>
> **Manual GPU check (on a GPU machine):**
> 1. `python scripts/device_check.py` shows the GPU(s) (`cuda:0` with name and VRAM) and `CUDAExecutionProvider` in the ORT provider list; the placement table suggests `["cuda:0", "cpu"]` for the GPU-first models.
> 2. Load one small model on `cuda:0` — e.g. `wd-vit-v3` with `OnnxBackend(..., providers=build_ort_providers("cuda:0", probe))` + `backend.load(...)`, or `animetimm-swinv2-base-256` with `create_backend("animetimm-swinv2-base-256", device="cuda:0")` + `load()`.
> 3. Run fixture `01_portrait.png` through the backend and compare the top-50 names and scores with `booru_taggers_abstraction_layer_handoff/reports/outputs/<slug>.json` (top-50 identical, `max |Δp| ≤ 1e-4`, D-024).
> 4. Run the AMD check only with `experimental_amd=True` on ROCm/DirectML hardware; a load failure must show the bug-report hook message, never a silent CPU fallback.

## 7. Model library: storage, inspection, downloads

### 7.1 `ModelStore` (`core/model_store.py`)

`ModelStore(root).inspect()` → `dict[slug, ModelState]` with `ModelState(status, path, missing, reason, n_tags_found, size_bytes)`; `status ∈ {ready, incomplete, invalid}` for the 17 known slugs and `unknown` for unrecognised folders (`custom:<folder>`). `root` defaults to `paths.default_model_dir()`. Family signature detection (SPEC §1.2 *Smart inspection*), most specific first: cl-tagger-v2 `v2_01a/model_vocabulary.json` + `v2_01a/model.onnx.data`; cl-tagger `cl_tagger_1_02/tag_mapping.json`; camie `camie-tagger-v2-metadata.json`; pixai `config.json` + `tagger_pipeline.py`; danbooru `onnx/model_prob.onnx`; animetimm `model.safetensors` + `preprocess.json` + `selected_tags.csv`; WD v3 `model.onnx` + `selected_tags.csv`; ashen `model.safetensors` + `selected_tags.csv` (no `preprocess.json`, no `model.onnx`; D-031). The order resolves the overlaps: animetimm models that also ship `model.onnx` stay animetimm, and WD v3 repos that also ship `model.safetensors` stay WD v3.

Required files per family = signature + canonical loader weights + tag metadata (de-duplicated): animetimm `model.safetensors`, `preprocess.json`, `selected_tags.csv`; WD v3 `model.onnx`, `selected_tags.csv`; ashen `model.safetensors`, `selected_tags.csv`; danbooru `onnx/model_prob.onnx`, `selected_tags.csv`; cl-tagger `cl_tagger_1_02/model.onnx`, `cl_tagger_1_02/tag_mapping.json`; camie `camie-tagger-v2.onnx`, `camie-tagger-v2-metadata.json`; pixai `model.safetensors`, `config.json`, `tagger_pipeline.py`; cl-tagger-v2 the six `v2_01a` weight files (`model.onnx`, `model.onnx.data` and the four `model_split_files` parts) + `v2_01a/model_vocabulary.json` — the external `.data` is mandatory. Alternates/duplicates (`pytorch_model.bin`, `model.msgpack`, tfevents, `model.safetensors` for WD v3, `onnx/model.onnx` for danbooru, `model_optimized.onnx` for cl-tagger) are never required and never invalidate a folder.

Validation = every required file present (else `incomplete` with `missing`) + every required file's size within the named tolerance of the per-file size in the bundled `data/hf_inventory.json` (copy of the handoff's `recon/hf_inventory.json`, the only source of per-file sizes — `download_manifest.json` is aggregate-only) + the tag metadata parses to the expected `n_tags` (`selected_tags.csv` data rows; `idx -> {tag, category}` for cl-tagger; `dataset_info.tag_mapping.idx_to_tag` for camie; `tags[]` for pixai; `idx_to_tag` for cl-tagger-v2). **Size tolerance:** `SIZE_TOLERANCE_RATIO = 1e-6`, `SIZE_TOLERANCE_BYTES = 0`; `size_within_tolerance(actual, expected)` allows `max(SIZE_TOLERANCE_BYTES, int(expected * SIZE_TOLERANCE_RATIO))` bytes (0 bytes below ~1 MB). Expected sizes are exact HF API byte counts and a complete download matches them byte-for-byte, so the window only absorbs filesystem/export rounding and cannot mask a truncated download (an interrupted download keeps the `.incomplete` suffix or is short by whole chunks — kilobytes to gigabytes). **Read-only**: it never moves, copies or deletes files.

Layouts: `<root>/<slug>/` (`download_models.py`), `<root>/<repo-basename>/`, and the HF cache layout `models--<org>--<repo>/snapshots/<rev>/` (revision = the card's `revision` when present, else the single snapshot, else the newest); the snapshot path is returned in place, never copied.

`unknown` folders (direct subfolders with a weights file — `.onnx`, `.safetensors`, `.bin`, `.pt`, `.pth`, `.ckpt`, `.msgpack` — and no known signature) are reported as `custom:<folder>` and offered as a **custom model** (D-028): the user picks a backend family, a preprocessing recipe (with editable controls), a tag file + column format, rating indices and category map; stored as `custom:<folder>` in the config. `ModelStore.custom_candidates()` returns the `CustomModelSpec` placeholders (the dialog is subplan 15); empty/non-model folders are ignored. A non-slug folder that matches a signature is tied to the model when the family has a single slug; a signature-only folder of an ambiguous family (5 WD v3 / 6 animetimm models) is left unreported.

CLI: `python -m booru_dataset_tagger.core.model_store --inspect DIR` prints the table (slug, status, path, reason/missing, n_tags, size).

### 7.2 `core/download.py` (D-022, D-023, D-032)

* **Token** (`TokenSource.resolve()`, D-022): GUI field (session only) → `HF_TOKEN` → `HF_token.txt` in the workspace root → `HF_token.txt` next to the config file (`paths.config_dir()`). Blank values are skipped; the resolved value is registered with `logsetup.register_secret()` and every error string goes through `redact()` — the token never reaches the log, the config, the manifest or an error message.
* **Download** (`download_model(slug, store, token, progress, cancel)`, D-023): `huggingface_hub.snapshot_download(repo_id, local_dir=<store>/<slug>, allow_patterns=<the inventory's file list minus exclude_patterns>, cache_dir=<store>/.hf_cache, token=…, tqdm_class=…)` in a worker thread. `progress(bytes_done, bytes_total)` is polled from the bytes on disk (finished files + `*.incomplete` files under `<store>/<slug>/.cache/huggingface/download/`) against the inventory total; `cancel()` stops the download (xet: `abort_xet_session()`; HTTP: the tqdm hook raises `DownloadCancelled`) and leaves a resumable partial state. 401/403 (`GatedRepoError`, `HfHubHTTPError` status 401/403) → `gated_denied` with an actionable message naming the token field, `HF_TOKEN` and `HF_token.txt`.
* **Cache layout (D-032)**: with `local_dir`, huggingface_hub 1.33.0 does not use `cache_dir` for the file contents — it replicates the repo into `<store>/<slug>/` and keeps its metadata and `*.incomplete` files under `<store>/<slug>/.cache/huggingface/` (ignored by `ModelStore` and by verification). It still writes `<cache_dir>/models--<org>--<repo>/refs/<rev>`, and the xet chunk cache defaults to `$HF_HOME/xet`. `download_environment()` therefore passes `cache_dir=<store>/.hf_cache`, sets `HF_XET_CACHE=<store>/.hf_cache/xet`, disables telemetry (`constants.HF_HUB_DISABLE_TELEMETRY`) and points `constants.AGENT_HARNESSES_PATH` at `<store>/.hf_cache/.agent_harnesses.json` (restored afterwards) — nothing writes into `$HF_HOME` (this sandbox's `<workspace>/.cache/huggingface`). `HF_XET_CHUNK_CACHE_SIZE_BYTES` defaults to 0 → no chunk data is kept. **HTTP is the default transport (D-032):** `constants.HF_HUB_DISABLE_XET` is patched to True for the download unless `download_model(..., use_xet=True)` (CLI `--xet`) asks for xet; xet stays fully supported. Resumption is per file: completed files are skipped via the local-dir metadata (commit hash/etag); the interrupted file restarts in 1.33.0 (unique temp name per run, no cross-run Range resume).
* **Verification** (`verify_model(slug, store, exclude_patterns=())`): per file against the bundled `data/hf_inventory.json` — the **full** inventory file list minus `exclude_patterns` (not only `ModelStore`'s required files), using `model_store.expected_file_sizes()` and `size_within_tolerance()`. Fields: `files_expected`, `files_present`, `files_ok`, `bytes_expected`, `bytes_on_disk`, `missing`, `size_mismatches` (`{rel: {expected, actual}}`), `extra` (informational — never fails a download), `error`, `excluded_patterns` — the handoff manifest's record shape (`log` kept, always `null`: the app logs centrally). Status: `ok` / `incomplete` (missing or size mismatch) / `error` (download exception or unknown repo) / `gated_denied`. Handoff mapping (`HANDOFF_STATUS`): `ok`→`ok`, `incomplete`→`partial`, `error`→`partial`, `gated_denied`→`blocked`.
* **Manifest**: the app's own `<store>/download_manifest.json` (atomic replace, outside the handoff), top level `generated` / `updated` / `download_order` / `exclude_patterns` / `status_counts` / `total_bytes_expected` / `total_bytes_on_disk` / `repos` (repos in `DOWNLOAD_ORDER`). Written after every repo.
* **CLI**: `python scripts/download_models.py --all | --group A|B|C | --slug SLUG … [--verify-only] [--store DIR] [--exclude PATTERNS] [--time-budget SECONDS]`. `--verify-only` prints the per-repo table plus the `ModelStore` summary line; exit 0 iff every selected repo is `ok`, 1 otherwise, 2 on the time budget (resumable). Disk pre-flight refuses when free space minus the needed bytes would drop below 10 GB.

## 8. Configuration persistence — `core/config.py` (D-021)

One JSON document, `"config_version": 1`. Schema (field names are the contract):

```json
{
  "config_version": 1,
  "dataset": {"root": "/abs/path", "recursive": true, "filter": ""},
  "engine": {
    "model_storage_dir": "/abs/models",
    "active_models": ["wd-vit-v3"],
    "thresholds": {"wd-vit-v3": {"general": 0.35, "character": 0.47, "rating": 0.39}},
    "per_tag_layer": {"cl-tagger-v2": true},
    "mcut": false,
    "categories": {"general": true, "quality": true, "character": true,
                   "copyright": true, "rating": true, "meta": true, "model": true},
    "max_tags": 75,
    "negatives_file": "/abs/negatives.txt",
    "positives": [{"tag": "1girl", "coefficient": 1.0}],
    "immunity": {"sub/dir": {"immune_negatives": true, "immune_positives": false}},
    "preprocessing": {"wd-vit-v3": {}}
  },
  "hardware": {
    "devices": [{"id": "cpu", "enabled": true, "priority": 0}],
    "cpu_threads": 12,
    "ram_budget_mb": 60000,
    "placement": {"wd-vit-v3": ["cpu"]},
    "batch_size": {"wd-vit-v3": 1},
    "experimental_amd": false
  },
  "exports": {
    "captions": {"enabled": true, "folder": null},
    "embeddings": {"enabled": false, "folder": null, "name_template": "{stem}.embeddings.json", "float16_b64": false},
    "raw": {"enabled": false, "container": "npz", "folder": null}
  },
  "mcp": {
    "binds": [{"address": "127.0.0.1", "port": 8765, "enabled": true}],
    "default_return": ["tags_csv", "tags"]
  }
}
```

* `immunity` stores only nodes that differ from the inherited default, relative to the dataset root (D-001).
* `hardware.devices` is `DeviceList.to_config()` / `DeviceList.from_config()` (`core/devices.py`, §6): the list order is the user's order, `priority` defaults to the list position, and a device that does not exist on this machine is kept and marked unavailable, never silently dropped (D-021). `hardware.cpu_threads` defaults to physical cores (SPEC §1.2), falling back to logical cores; `null` in the document means *auto* (`DeviceList.default_cpu_threads()`).
* On load: unknown `config_version` → explicit error (`ConfigVersionError`); a missing `config_version` is assumed to be 1 and reported; missing fields → defaults; an invalid value → a `ValidationIssue` + its default; an unknown key → a `ValidationIssue` (never copied into a saved document); a device that does not exist on this machine is reported and marked unavailable, never silently dropped.
* The negative list is a separate `.txt` (one substring per line), path in `engine.negatives_file` (default `<config dir>/negatives.txt`, `null` = no file).
* Last-used config path is remembered in `QSettings`; the default location is the Qt app-config dir (`config.json`).

### 8.1 The API — `core/config.py` (as built, subplan 10)

Pure Python + stdlib `json` + `core.devices` + `core.pipeline` (`effective_flags`); importing it loads neither Qt nor torch / onnxruntime / psutil.

**Dataclasses** (defaults in brackets):

| class | fields |
|---|---|
| `AppConfig` | `config_version=CONFIG_VERSION (1)`, `dataset`, `engine`, `hardware`, `exports`, `mcp` |
| `DatasetConfig` | `root=None`, `recursive=True`, `filter=""` |
| `EngineConfig` | `model_storage_dir=str(paths.default_model_dir())`, `active_models=[]`, `thresholds={}`, `per_tag_layer={}`, `mcut=False`, `categories={7 canonical: True}`, `max_tags=75`, `negatives_file=str(paths.config_dir() / "negatives.txt")`, `positives=[]`, `immunity={}`, `preprocessing={}` |
| `HardwareConfig` | `devices=[{"id": "cpu", "enabled": True, "priority": 0}]`, `cpu_threads=None` (auto), `ram_budget_mb=None`, `placement={}`, `batch_size={}`, `experimental_amd=False` |
| `ExportsConfig` | `captions=CaptionExport(enabled=True, folder=None)`, `embeddings=EmbeddingExport(enabled=False, folder=None, name_template="{stem}.embeddings.json", float16_b64=False)`, `raw=RawExport(enabled=False, container="npz", folder=None)` |
| `McpConfig` | `binds=[McpBind(address="127.0.0.1", port=8765, enabled=True)]`, `default_return=["tags_csv", "tags"]` |

**Functions and methods**

* `load(path=None, *, probe=None) -> (AppConfig, list[ValidationIssue])` — default path `paths.config_file()`. A missing file returns the defaults with no issues; an unreadable file, bad UTF-8 or invalid JSON raises `ConfigReadError`; a `config_version` other than 1 (including `null`, `"1"`, `True`) raises `ConfigVersionError` (both subclass `ConfigError`). With `probe` (a `DeviceProbe` or `ProbeResult`), `hardware.devices` is validated through `device_list`; `probe=None` skips hardware validation — `load()` never calls `probe_system()`.
* `AppConfig.from_dict(data, *, probe=None) -> (AppConfig, list[ValidationIssue])`, `AppConfig.to_dict() -> dict` (DESIGN §8 key order; `Path` values are written as strings), `AppConfig.save(path=None) -> Path` — deterministic JSON (2-space indent, UTF-8, trailing newline), parent directories created, atomic temp-file + `os.replace`; writes the current schema only (a non-serialisable value raises `ConfigError`).
* `ValidationIssue(path, message, kind)` — `path` is the dotted field path (`engine.max_tags`, `hardware.devices[1].id`, `mcp.binds[0].port`); `kind` is `invalid` (`ISSUE_INVALID`), `unknown_key` (`ISSUE_UNKNOWN_KEY`) or `stale_device` (`ISSUE_STALE_DEVICE`); `str(issue)` is `"<path>: <message>"`.
* `device_list(config, probe) -> (DeviceList, list[ValidationIssue])` — `DeviceList.from_config(config.hardware.devices, probe, experimental_amd=config.hardware.experimental_amd)`; a configured device the probe does not see is kept with `available=False` and reported as `stale_device` at `hardware.devices[i].id`; a structurally invalid hand-built list falls back to `DeviceList.from_probe` with an `invalid` issue. AMD entries hidden while the flag is off are not reported (the config keeps them).
* `compact_immunity(immunity, *, root=None) -> dict[str, dict[str, bool]]` — the D-001 "only differing nodes" helper built on `core.pipeline.effective_flags`: each flag equal to the value inherited from the nearest strict ancestor (default `False`) is dropped, empty entries are dropped, keys are sorted and POSIX-relative; accepts `ImmunityFlags` values and absolute paths inside `root`; a fixed point that leaves `effective_flags` unchanged for every path.
* `default_negatives_file() -> Path`, `load_negatives(path=None) -> list[str]`, `save_negatives(path, negatives) -> Path` — one substring per line, UTF-8, surrounding whitespace stripped, blank lines ignored, order preserved, trailing newline; a missing file reads as `[]`; an unreadable file raises `ConfigError`; a non-string entry raises `TypeError`.
* `last_config_path(*, settings=None) -> Path | None`, `set_last_config_path(path, *, settings=None)` — `QSettings(SETTINGS_ORGANIZATION, SETTINGS_APPLICATION)` with both = `paths.APP_NAME` (`app.py` sets no organisation name), key `config/last_path`, absolute paths, `None` clears; `settings=` injects an isolated store for tests.

**Validation rules** — missing fields take defaults; an invalid value is reported and replaced by its default (or dropped where no default exists): `max_tags` int in 10–300; `thresholds` slug → category → number in [0, 1] (category ids from `categories.CATEGORY_ORDER`, the 7 canonical plus `artist`, `style`, `year`); `per_tag_layer` slug → bool; `categories` canonical ids default `true`, extras accepted, unknown ids reported; `positives` `[{"tag": non-empty str, "coefficient": finite >= 0}]` (duplicates kept, order kept); `immunity` relative keys only (`sub\dir` → `sub/dir`, absolute / drive / `..` keys reported and dropped); `preprocessing` slug → object (opaque per-model settings kept verbatim); `devices` entries `{id, enabled, priority}` (unknown keys reported, duplicate ids dropped); `cpu_threads` `null` or int >= 1; `ram_budget_mb` `null` or number >= 0; `placement` slug → ordered device-id list (no duplicates); `batch_size` slug → int >= 1; `exports.raw.container` in `npz` / `json`; `mcp.binds` entries `{address, port 1–65535, enabled}` (an empty list is accepted; a non-list or all-invalid list falls back to the default loopback bind); `mcp.default_return` a non-empty subset of `tags_csv, tags, embeddings, raw`. Model slugs are not restricted to the 17 registry slugs (custom models, D-028). The schema has no token field; a stray token key is an `unknown_key` issue and its value is never written (D-022).

## 9. File formats

### 9.1 Captions — `<image_stem>.txt`

UTF-8, one line: the tag list in §4.7 order, joined with `", "`. Written next to the image or into the configured export folder.

### 9.2 Embeddings — `<image_stem>.embeddings.json` (SPEC §1.2)

```json
{"image": "01_portrait.png",
 "embeddings": [{"model": "wd-vit-v3", "dim": 768, "vector": [0.0137, -0.0421]}]}
```

Only ticked models; values rounded to 6 decimals; optional float16 base64 form (`"vector_f16_b64": "..."`, ~4× smaller).

### 9.3 Raw scores — `<image_stem>.raw.npz` (D-020)

One file per image; keys `scores_<slug>` (float16 `[n_classes]`) and `tags_<slug>` (unicode `[n_classes]`), one pair per model in the run; pre-filter (no thresholds, no category filter, no negatives). JSON variant `<image_stem>.raw.json` with `{"model", "n_classes", "scores"}` when the container is JSON.

### 9.4 Positives and negatives

`positives` in the config (`[{"tag": …, "coefficient": …}]`); negatives in the `.txt` file; immunity in `engine.immunity`.

## 10. MCP server — `mcp/server.py`, `mcp/protocol.py`

* **Bind list** (D-009): `[{"address", "port", "enabled"}]`; candidates from the host — loopback `127.0.0.1` / `::1`, the localnet address of every physical interface (name, IPv4, IPv6, up/down), wildcards `0.0.0.0` / `::`. Default loopback only, shared port 8765. `0.0.0.0` / `::` together with a specific address of the same family on the same port is refused. Entries matched by interface name; **Apply** rebinds the listener without reloading models; **Refresh** re-enumerates.
* **Exposed** marking + warning for any non-loopback entry; **no authentication** (D-010).
* **Request** (SPEC §1.2): `image {path|b64}`, `return` ⊆ `tags_csv, tags, embeddings, raw` (default `tags_csv` + `tags`), `positives`, `negatives`, `threshold {mode: mcut|static, value}`, `models` (default all loaded).
* **Response**: `tags_csv`, `tags [{tag, score, category, promoted}]`, `embeddings [{model, dim, vector}]`, `raw` = file paths only.
* **Framing** (D-018): MCP Streamable HTTP — JSON-RPC 2.0 `initialize` / `tools/list` / `tools/call` with one tool `tag_image` whose arguments are the request object; the same handler is reachable as `POST /tag` with the bare body.
* **Concurrency**: stdlib `ThreadingHTTPServer`; handlers call `engine.predict` and queue on the per-device locks (D-027). Model initialisation is non-blocking (background); the server answers `tools/list` while models load.
* **Exports in MCP mode** go to the configured export folder; the response carries their paths.

## 11. GUI — PySide6

* **`MainWindow`** — menus (File, Run, Models, Tools, Help), status bar (last message, exposure warning), docks: models, thresholds, categories, positives/negatives, devices, MCP, run.
* **Dataset tree** — `DatasetTreeModel(QAbstractItemModel)` with lazy children (`canFetchMore`/`fetchMore` read the folder on expand), three checkboxes per node: *process* (tri-state), *immune to negatives*, *immune to positives* (tri-state, inherited). `DatasetFilterProxy(QSortFilterProxyModel)` filters by extension/name. Selection resolves to `set[Path]`; folders expand at run time.
* **Per-image tag view** — `TagTableModel(QAbstractTableModel)`: columns *tag · score · source model · origin (auto/manual)*; `QTableView` + `WordWrapDelegate`; only rows above threshold are materialised (bounded by `max_tags`). A `TagListController` holds the element list (D-007); `pinned: set[str]`; an inference update rewrites every non-pinned tag and leaves pinned ones alone.
* **Undo/redo** — one `QUndoStack` per image, one `QUndoCommand` per tag edit (`AddTag`, `RemoveTag`, `RenameTag`, `ChangeScore`); `createUndoAction()` / `createRedoAction()` bound to `Ctrl+Z` / `Ctrl+Y`; undoing the last applied command of a tag releases its pin. The comma-separated text box is a view: a commit parses the text, diffs against the element list and pushes per-tag commands (reorder/whitespace → no command).
* **Threshold panel** — per model × per category precision spinboxes (4 decimals) + non-linear sliders + a master control; editing a value re-filters the displayed results immediately from the in-memory `ImageResult.per_model` (no re-inference); per-tag layer toggle for the two models that ship it (on by default for cl-tagger-v2); MCut toggle.
* **Categories / max count** — 7 canonical toggles + per-model extras; `QSpinBox` 10–300, default 75.
* **Positives** — `+ Add` accepts comma-separated tags, one coefficient per line; validation against the loaded vocabularies; collision with the negative list removes the negative entry (announced, undoable). **Negatives** — list editor over the `.txt`.
* **Models panel** — 17 rows with state (`ready` / `incomplete` / `unknown` / `invalid`), load/unload, storage-dir chooser, download progress, gated token field (masked, session only), custom-model registration.
* **Devices panel** — GPU rows (enable, order, priority), CPU threads, RAM budget, per-model placement + batch size, experimental AMD.
* **Run panel** — dataset root, recursive toggle, Run, progress bar, **Cancel Batch**.
* **MCP panel** — bind list editor (address, port, enabled), Apply, Refresh, exposed warning, status.
* **Preview** — `PreviewWindow` with aspect-preserving `QPixmap` scaling.

## 12. Error handling

| failure | behaviour |
|---|---|
| config unreadable / bad version | dialog with the reason, start from defaults, never overwrite the file until the user saves |
| model fails to load | row goes to *error* with the message; other models keep working; AMD failure → bug-report dialog (D-004) |
| budget exceeded | warn before load; refuse if the user does not confirm |
| gated repo, no token | `gated_denied` state + message pointing at the token field / `HF_token.txt` |
| image decode error | per-image error in `diag`, batch continues |
| invalid tag metadata (count mismatch) | model state `invalid` with the expected vs found count; not loadable |
| MCP request error | JSON error response (`code`, `message`); the server never dies |
| MCP bind conflict | refused in the panel before Apply (D-009) |
| cancellation | in-flight image completes, no partial result committed, `finished` still emitted |

## 13. Testing and verification

* **Unit tests** per module: `tests/test_*.py` (pure functions: preprocess pixels, layout, decoder counts, threshold resolution, MCut, promotion curve, categories/order, config round-trip, immunity, bind list, export schemas). Decoder/threshold/adapter tests use synthetic metadata files written into `tmp_path` (`tests/synth_metadata.py`), so the default run never needs `models/`; real-metadata checks skip when the model directory is absent. `scripts/capability_check.py` prints the 17-row capability matrix and compares it row by row with the handoff `docs/model_matrix.md` (read-only) plus the findings §2 batching column. `scripts/pipeline_check.py` replays the recorded `reports/outputs/<slug>.npy` probability matrices through `core.pipeline.run_pipeline` (neutral request, `apply_sigmoid=False`, metadata only — no weights) and checks the top-50 names + scores against the recorded `.json` for all 6 fixtures of every model.
* **Fake providers** for devices (D-025) and for backends (a deterministic fake backend returns a known probability matrix). The engine and worker tests (`tests/test_engine.py`, `tests/test_worker.py`) drive `InferenceEngine` / `TaggerWorker` with `tests/engine_helpers.py::FakeFactory` — hand-made `AdapterBundle`s (deterministic fake backend, tiny `BaseTagDecoder` vocabulary, 4x4 preprocessor, NCHW `[0,255]` layout, optional fake embedding) injected as `bundle_factory` — so they never load weights and never import torch/onnxruntime; the worker tests run a `QCoreApplication` + `QEventLoop` (queued signals).
* **Weight-loading tests** are opt-in: `@pytest.mark.weights` tests skip unless `BDT_WEIGHT_TESTS=1` (and skip per test when `models/<slug>/` is not ready), so the default `pytest` run never loads weights. The live `scripts/load_check.py --all` runs one subprocess per model (RLIMIT_CPU isolation).
* **Regression baseline** (D-024): `tests/test_parity.py` runs the 6 handoff fixtures through the app pipeline for every model whose weights are present and compares against `reports/outputs/<slug>.json` + `.npy` — top-50 set identical, `max |Δp| ≤ 1e-4`.
* **End-to-end**: batch run on the fixtures → captions / embeddings / raw files validate against the schemas; an MCP request returns the same `tags_csv` as the batch caption; a config save/load round-trip.
* **Offscreen Qt**: `QT_QPA_PLATFORM=offscreen` for every GUI test.

## 14. Implementation status

Subplans 01–10 (skeleton, model facts registry, model library inspection, model downloads, preprocessing/layout/backends, decoders/thresholds/embeddings/adapters, decision pipeline, hardware layer, engine and worker, configuration persistence) are implemented; the rest of the table is TODO. When a subplan lands, its rows here and its `Status:` line change in the same session.

| area | module | subplan | state |
|---|---|---|---|
| skeleton, entry point, logging | `app.py`, `paths.py`, `logsetup.py` | 01 | DONE |
| model facts registry | `core/model_specs.py`, `core/registry.py`, `core/categories.py` | 02 | DONE |
| model library inspection | `core/model_store.py` | 03 | DONE |
| downloads | `core/download.py`, `scripts/download_models.py` | 04 | DONE |
| preprocessing, layout, backends | `core/interfaces.py`, `core/preprocess.py`, `core/layout.py`, `core/backends/`, `scripts/load_check.py` | 05 | DONE |
| decoders, thresholds, embeddings, adapters | `core/decoders.py`, `core/thresholds.py`, `core/embeddings.py`, `core/adapters.py`, `scripts/capability_check.py` | 06 | DONE |
| decision pipeline | `core/pipeline.py`, `scripts/pipeline_check.py` | 07 | DONE |
| devices, placement, budgets | `core/devices.py`, `scripts/device_check.py` | 08 | DONE |
| engine, worker | `core/engine.py`, `core/worker.py` | 09 | DONE |
| config | `core/config.py` | 10 | DONE |
| exports | `core/exports.py` | 11 | TODO |
| MCP server | `mcp/server.py`, `mcp/protocol.py` | 12 | TODO |
| GUI shell, dataset tree | `gui/main_window.py`, `gui/dataset_model.py`, `gui/preview.py` | 13 | TODO |
| GUI tag view, undo | `gui/tag_model.py` | 14 | TODO |
| GUI panels | `gui/panels/`, `gui/controller.py` | 15 | TODO |
| verification, packaging | `tests/test_parity.py`, packaging | 16 | TODO |
