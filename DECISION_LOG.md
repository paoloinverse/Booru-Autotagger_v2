# DECISION_LOG.md — Booru Dataset Tagger

Append-only ADR log. One entry per non-obvious decision: **what** was decided, **why**, what else was considered, what follows from it.

- IDs are sequential (`D-001` …) and never reused. **Never delete a superseded entry** — set its status to `superseded by D-0NN` and add the new one.
- Status values: `accepted` · `proposed` (decided in the plan, **awaiting the user's review**) · `superseded`. The five `proposed` entries (D-016, D-017, D-018, D-020, D-028) were **approved by the user on 2026-12-26** and are now `accepted`; D-030 was confirmed as written; D-031 (raised during subplan 03) was **approved by the user on 2026-12-26** and is now `accepted`; D-032 (raised during subplan 04, the cache layout with `local_dir` and the HTTP default transport) was **approved by the user on 2026-12-26** and is now `accepted`; D-033 (raised during subplan 07, the merged-tag category rule) was **approved by the user on 2026-12-27** and is now `accepted`; D-034 (raised during subplan 08, the `either` placement list shape) was **approved by the user on 2026-12-27** and is now `accepted`.
- `D-001 … D-010` are the ten design decisions confirmed at the end of phase 1 and carried in `SPEC.md` Appendix B. `D-011 …` are the decisions taken while turning the specification into the build plan.
- A change to `SPEC.md` must come with an entry here (rule set by D-011).

| id | date | title | status |
|---|---|---|---|
| D-001 | 2026-12-24 | Positive-list scope: global lists + per-node immunity | accepted |
| D-002 | 2026-12-24 | Promotion vs negative list: the promoted tag wins | accepted |
| D-003 | 2026-12-24 | Promotion curve: knee 0.9, asymptote 1.0 | accepted |
| D-004 | 2026-12-24 | AMD support behind an experimental flag | accepted |
| D-005 | 2026-12-24 | Calibrated thresholds per model × per category | accepted |
| D-006 | 2026-12-24 | Raw score export container: `.npz` | accepted |
| D-007 | 2026-12-24 | Undo granularity: pin the edited tag only | accepted |
| D-008 | 2026-12-24 | Batch size configurable, measured on 17/17 | accepted |
| D-009 | 2026-12-24 | MCP bind addresses and ports | accepted |
| D-010 | 2026-12-24 | MCP authentication: none, by design | accepted |
| D-011 | 2026-12-25 | `SPEC.md` promoted from the proposal; living-spec rule | accepted |
| D-012 | 2026-12-25 | `PLAN.md` is the single master plan; `plan/` holds subplans only | accepted |
| D-013 | 2026-12-25 | Package layout, name and entry point | accepted |
| D-014 | 2026-12-25 | Runtime dependency policy (PIL+numpy preprocessing, stdlib CSV) | accepted |
| D-015 | 2026-12-25 | Model facts are bundled as a copy of the handoff spec cards | accepted |
| D-016 | 2026-12-25 | Canonical category bins and the output hierarchy order | accepted |
| D-017 | 2026-12-25 | Ensemble × per-model threshold rule | accepted |
| D-018 | 2026-12-25 | MCP transport framing (JSON-RPC 2.0 vs plain JSON) | accepted |
| D-019 | 2026-12-25 | Embedding extraction strategy per model | accepted |
| D-020 | 2026-12-25 | Raw score export file naming and keys | accepted |
| D-021 | 2026-12-25 | Configuration document: version field, default location, validation | accepted |
| D-022 | 2026-12-25 | HF token handling: session-only GUI field, env, file | accepted |
| D-023 | 2026-12-25 | Downloads via `huggingface_hub.snapshot_download(local_dir=…)` | accepted |
| D-024 | 2026-12-25 | Regression baseline and parity tolerance | accepted |
| D-025 | 2026-12-25 | GPU paths are built behind the device abstraction and marked untested here | accepted |
| D-026 | 2026-12-25 | Packaging: pip-installable wheel + console script, no installer | accepted |
| D-027 | 2026-12-25 | One lock per device shared by the GUI worker and the MCP server | accepted |
| D-028 | 2026-12-25 | What an `unknown` model folder becomes (custom model) | accepted |
| D-029 | 2026-12-25 | cl-tagger-v2 calibration table: parsed, not applied | accepted |
| D-030 | 2026-12-25 | Threshold precedence order (per-tag layer above the user category value) | accepted |
| D-031 | 2026-12-26 | ashen family signature (omitted from the SPEC §1.2 signature list) | accepted |
| D-032 | 2026-12-26 | Download cache layout with `local_dir`; HTTP is the default transport (xet opt-in) | accepted |
| D-033 | 2026-12-26 | Merged tag category and spelling when model vocabularies disagree | accepted |
| D-034 | 2026-12-27 | Placement list shape for `either` models (20–30 CPU-s/img) | accepted |

---

## D-001 — Positive-list scope: global lists + per-node immunity

- **Date:** 2026-12-24 · **Status:** accepted
- **Context:** The positive list could have been per file/folder like a per-image rule set. Phase-1 open point #1.
- **Decision:** The lists stay **global**. Per-file/per-folder exemption is two checkboxes per node — *immune to the negative list* and *immune to the positive list* — inherited downwards (nearest ancestor-or-self), no per-node lists.
- **Alternatives considered:** per-node lists (rejected: no single place to edit a tag rule, config explodes); one combined immunity checkbox (rejected: the two lists must be switchable independently).
- **Consequences:** config stores `{"relative_path": {"immune_negatives": bool, "immune_positives": bool}}`, relative to the dataset root, only for nodes that differ from the inherited default; the negative `.txt` and `positives` stay global.
- **Source:** `SPEC.md` Appendix B #1 · §1.1 *Per-Node List Immunity* · §1.2 *List immunity*. Affects `plan/07`, `plan/10`, `plan/13`.

## D-002 — Promotion vs negative list: the promoted tag wins

- **Date:** 2026-12-24 · **Status:** accepted
- **Context:** A tag could be both promoted and matched by a negative substring. Phase-1 open point #2.
- **Decision:** The promoted tag wins. The conflicting entry is removed from the negative list automatically, announced in the status bar and undoable in the list editor.
- **Alternatives considered:** negative wins (rejected: the user explicitly promoted the tag); keep both and warn only (rejected: the two lists would contradict each other).
- **Consequences:** the positive-entry add path must check the negative list and remove matches; the removal is an undoable command on the list editor.
- **Source:** Appendix B #2 · §1.2 *Positive tag promotion*. Affects `plan/07`, `plan/15`.

## D-003 — Promotion curve: knee 0.9, asymptote 1.0

- **Date:** 2026-12-24 · **Status:** accepted
- **Context:** The coefficient multiplies a probability and could push it past 1.0. Phase-1 open point #3.
- **Decision:** `s = p·(1+c)`; for `s > 0.9`, `promoted(s) = 0.9 + 0.1·(1 − e^(−(s−0.9)/0.1))`. Monotone, continuous with matching slope at 0.9, tends to 1.0 and never reaches it. `c = 1` doubles the score below the knee.
- **Alternatives considered:** hard clamp at 1.0 (rejected: many tags tie at 1.0, ranking collapses); logistic from 0 (rejected: changes the meaning of `c` below the knee).
- **Consequences:** the formula is a pure function (`promote(p, c)`) with unit tests at the knee and the asymptote.
- **Source:** Appendix B #3 · §1.2 *Positive tag promotion*. Affects `plan/07`.

## D-004 — AMD support behind an experimental flag

- **Date:** 2026-12-24 · **Status:** accepted
- **Context:** ROCm / DirectML cannot be validated — no AMD hardware was available. Phase-1 open point #4.
- **Decision:** AMD devices are routed through the same device interface but offered only when `experimental_amd` is on (off by default); they are labelled *experimental*; a load failure raises a dialog asking for a bug report instead of falling back silently.
- **Alternatives considered:** not offering AMD at all (rejected: the interface costs little); silent CPU fallback (rejected: hides the failure).
- **Consequences:** `experimental_amd` in the config's `hardware` block; the device list hides AMD entries while the flag is off; the failure dialog is a named hook the tests can trigger.
- **Source:** Appendix B #4 · §1.2 *Devices, placement and batching*. Affects `plan/08`, `plan/15`.

## D-005 — Calibrated thresholds per model × per category

- **Date:** 2026-12-24 · **Status:** accepted
- **Context:** Thresholds come from five different kinds of artifact (or none), so one global cutoff is wrong for 5 models. Phase-1 open point #5.
- **Decision:** One threshold per model and, inside it, one per tag category (a master control sets all at once). Defaults from the model's own artifacts, in the granularity that matches: per-category artifact → fills the controls; else one operating point → same value for every category; per-tag `best_threshold` → optional per-tag layer (on by default when the model has no per-category artifact); the user value always overrides; otherwise the value acts in post-processing on the sigmoid probability.
- **Alternatives considered:** one global threshold (rejected: wrong for animetimm, pixai, camie, danbooru, cl-tagger-v2); per-tag only (rejected: 10.8k–108k controls).
- **Consequences:** threshold resolution is one function with an explicit precedence chain; MCut overrides the comparison per image and restores the values when switched off.
- **Source:** Appendix B #5 · §1.2 *Decoding, thresholds and MCut*. Affects `plan/06`, `plan/07`, `plan/15`.

## D-006 — Raw score export container: `.npz`

- **Date:** 2026-12-24 · **Status:** accepted
- **Context:** 10,861–108,139 floats per model per image is ~1 MB of text. Phase-1 open point #6.
- **Decision:** `.npz` by default (float16 + the tag-name array); JSON available but off by default; the raw export itself is off by default.
- **Alternatives considered:** JSON only (rejected: size); CSV (rejected: same).
- **Consequences:** the export module writes one file per image; the container choice is a config field.
- **Source:** Appendix B #6 · §1.2 *Exports*. Affects `plan/11`.

## D-007 — Undo granularity: pin the edited tag only

- **Date:** 2026-12-24 · **Status:** accepted
- **Context:** A manual edit blocks the dynamic refresh — for the whole list or for the tag? Phase-1 open point #7.
- **Decision:** Only the edited tag is pinned. Tags are **elements** of the list (tag · score · source model · origin), the comma-separated text is a view over them; a text commit is parsed and diffed into per-tag commands; reordering/whitespace creates no command; undoing the last applied command of a tag releases the pin.
- **Alternatives considered:** pin the whole image (rejected: one typo would freeze the image); substring-based edit tracking (rejected: edits must attach to a tag element wherever it sits in the text).
- **Consequences:** `QUndoStack` per image, one `QUndoCommand` per tag edit, an element model behind the table and the text box.
- **Source:** Appendix B #7 · §1.2 *GUI*. Affects `plan/14`.

## D-008 — Batch size configurable, measured on 17/17

- **Date:** 2026-12-24 · **Status:** accepted
- **Context:** Batching is a property of the backend; the two giant animetimm models were verified post-hoc. Phase-1 open point #8.
- **Decision:** Batch size is user-configurable per model, default 1, clamped to the RAM/VRAM budget. Batching is supported on all 17 (ONNX 0.0 diff except cl-tagger-v2 1.9e-6; torch 5.7e-6–1.8e-5).
- **Alternatives considered:** fixed batch 1 (rejected: throughput); global batch size (rejected: batching is per backend/model).
- **Consequences:** `batch_size` per model in the config's `hardware` block; the budget check multiplies the activation share.
- **Source:** Appendix B #8 · §1.2 *Devices, placement and batching*. Affects `plan/08`.

## D-009 — MCP bind addresses and ports

- **Date:** 2026-12-24 · **Status:** accepted
- **Context:** The MCP endpoint has to be reachable from loopback, a LAN interface or everything, each on its own port.
- **Decision:** A list of entries `{address, port, enabled}`; candidates = localhost (`127.0.0.1`, `::1`), the localnet address of every physical interface (name, IPv4, IPv6, up/down), wildcards `0.0.0.0` / `::`. Default loopback only, one shared port (e.g. 8765). `0.0.0.0` / `::` together with a specific address of the same family on the same port is refused. Entries are matched by interface name; **Apply** rebinds the listener without reloading models.
- **Alternatives considered:** a single host/port pair (rejected: no per-interface control).
- **Consequences:** the MCP panel edits the list; the config stores it; the server binds each enabled entry.
- **Source:** Appendix B #9 · §1.2 *MCP HTTP server → Bind addresses and ports*. Affects `plan/12`, `plan/15`.

## D-010 — MCP authentication: none, by design

- **Date:** 2026-12-24 · **Status:** accepted
- **Context:** The endpoint exposes an inference service on the machine.
- **Decision:** No authentication of any kind (no OAuth/OAuth2). Binding beyond loopback marks the entry *exposed* and the GUI warns; limiting exposure to trusted internal networks and clients is the operator's responsibility.
- **Alternatives considered:** bearer token (rejected: not asked for, adds a secret to manage); OAuth (rejected).
- **Consequences:** no auth code paths; the warning is part of the bind-list UI; the docs state the caveat.
- **Source:** Appendix B #10 · §1.1 *MCP HTTP Server Mode* · §1.2 *Bind addresses and ports*. Affects `plan/12`, `plan/15`.

## D-011 — `SPEC.md` promoted from the proposal; living-spec rule

- **Date:** 2026-12-25 · **Status:** accepted
- **Context:** Phase 1 produced `classifier_specifications_proposal.md` (33.1 KB / 264 lines) as the merged specification. Phase 2 needs one stable name and a rule for changing it.
- **Decision:** The proposal is promoted verbatim to `SPEC.md` (a status block was added at the top); the original is archived at `old/classifier_specifications_proposal.md`. From now on `SPEC.md` is the living specification and changes only together with a `DECISION_LOG.md` entry. Model-specific facts stay in `booru_taggers_abstraction_layer_handoff/` — linked, not copied.
- **Alternatives considered:** keeping the proposal's name (rejected: phase-2 document set names it SPEC.md); editing the spec during planning (rejected: this chat writes the plan, not behaviour changes).
- **Consequences:** the only content change is the 3-line status block; the body is byte-identical to the proposal.
- **Source:** phase-2 prompt · `SPEC.md` header. Affects all subplans.

## D-012 — `PLAN.md` is the single master plan; `plan/` holds subplans only

- **Date:** 2026-12-25 · **Status:** accepted
- **Context:** The phase-1 handoff used `plan/00_master_plan.md`; a second master file would drift from `PLAN.md`.
- **Decision:** `PLAN.md` in the workspace root is the only master (status table, master checklist, coverage matrix). `plan/NN_<name>.md` holds one work package per subplan and nothing else — no `00_master_plan.md`.
- **Alternatives considered:** repeating the phase-1 `00_master_plan.md` pattern (rejected: two masters).
- **Consequences:** a subplan is `DONE` only when every box in its own `## Checklist` is ticked and the evidence is linked; `PLAN.md` mirrors that state.
- **Source:** phase-2 prompt *The checklist rule*. Affects `PLAN.md`, `plan/*`.

## D-013 — Package layout, name and entry point

- **Date:** 2026-12-25 · **Status:** accepted
- **Context:** The build needs a home for the code, a name, and a way to start the app.
- **Decision:** A `src/`-layout Python package `booru_dataset_tagger` (distribution `booru-dataset-tagger`), subpackages `core/` (abstraction layer, engine, config, exports), `mcp/` (server), `gui/` (Qt), `data/` (bundled model facts); console script `booru-tagger` and `python -m booru_dataset_tagger`; tests in `tests/`; maintenance scripts in `scripts/`.
- **Alternatives considered:** flat module at the root (rejected: no package data, no entry point); a `bdt/` short name (rejected: less discoverable).
- **Consequences:** every module path in `DESIGN.md` and in the subplans is relative to `src/booru_dataset_tagger/`.
- **Source:** phase-2 prompt #1 *skeleton*. Affects `plan/01`.

## D-014 — Runtime dependency policy (PIL+numpy preprocessing, stdlib CSV)

- **Date:** 2026-12-25 · **Status:** accepted
- **Context:** The handoff proved `dghs-imgutils` droppable (PIL+numpy re-implementation, `scripts/preprocess_lib.py`); the legacy procedure mentioned OpenCV; `pandas` was used only to read `selected_tags.csv`.
- **Decision:** Runtime deps: PySide6, onnxruntime (CPU wheel), torch, timm, transformers, safetensors, huggingface_hub, pillow, numpy, psutil. Preprocessing is PIL+numpy only (no OpenCV, no imgutils); tag CSVs are read with the stdlib `csv` module (no pandas at runtime). Torch/timm/transformers stay because Group A and C need them.
- **Alternatives considered:** OpenCV (rejected: not needed, the handoff recipes are PIL); pandas (rejected: one CSV reader).
- **Consequences:** the seven recipes are ported from `scripts/preprocess_lib.py`; the environment installs exactly two new packages (`PySide6`, `onnxruntime`).
- **Source:** handoff `README.md` *Key findings*; `docs/abstraction_layer_findings.md` §1. Affects `plan/01`, `plan/05`.

## D-015 — Model facts are bundled as a copy of the handoff spec cards

- **Date:** 2026-12-25 · **Status:** accepted
- **Context:** The app needs the 17 measured spec cards at runtime (preprocessing, n_classes, rating indices, thresholds, embedding dim). The handoff is read-only evidence and its docs are generated.
- **Decision:** `scripts/sync_model_specs.py` copies the 17 `reports/specs/*.json` cards plus `models.yaml`, `reports/cpu_profile.json`, `reports/download_manifest.json`, `reports/batching_check.json` into `src/booru_dataset_tagger/data/` and writes `INDEX.json` with a sha256 per file. The app reads only its own copy. A test asserts the copy is byte-identical to the handoff and never writes to `booru_taggers_abstraction_layer_handoff/`.
- **Alternatives considered:** reading the handoff directory at runtime (rejected: it is evidence, may move, and would couple the app to a docs package); hand-transcribing the facts (rejected: transcription errors, no provenance).
- **Consequences:** one generator script, one drift test; the handoff stays untouched (`make_reports.py --check` remains valid).
- **Source:** handoff `README.md` *Data formats*; phase-2 prompt *Reality checks*. Affects `plan/02`.

## D-016 — Canonical category bins and the output hierarchy order

- **Date:** 2026-12-25 · **Status:** accepted (approved by the user 2026-12-26; was open question Q-04)
- **Context:** The 17 models name their categories differently and with different sets (WD v3 / animetimm: general, character, rating; camie: year, rating, general, character, copyright, artist, meta; cl-tagger: Rating, General, Meta, Character, Copyright, Artist, Model, Quality; pixai: general, character, copyright, style, meta, rating; danbooru: general only). SPEC §1.1 names 7 UI categories (*General Attributes, Quality, Characters, Copyright/Series, Content Ratings, Meta, Model Specs*) and says extra categories are pulled per model; SPEC §1.2 fixes the order as *General → Quality → Characters → Others* but does not name the order of the remaining four.
- **Decision:** map every model label to a canonical id — `general`, `quality`, `character`, `copyright`, `rating`, `meta`, `model` — and keep `artist`, `year`, `style` as extra categories pulled per model. Output order: General Attributes → Quality → Characters → Copyright/Series → Content Ratings → Meta → Model Specs → extras (alphabetical). Per-model category thresholds are keyed by the canonical id.
- **Alternatives considered:** keeping per-model labels in the UI (rejected: the toggle list would change with the loaded model and the 7 named categories would not exist); one flat category list (rejected: the hierarchy is a spec requirement).
- **Consequences:** `core/categories.py` owns the mapping; an unknown label is an error, not a silent drop; the threshold panel shows the canonical ids.
- **Source:** `SPEC.md` §1.1 *Category Filtering* · §1.2 *Decoding, thresholds and MCut*; spec cards `tags.categories`. Affects `plan/02`, `plan/07`, `plan/15`.

## D-017 — Ensemble × per-model threshold rule

- **Date:** 2026-12-25 · **Status:** accepted (approved by the user 2026-12-26; was open question Q-01)
- **Context:** SPEC §1.2 fixes the ensemble average (arithmetic mean per tag across active sessions) and the promotion point (*after the ensemble average, before the threshold comparison*), but thresholds are per model × per category. With two models loaded it is not stated which threshold compares against the averaged score.
- **Decision:** each model applies **its own** resolved threshold to **its own** probability; a tag is emitted when at least one active model clears its own threshold; the reported score is the arithmetic mean over the active models whose vocabulary contains the tag. MCut, when on, replaces the comparison with the dynamic cutoff computed on the (un-promoted) ensemble scores. Single-model runs are the same rule with one model.
- **Alternatives considered:** (a) average the per-model thresholds and compare the mean score against it (rejected: an average of calibrated cutoffs is calibrated to nothing); (b) compare the mean score against the lowest/highest per-model threshold (rejected: arbitrary); (c) mean over all active models including absent tags as 0 (rejected: penalises tags a model simply does not know — vocabularies differ 10,861–108,139).
- **Consequences:** the ensemble merge keeps, per tag, the list of contributing models; the result row carries the source models; tests cover one-model and two-model cases.
- **Source:** `SPEC.md` §1.2 *Decoding, thresholds and MCut* · *Positive tag promotion* · *Devices … Scheduling* ("the ensemble merge is order-independent"). Affects `plan/07`, `plan/09`.

## D-018 — MCP transport framing (JSON-RPC 2.0 vs plain JSON)

- **Date:** 2026-12-25 · **Status:** accepted (approved by the user 2026-12-26; was open question Q-03)
- **Context:** SPEC §1.2 *MCP HTTP server* gives a plain JSON request body (`image`, `return`, `positives`, `negatives`, `threshold`, `models`) and a plain JSON response (`tags_csv`, `tags`, `embeddings`, `raw`). The Model Context Protocol itself is JSON-RPC 2.0 (`initialize` / `tools/list` / `tools/call`, Streamable HTTP). The spec does not say which framing is meant.
- **Decision:** speak MCP Streamable HTTP — JSON-RPC 2.0 with one tool (`tag_image`) whose arguments are exactly the spec's request object and whose result is the spec's response object — and keep the same handler reachable as a plain `POST /tag` with the bare request body for simple clients. Both use the same request/response schema and the same engine call.
- **Alternatives considered:** plain JSON POST only (rejected: an MCP client would not be able to use it); JSON-RPC only (rejected: the spec's example bodies would need wrapping).
- **Consequences:** `mcp/protocol.py` owns the schema and the framing; the HTTP layer is stdlib `http.server.ThreadingHTTPServer`; a conformance test drives `initialize` + `tools/list` + `tools/call`.
- **Source:** `SPEC.md` §1.2 *MCP HTTP server → Request / Response*. Affects `plan/12`.

## D-019 — Embedding extraction strategy per model

- **Date:** 2026-12-25 · **Status:** accepted
- **Context:** 13/17 models expose embeddings, but the 5 WD v3 models expose them only through the torch weights while their measured primary runtime is ONNX; 3 animetimm ONNX graphs also output an `embedding` tensor; 4 Group B ONNX-only models expose none.
- **Decision:** use the cheapest available path per model — timm `pre_logits` (6 animetimm, ashen), the ONNX `embedding` output when the ONNX session is the active backend for those 3 animetimm models, the torch `model.safetensors` loaded lazily **only when** embeddings are requested for a WD v3 model, and the forward hook on `model.head` input for pixai. The 4 ONNX-only Group B models report *no embeddings* (not an error).
- **Alternatives considered:** always loading torch for WD v3 (rejected: 1.6–2.2× slower inference for no gain); skipping WD v3 embeddings (rejected: 5/17 models would lose a feature).
- **Consequences:** `EmbeddingCapability` is optional per model; the export ticks only models that have one; the WD v3 torch model is loaded on demand and released after the export.
- **Source:** handoff `docs/abstraction_layer_findings.md` §2–§3; `SPEC.md` §1.2 *Exports*. Affects `plan/06`, `plan/11`.

## D-020 — Raw score export file naming and keys

- **Date:** 2026-12-25 · **Status:** accepted (approved by the user 2026-12-26; was open question Q-05)
- **Context:** SPEC §1.2 *Exports* fixes the content (`{"model", "n_classes", "scores"}` per model per image, `.npz` float16 + tag names) but not the file name or the npz keys.
- **Decision:** one file per image, `<image_stem>.raw.npz`, in the export folder; keys `scores_<slug>` (float16 `[n_classes]`) and `tags_<slug>` (unicode `[n_classes]`), one pair per model in the run; a JSON variant `<image_stem>.raw.json` with the spec's object shape when the container is set to JSON.
- **Alternatives considered:** one file per image per model (rejected: 17 files per image); one array with a model index (rejected: mixed vocabularies).
- **Consequences:** the reader (verification) can round-trip; the tag-name array makes a file self-describing.
- **Source:** `SPEC.md` §1.2 *Exports → Raw scores*. Affects `plan/11`.

## D-021 — Configuration document: version field, default location, validation

- **Date:** 2026-12-25 · **Status:** accepted
- **Context:** SPEC §1.2 *Configuration persistence* fixes the content of the one versioned `.json` but not its version field, file name or location.
- **Decision:** one JSON object with `"config_version": 1` at the top; the load path is the file the user opened (default: the Qt app-config directory, `config.json`); the last-used path is remembered in `QSettings`. On load: unknown `config_version` is an error; missing fields take defaults; a device entry that does not exist on this machine (e.g. `cuda:1`) is reported in the UI and kept in the file but marked unavailable, never silently dropped. Saving writes the current schema only.
- **Alternatives considered:** a per-field `version` (rejected: one document, one version); auto-migration without asking (rejected: silent edits to the user's file).
- **Consequences:** `core/config.py` owns the schema, the defaults and the validation report; a round-trip test guards it.
- **Source:** `SPEC.md` §1.2 *Configuration persistence*; §1.1 *Complete Configuration Persistence*. Affects `plan/10`.

## D-022 — HF token handling: session-only GUI field, env, file

- **Date:** 2026-12-25 · **Status:** accepted
- **Context:** 7 of the 17 repos are gated (`gated: auto`); SPEC §1.2 says the token is GUI-configurable or read from `HF_token.txt` / `HF_TOKEN` and never logged.
- **Decision:** resolution order — (1) the token typed into the model panel (kept in memory for the session only, **never written to the config file**), (2) the `HF_TOKEN` environment variable, (3) `HF_token.txt` (workspace root or next to the config file). The token is registered with the log redaction filter and never appears in logs, config, or error dialogs.
- **Alternatives considered:** persisting the GUI token in the config (rejected: the config is a shareable `.json`); keyring (rejected: extra dependency).
- **Consequences:** `core/download.py` owns the resolution; tests assert the token never reaches the log or the saved config.
- **Source:** `SPEC.md` §1.2 *Models: fetching…*; phase-2 prompt *Reality checks*. Affects `plan/04`.

## D-023 — Downloads via `huggingface_hub.snapshot_download(local_dir=…)`

- **Date:** 2026-12-25 · **Status:** accepted
- **Context:** The handoff downloaded with the `hf download` CLI (`download_models.py`). The app needs progress and cancel in its own thread.
- **Decision:** use `huggingface_hub.snapshot_download(repo_id, local_dir=<store>/<slug>, allow_patterns=…)` in a worker thread (resumable, returns the local dir), with the cache under `<store>/.hf_cache`; verify per file against the bundled `download_manifest.json` (sizes), producing the same status model as the handoff (`ok` / `incomplete` / `error`, with `missing`, `size_mismatches`, `extra`).
- **Alternatives considered:** shelling out to `hf download` (rejected: no in-process progress/cancel); manual `requests` (rejected: re-implementing resumption).
- **Consequences:** the downloader is testable with a local fake repo; `HF_HOME` is not read from the user's environment — the cache dir is derived from the model storage directory.
- **Source:** handoff `README.md` *Re-downloading models*; `reports/download_manifest.json`; `SPEC.md` §1.2 *Models: fetching…*. Affects `plan/04`.

## D-024 — Regression baseline and parity tolerance

- **Date:** 2026-12-25 · **Status:** accepted
- **Context:** The handoff recorded outputs (`reports/outputs/<slug>.json` + `.npy`, 6 fixtures) are the regression baseline for a correct reimplementation.
- **Decision:** for each model with weights present: the top-50 tag **set** must be identical to the recorded `top50`, and `max |Δp|` over the `[6, n_classes]` matrix must be ≤ 1e-4. A model that misses the tolerance is a failure with its own named test; a documented, justified exception (e.g. a float32 rounding difference on a specific model) goes into `LEARNINGS.md` and the tolerance table in `DESIGN.md`, not into a relaxed global threshold.
- **Alternatives considered:** exact float equality (rejected: different runtimes/thread counts round differently); top-10 overlap only (rejected: too weak to catch a preprocessing regression).
- **Consequences:** `tests/test_parity.py` is the acceptance gate for the abstraction layer; the numbers are the handoff's own measurements (batch diff up to 1.8e-5).
- **Source:** handoff `README.md` *Data formats*; `reports/outputs/`. Affects `plan/16`.

## D-025 — GPU paths are built behind the device abstraction and marked untested here

- **Date:** 2026-12-25 · **Status:** accepted
- **Context:** The sandbox has no GPU (`torch.cuda.is_available() == False`), so CUDA/TensorRT/ROCm/DirectML code paths cannot be executed here.
- **Decision:** device enumeration, provider selection, placement and budgets are written against an injectable device-provider interface; unit tests drive it with fake provider lists (CUDA present, ROCm present, CPU only). Every GPU-dependent checklist item is marked **untested here** and verified by those fakes; the real-hardware check is a documented manual step for a GPU machine, not an acceptance item in this sandbox.
- **Alternatives considered:** leaving the GPU code out (rejected: the spec requires GPU selection); pretending it is tested (rejected).
- **Consequences:** `core/devices.py` takes a `DeviceProbe` object; `DESIGN.md` marks the untested paths; `LEARNINGS.md` records that GPU timings were never measured (CPU cost is the size proxy).
- **Source:** phase-2 prompt *Reality checks*; handoff `docs/environment.md`. Affects `plan/08`, `plan/15`, `plan/16`.

## D-026 — Packaging: pip-installable wheel + console script, no installer

- **Date:** 2026-12-25 · **Status:** accepted
- **Context:** The build plan has to say what "packaging" means for this desktop app.
- **Decision:** the deliverable is a pip-installable distribution (`pip install .` builds a wheel) with the `booru-tagger` console script and `python -m booru_dataset_tagger`; no OS installer, no PyInstaller bundle in the acceptance criteria. A PyInstaller spec is noted as a follow-up in `PLAN.md` (not a subplan).
- **Alternatives considered:** PyInstaller one-folder bundle (rejected for now: torch + transformers + 65 GB of weights do not bundle sensibly; the models are external anyway).
- **Consequences:** the verification subplan does a clean-venv install and a `--version` / offscreen start check.
- **Source:** phase-2 prompt #10 *packaging*. Affects `plan/16`.

## D-027 — One lock per device shared by the GUI worker and the MCP server

- **Date:** 2026-12-25 · **Status:** accepted
- **Context:** The GUI runs batch jobs on a `QThread` and the MCP server runs requests on its own threads; both can hit the same loaded model on the same device.
- **Decision:** the engine owns one `threading.Lock` per device; a model is pinned to a device at load time; every `predict_batch` holds the device lock for the duration of the call. Concurrent scheduling = one worker per device; serial = one queue. MCP requests queue behind the same locks (no second copy of the models).
- **Alternatives considered:** one engine per client (rejected: doubles the RAM — peak RSS up to 9.9 GB per model); a global lock (rejected: serialises independent GPUs).
- **Consequences:** results are order-independent (mean per tag), so scheduling never changes the output.
- **Source:** `SPEC.md` §1.2 *Devices … Scheduling* · *MCP HTTP server* · *Asynchronous batching*. Affects `plan/09`, `plan/12`.

## D-028 — What an `unknown` model folder becomes (custom model)

- **Date:** 2026-12-25 · **Status:** accepted (approved by the user 2026-12-26; was open question Q-02)
- **Context:** SPEC §1.1 promises *Built-In & Custom Model Support*, and §1.2 says an unknown folder that has a weights file is `unknown (offered as a custom model if it has a weights file)` — but nothing says what the app then does with it: an unknown architecture has no known preprocessing recipe, decoder or category map.
- **Decision:** a custom model is a folder that the user registers by choosing (a) a backend family (timm / onnxruntime / transformers trust_remote_code), (b) a preprocessing recipe (one of the measured ones, with editable target size / layout / channel order / scale / mean / std — the "explicit preprocessing controls"), (c) a tag metadata file and its column format, (d) rating indices and category map. It is stored under a `custom:<folder-name>` slug in the config, never edits the 17 built-in specs, and is marked *custom* in the model list.
- **Alternatives considered:** treating `unknown` as merely "listed, not loadable" (rejected: then "custom model support" would mean nothing); auto-guessing the family from file names (rejected: silent wrong preprocessing is exactly what the handoff warns about).
- **Consequences:** one dialog + a `CustomModelSpec`; the 17 built-ins are unaffected; if the user prefers the narrow reading, only the model-list row and the "custom" label survive (the subplan keeps the dialog behind a flag).
- **Source:** `SPEC.md` §1.1 *Built-In & Custom Model Support* · §1.2 *Smart inspection*. Affects `plan/03`, `plan/15`.

## D-029 — cl-tagger-v2 calibration table: parsed, not applied

- **Date:** 2026-12-25 · **Status:** accepted
- **Context:** cl-tagger-v2 ships `model_tag_metrics.npz` with per-tag `best_thr` **and** a `[108139, 100]` float16 calibration table (Jeffreys prior). SPEC only names the per-tag `best_threshold` layer, never calibration.
- **Decision:** the calibration table is parsed and kept on the decoder (so it is available), but the app does **not** apply it: scores stay raw sigmoid probabilities, and thresholds come from the spec's precedence (per-tag layer → category → user value). Applying calibration would change every reported score and break the recorded-output parity.
- **Alternatives considered:** applying calibration by default (rejected: not in the spec, and it would make the app's numbers differ from the handoff's recorded outputs).
- **Consequences:** `LEARNINGS.md` records the table's existence; a future decision can turn it on behind a flag.
- **Source:** spec card `cl-tagger-v2.json` `tags.thresholds`; `SPEC.md` §1.2 *Decoding, thresholds and MCut*. Affects `plan/06`.

## D-030 — Threshold precedence order (per-tag layer above the user category value)

- **Date:** 2026-12-25 · **Status:** accepted
- **Context:** SPEC §1.2 says the per-tag `best_threshold` layer, *when enabled, overrides the category value for the tags that have one*, and that *the user value for a model and category always overrides the default*. With both a user value and the per-tag layer on, the order matters.
- **Decision:** first match wins — (1) per-tag layer value, if the layer is enabled for that model and the tag has one; (2) the user value for (model, category); (3) the model's per-category artifact; (4) its single operating point; (5) 0.5. The panel shows the effective value per tag when the layer is on, so the override is visible, not silent.
- **Alternatives considered:** user value above the per-tag layer (rejected: contradicts *overrides the category value for the tags that have one*; turning the layer off is the documented way to make the category value win).
- **Consequences:** `thresholds.resolve()` is the single place that encodes the chain; a test covers all five levels.
- **Confirmed:** 2026-12-26 by the user — the `best_threshold` layer stays above a user-set category value; its effect on result quality will be judged during the user's own testing.
- **Source:** `SPEC.md` §1.2 *Decoding, thresholds and MCut*. Affects `plan/06`, `plan/07`, `plan/15`.

## D-031 — ashen family signature (omitted from the SPEC §1.2 signature list)

- **Date:** 2026-12-26 · **Status:** accepted (raised while implementing subplan 03; approved by the user 2026-12-26)
- **Context:** `SPEC.md` §1.2 *Smart inspection* lists seven family signatures, but its validation sentence lists eight `n_tags` values — `16,473 ashen` has no signature in the list. The ashen card's `files` block is `model.safetensors`, `config.json`, `export.json`, `selected_tags.csv` (no `preprocess.json`, no `model.onnx`), so none of the seven listed signatures matches an ashen folder: animetimm requires `preprocess.json`, WD v3 requires `model.onnx`. Without an eighth signature the `ashen-wd-eva02-2026-canary` folder cannot be recognised or validated, and the 17-model registry would only ever see 16 models.
- **Decision:** treat ashen as its own family signature `model.safetensors` + `selected_tags.csv` (expected `n_tags` 16,473), checked after animetimm and WD v3 so the overlaps resolve correctly (animetimm models that also ship `model.onnx` stay animetimm; WD v3 repos that also ship `model.safetensors` stay WD v3). The seven SPEC signatures are unchanged.
- **Alternatives considered:** folding ashen into WD v3 (rejected: ashen has no `model.onnx`, loads via timm/safetensors, and its 16,473 tags differ from WD v3's 10,861); leaving ashen unrecognised (rejected: the SPEC n_tags list explicitly names ashen and the registry contains the model).
- **Consequences:** `core/model_store.py` carries eight family entries (`FAMILIES` / `FAMILY_ORDER`); the plan's "7 family signatures" checklist is met by the seven SPEC signatures plus ashen.
- **Confirmed:** 2026-12-26 by the user — ashen's 8th family signature (`model.safetensors` + `selected_tags.csv`) is approved as written.
- **Source:** `SPEC.md` §1.2 *Models: fetching, storage, inspection*; spec card `ashen-wd-eva02-2026-canary.json` `files`; `plan/03_model_library.md`. Affects `plan/03`, `plan/15`.

## D-032 — Download cache layout with `local_dir`; HTTP is the default transport (xet opt-in) (amends D-023 wording)

- **Date:** 2026-12-26 · **Status:** accepted (raised while implementing subplan 04; approved by the user 2026-12-26)
- **Context:** D-023 says downloads use `snapshot_download(local_dir=…)` "with the cache under `<store>/.hf_cache`". huggingface_hub 1.33.0 does not work that way with `local_dir`: its docstring says `cache_dir` is not used, the repo is replicated into `local_dir`, and the per-file metadata and `*.incomplete` files live in `<local_dir>/.cache/huggingface/` (`download/`, `trees/`). The code still writes `<cache_dir>/models--<org>--<repo>/refs/<revision>` (a branch ref) even with `local_dir`, and the xet chunk cache defaults to `$HF_HOME/xet`. This sandbox sets `HF_HOME=<workspace>/.cache/huggingface` (265 GB of unrelated models), and huggingface_hub also writes `$HF_HOME/.agent_harnesses.json` on the first request (AI-agent detection in `build_hf_headers`). Without explicit redirection a download writes into `<workspace>/.cache/`.
- **Decision:** the cache is derived from the model storage directory exactly as D-023 says — `cache_dir=<store>/.hf_cache` (which receives the `refs/` file) and `HF_XET_CACHE=<store>/.hf_cache/xet` (the xet cache root; `HF_XET_CHUNK_CACHE_SIZE_BYTES` defaults to 0, so no chunk data is kept). `download_environment()` also disables telemetry (`huggingface_hub.constants.HF_HUB_DISABLE_TELEMETRY`) and points `constants.AGENT_HARNESSES_PATH` at `<store>/.hf_cache/.agent_harnesses.json`, restoring both after the call. **The transport is HTTP by default:** `download_environment()` patches `constants.HF_HUB_DISABLE_XET` to True (and sets `HF_HUB_DISABLE_XET=1` in the environment) for the duration of a download; the xet transport stays supported behind `download_model(..., use_xet=True)` / the CLI `--xet` flag. huggingface_hub's own local-dir metadata stays in `<store>/<slug>/.cache/huggingface/` — inside the model folder, ignored by `ModelStore` and by verification (the handoff's `scan_local` skips `.cache/`). The app's manifest is `<store>/download_manifest.json` (atomic replace, outside the handoff).
- **Alternatives considered:** copying files out of a real HF cache (rejected: doubles the 65 GB and breaks D-023's `local_dir` decision); setting `HF_HOME` per download (rejected: `constants.HF_HUB_CACHE` is computed at import time and other libraries read `HF_HOME`); leaving `HF_XET_CACHE` alone (rejected: it would write the xet cache and logs into `<workspace>/.cache/`).
- **Consequences:** `core/download.py` owns `download_environment()`; a unit test asserts the cache/xet/agent paths are redirected and restored and that a simulated `HF_HOME` tree stays untouched; `DESIGN.md` §7.2 documents the actual layout. Resumption is per file: completed files are skipped via the local-dir metadata (commit hash/etag); the interrupted file itself restarts in 1.33.0 (unique temp name per run, no cross-run Range resume for local-dir HTTP downloads).
- **Source:** `huggingface_hub` 1.33.0 `_snapshot_download.py` / `file_download.py` / `_local_folder.py` / `constants.py`; `plan/04_model_downloads.md`; `DESIGN.md` §7.2. Affects `plan/04`, `plan/15`.
- **Confirmed:** 2026-12-26 by the user — approved as written, with the premise that xet has never worked for them (any app, environment or machine; cause not investigated), so HTTP is and stays the default download preference; xet remains supported as an opt-in (`use_xet=True` / `--xet`).

## D-033 — Merged tag category and spelling when model vocabularies disagree

- **Date:** 2026-12-26 · **Status:** accepted (raised while implementing subplan 07; approved by the user 2026-12-27)
- **Context:** D-017 fixes the ensemble score (the arithmetic mean over the active models whose vocabulary contains the tag) and the per-model threshold rule, but not which model's **category** a merged `TagResult` carries. The 17 vocabularies disagree for 4,470 shared tag names: `asian` is `general` in animetimm/WD v3/camie and `meta` in cl-tagger/cl-tagger-v2; `chocobo` is `general` in 12 models and `character` in the 5 WD v3 models; `doctor_(arknights)` is `character` in 14 models and `general` in cl-tagger. `rating:s` exists only in pixai. The docs do not say which model's category wins.
- **Decision:** the category — and the vocabulary spelling — of the first active model in **ascending slug order** whose vocabulary contains the tag. `TagResult.sources` lists the contributing slugs in the same ascending order. The rule is a pure function of the set of active models: shuffling `per_model` (or running models concurrently vs serially) can never change a row, as D-017 requires for the mean.
- **Alternatives considered:** the order of `per_model` / the request's active-model list (rejected: dict insertion order could follow completion order under concurrent scheduling, so the category would change with the schedule; a request's model list is not defined as a priority order); the majority category across models (rejected: ties and arbitrary — a model's category for a tag is not a vote); a per-model category on the result (rejected: `TagResult.category` is a single canonical id in DESIGN §4.8 and the D-016 bins need one).
- **Consequences:** `core/pipeline.py` sorts the active models by slug before merging; the category comes from the first model that contains the tag; `tests/test_ensemble.py::test_merged_category_and_sources_follow_ascending_slug_order` covers the rule with a tag whose category differs between two models. If the user prefers a user-visible model priority, an explicit order field can be added to `PredictOptions` later (the change is local to `_ensemble_from_views`).
- **Source:** `SPEC.md` §1.1 *Category Filtering & Tag Topology* · §1.2 *Decoding, thresholds and MCut*; `DESIGN.md` §4.2/§4.7/§4.8; D-016, D-017. Affects `plan/07`, `plan/09`, `plan/12`.
- **Confirmed:** 2026-12-27 by the user — approved as written.

## D-034 — Placement list shape for `either` models (20–30 CPU-s/img)

- **Date:** 2026-12-27 · **Status:** accepted (raised while implementing subplan 08; approved by the user 2026-12-27)
- **Context:** `SPEC.md` §1.2 gives the preference list shape `["cuda:0", "cuda:1", "cpu"]`. The subplan 08 prompt says `either` (20–30 CPU-s/img, CPU preselected) → `["cpu", <first enabled GPU>, …]`, `gpu` (>= 30) → `[<enabled GPUs in device order>, "cpu"]`, and also "every list ends in `"cpu"`". A CPU-first `either` list cannot end in `"cpu"` without repeating `"cpu"`.
- **Decision:** `cpu` → `["cpu"]`; `either` → `["cpu", *enabled GPUs in device order]` (CPU preselected, one `"cpu"`); `gpu` → `[*enabled GPUs in device order, "cpu"]` (GPU first, `"cpu"` last as the fallback). Every list contains `"cpu"`, and with no enabled + available GPU every list is `["cpu"]`. `resolve_device` picks the first enabled + available entry, falling back to `"cpu"`.
- **Alternatives considered:** `["cpu", *enabled GPUs, "cpu"]` for `either` (rejected: a duplicate `"cpu"` with no behavioural effect, because `resolve_device` stops at the first enabled + available device and CPU is enabled by default); `["cpu"]` only for `either` (rejected: loses the GPU fallback order the prompt asks for).
- **Consequences:** `suggest_placement` returns the lists above (tests assert the exact lists for all 17 slugs); `either` resolves to CPU unless the user disables the CPU entry, in which case it falls to the first enabled GPU. If the user wants the literal trailing `"cpu"` on `either`, the change is one line in `core/devices.py::suggest_placement`.
- **Source:** subplan 08 prompt *What this chat must produce → Placement*; `SPEC.md` §1.2 *Placement model*. Affects `plan/08`, `plan/15`.
- **Confirmed:** 2026-12-27 by the user — approved as written.
