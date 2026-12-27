"""``InferenceEngine``: model lifecycle, device locks, batching and results (DESIGN §5).

The engine is the one object that owns the loaded models and turns images into
:class:`~booru_dataset_tagger.core.pipeline.ImageResult` rows.  It is pure
Python + numpy + PIL (no Qt — the only ``core`` module that imports PySide6 is
:mod:`booru_dataset_tagger.core.worker`), so the GUI worker, the MCP server
and the tests drive the same object.

What lives here
---------------
* :class:`LoadedModel` — the public description of one tracked model
  (``slug``, pinned ``device``, effective ``batch_size``, ``state``
  ``"ready"`` / ``"error"``, ``error`` message, ``threads``).
* :class:`ResultStore` — the latest :class:`ImageResult` per image path.
* :class:`InferenceEngine`:

  - **lifecycle** — :meth:`load_model` / :meth:`unload_model` / :meth:`loaded`
    (+ :meth:`status`, :meth:`errors`).  A load failure (budget refuse, budget
    warn not confirmed, adapter/decoder error, backend exception, experimental
    AMD failure through :func:`core.devices.handle_load_failure`) becomes a
    per-model **error state** with the message; other models keep working.
    ``unload_model`` closes the bundle (``bundle.close()``), releases the
    device-lock entry and removes the model from :meth:`loaded`.
  - **placement & budgets** — the device preference is resolved with
    :func:`core.devices.resolve_device`; the batch size is clamped with
    :func:`core.devices.clamp_batch_size` (default 1, never below 1) and
    :func:`core.devices.budget_check` is run before the load (``refuse`` →
    error state; ``warn`` → needs the injectable ``confirm_budget`` callback).
    CPU threads default to ``DeviceList.default_cpu_threads()`` (physical
    cores, approved 2026-12-27).  ONNX backends get
    ``providers=core.devices.build_ort_providers(device, probe,
    experimental_amd=...)``; torch backends get ``device=device`` — both
    through the injectable ``bundle_factory`` (default
    :func:`core.adapters.build_adapter`), which is how the tests inject fake
    bundles and never load weights.
  - **inference** — :meth:`predict` / :meth:`predict_batch`: load the image
    with the Unicode-safe :func:`core.preprocess.load_image`, run each active
    model's ``preprocessor`` + ``layout.apply``, stack the batch, chunk by the
    model's batch size, call the backend under the **per-device lock**
    (D-027), decode with ``sigmoid_policy(spec)``, build
    :class:`ModelOutput` (with the decoder's ``threshold_artifacts()`` and,
    when requested, the embedding) and run
    :func:`core.pipeline.evaluate_pipeline` for the tags and the recorded
    MCut cutoff.  A per-image decode error or a model error lands in
    ``ImageResult.errors`` and the batch continues (DESIGN §12).
  - **threshold re-application** — :meth:`refilter` re-runs the decision
    pipeline on the cached ``ImageResult.per_model`` with new
    :class:`PredictOptions`; no second inference.
  - **per-device locks (D-027)** — one ``threading.Lock`` per device id, a
    model is pinned to a device at load, every backend call holds the lock
    for its duration: two concurrent callers on one device serialize, two
    devices do not block each other.  ``schedule_mode`` (``"concurrent"`` /
    ``"serial"``) chooses whether device groups run in parallel threads or
    one after another; the ensemble merge is order-independent (D-017/D-033),
    so both schedules give identical results.
  - **results store** — :attr:`results` (:class:`ResultStore`):
    :meth:`predict_batch` upserts every yielded result by path (a new run
    replaces the stored result for every image it processed); results for
    images the new run did not process stay until :meth:`ResultStore.replace`
    (whole-store swap, older images dropped) or :meth:`ResultStore.clear`.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image

from . import adapters, devices, preprocess, registry
from .adapters import AdapterBundle
from .decoders import sigmoid_policy
from .devices import BudgetCheck, DeviceList, GpuInfo, ProbeResult
from .model_specs import ModelSpec
from .pipeline import ImageResult, ModelOutput, PredictOptions, evaluate_pipeline

logger = logging.getLogger(__name__)

__all__ = [
    "InferenceEngine",
    "LoadedModel",
    "ResultStore",
    "probe_result_from_device_list",
]

ModelState = Literal["ready", "error"]
ScheduleMode = Literal["concurrent", "serial"]
BundleFactory = Callable[..., AdapterBundle]

SCHEDULE_MODES: tuple[str, ...] = ("concurrent", "serial")


# ---------------------------------------------------------------------------
# public records
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoadedModel:
    """One model the engine tracks (DESIGN §5).

    ``state`` is ``"ready"`` for a loaded, usable model and ``"error"`` for a
    model whose load failed (``error`` carries the message).  ``device`` is
    the device the model is pinned to (resolved with
    :func:`core.devices.resolve_device`), ``batch_size`` the budget-clamped
    per-model batch size (D-008) and ``threads`` the CPU thread count passed
    to the adapter.
    """

    slug: str
    device: str
    batch_size: int = devices.DEFAULT_BATCH_SIZE
    state: ModelState = "ready"
    error: str | None = None
    threads: int | None = None

    @property
    def ok(self) -> bool:
        """Whether the model is loaded and usable."""
        return self.state == "ready"


class ResultStore:
    """The latest :class:`ImageResult` per image path (DESIGN §5).

    * :meth:`update` / :meth:`update_many` — insert or replace the result for
      that path.  :meth:`InferenceEngine.predict_batch` commits every yielded
      result this way, so a new run replaces the stored result for every
      image it processed; results of an older run whose image is **not** in
      the new run stay in the store.
    * :meth:`replace` — a new run's snapshot: the store becomes exactly
      *results* and results of an older run whose image is not in the new run
      are dropped.
    * :meth:`clear` — empty the store.

    The store is thread-safe (the worker thread writes while the GUI reads),
    keyed by ``Path(result.path)`` and keeps insertion order.
    """

    def __init__(self, results: Iterable[ImageResult] = ()) -> None:
        self._lock = threading.Lock()
        self._results: dict[Path, ImageResult] = {}
        if results:
            self.update_many(results)

    def update(self, result: ImageResult) -> None:
        """Insert or replace the result for ``result.path``."""
        with self._lock:
            self._results[Path(result.path)] = result

    def update_many(self, results: Iterable[ImageResult]) -> None:
        """Insert or replace several results (same rule as :meth:`update`)."""
        with self._lock:
            for result in results:
                self._results[Path(result.path)] = result

    def replace(self, results: Iterable[ImageResult]) -> None:
        """Replace the whole store with a new run's results (older paths dropped)."""
        new: dict[Path, ImageResult] = {}
        for result in results:
            new[Path(result.path)] = result
        with self._lock:
            self._results = new

    def clear(self) -> None:
        """Remove every stored result."""
        with self._lock:
            self._results.clear()

    def get(self, path: str | Path) -> ImageResult | None:
        """The stored result for *path*, or ``None``."""
        with self._lock:
            return self._results.get(Path(path))

    def paths(self) -> list[Path]:
        """Stored image paths, in insertion order."""
        with self._lock:
            return list(self._results)

    def results(self) -> list[ImageResult]:
        """Stored results, in insertion order."""
        with self._lock:
            return list(self._results.values())

    def items(self) -> list[tuple[Path, ImageResult]]:
        """``(path, result)`` pairs, in insertion order."""
        with self._lock:
            return list(self._results.items())

    def __contains__(self, path: object) -> bool:
        if not isinstance(path, (str, Path)):
            return False
        with self._lock:
            return Path(path) in self._results

    def __len__(self) -> int:
        with self._lock:
            return len(self._results)

    def __iter__(self) -> Iterator[ImageResult]:
        return iter(self.results())

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"ResultStore({len(self)} results)"


# ---------------------------------------------------------------------------
# probe helpers
# ---------------------------------------------------------------------------


def _as_probe_result(probe: Any) -> ProbeResult:
    """Accept a :class:`ProbeResult` or a ``DeviceProbe`` (calls ``.probe()`` once)."""
    if isinstance(probe, ProbeResult):
        return probe
    method = getattr(probe, "probe", None)
    if callable(method):
        result = method()
        if isinstance(result, ProbeResult):
            return result
        raise TypeError(f"probe.probe() must return ProbeResult, got {type(result).__name__}")
    raise TypeError(
        f"probe must be a DeviceProbe (with .probe()) or a ProbeResult, got {type(probe).__name__}"
    )


def probe_result_from_device_list(device_list: DeviceList) -> ProbeResult:
    """Rebuild the probe snapshot a :class:`DeviceList` was built from.

    ``budget_check`` and ``build_ort_providers`` read a :class:`ProbeResult`;
    the device list already carries the same snapshot (CPU cores, RAM, ORT
    providers, GPU VRAM), so the engine can use it when no separate probe was
    passed.  A configured-but-undetected GPU (``index is None``) is not part
    of the snapshot.
    """
    gpus = tuple(
        GpuInfo(
            index=int(entry.index),
            name=entry.name,
            vram_total_mb=entry.vram_mb,
            vram_free_mb=entry.vram_free_mb,
            kind=entry.kind,
        )
        for entry in device_list.gpu_entries()
        if entry.kind in devices.GPU_KINDS and entry.index is not None
    )
    return ProbeResult(
        cpu_logical=int(device_list.cpu_logical),
        cpu_physical=device_list.cpu_physical,
        ram_total_mb=float(device_list.ram_total_mb),
        ram_available_mb=float(device_list.ram_available_mb),
        gpus=gpus,
        ort_providers=tuple(device_list.ort_providers),
    )


# ---------------------------------------------------------------------------
# internal model entry
# ---------------------------------------------------------------------------


@dataclass
class _ModelEntry:
    """A loaded model: its bundle, its pin, its batch size and its device lock."""

    slug: str
    device: str
    batch_size: int
    bundle: AdapterBundle
    spec: ModelSpec
    threads: int
    lock: threading.Lock


def _normalise_batch_size(batch_size: Any) -> int:
    """Coerce a requested batch size to an int >= 1 (default 1, never below 1)."""
    if isinstance(batch_size, bool):
        return devices.DEFAULT_BATCH_SIZE
    try:
        value = int(batch_size)
    except (TypeError, ValueError):
        return devices.DEFAULT_BATCH_SIZE
    return value if value >= 1 else devices.DEFAULT_BATCH_SIZE


# ---------------------------------------------------------------------------
# the engine
# ---------------------------------------------------------------------------


class InferenceEngine:
    """Owns the loaded models, the device locks, batching and the pipeline call.

    Parameters (all keyword-only, all optional):

    ``device_list``
        The ordered :class:`DeviceList` (from the config + probe).  When
        omitted, the live :func:`core.devices.probe_system` snapshot is used
        with ``experimental_amd``.
    ``probe``
        A :class:`ProbeResult` or ``DeviceProbe`` snapshot.  Defaults to the
        snapshot the device list was built from
        (:func:`probe_result_from_device_list`).
    ``ram_budget_mb``
        The user's RAM budget for CPU loads (``None`` = no budget; the
        available RAM is still the hard ceiling).
    ``cpu_threads``
        CPU threads passed to the adapters; defaults to
        ``device_list.default_cpu_threads()`` (physical cores, never below 1).
    ``model_root``
        Directory holding ``<slug>/`` model directories; ``None`` uses the
        default model store (``paths.default_model_dir()``).
    ``bundle_factory``
        Adapter constructor; defaults to :func:`core.adapters.build_adapter`
        and is called as ``factory(slug, model_dir, threads=..., providers=...,
        device=...)``.  Tests inject a fake factory so no weights are loaded.
    ``confirm_budget``
        ``callable(BudgetCheck) -> bool`` used when ``budget_check`` warns
        (over the RAM budget / free VRAM).  Without it — or when it returns
        False — the load is refused into an error state.
    ``amd_bug_report_hook``
        The D-004 bug-report hook passed to
        :func:`core.devices.handle_load_failure` (``None`` = the default
        logging hook).
    ``schedule_mode``
        ``"concurrent"`` (one worker thread per device group) or ``"serial"``
        (one queue); both give identical results (D-017/D-033).
    """

    def __init__(
        self,
        *,
        device_list: DeviceList | None = None,
        probe: Any = None,
        ram_budget_mb: float | None = None,
        cpu_threads: int | None = None,
        model_root: str | Path | None = None,
        bundle_factory: BundleFactory | None = None,
        confirm_budget: Callable[[BudgetCheck], bool] | None = None,
        amd_bug_report_hook: Callable[[Any], None] | None = None,
        experimental_amd: bool = False,
        schedule_mode: ScheduleMode = "concurrent",
    ) -> None:
        if device_list is None:
            snapshot = _as_probe_result(probe) if probe is not None else devices.probe_system()
            device_list = DeviceList.from_probe(snapshot, experimental_amd=experimental_amd)
            self.probe_result = snapshot
        else:
            self.probe_result = (
                _as_probe_result(probe)
                if probe is not None
                else probe_result_from_device_list(device_list)
            )
        self.device_list = device_list
        self.ram_budget_mb = float(ram_budget_mb) if ram_budget_mb is not None else None
        if cpu_threads is not None:
            self.cpu_threads = max(1, int(cpu_threads))
        else:
            self.cpu_threads = max(1, int(device_list.default_cpu_threads()))
        self.model_root = Path(model_root) if model_root is not None else None
        self.bundle_factory: BundleFactory = (
            bundle_factory if bundle_factory is not None else adapters.build_adapter
        )
        self.confirm_budget = confirm_budget
        self.amd_bug_report_hook = amd_bug_report_hook
        self.results = ResultStore()

        self._models: dict[str, _ModelEntry] = {}
        self._status: dict[str, LoadedModel] = {}
        self._device_locks: dict[str, threading.Lock] = {}
        self._meta_lock = threading.RLock()
        self._schedule_mode: str = "concurrent"
        self.schedule_mode = schedule_mode

    # -- schedule mode -----------------------------------------------------

    @property
    def schedule_mode(self) -> str:
        """``"concurrent"`` (one thread per device group) or ``"serial"``."""
        return self._schedule_mode

    @schedule_mode.setter
    def schedule_mode(self, mode: str) -> None:
        if mode not in SCHEDULE_MODES:
            raise ValueError(f"schedule_mode must be one of {SCHEDULE_MODES}, got {mode!r}")
        self._schedule_mode = mode

    # -- model lifecycle ---------------------------------------------------

    def load_model(
        self,
        slug: str,
        device: str | Sequence[str],
        batch_size: int = devices.DEFAULT_BATCH_SIZE,
    ) -> LoadedModel:
        """Load *slug* pinned to *device*; never raises for a load failure.

        The device preference (a device id or an ordered preference list) is
        resolved with :func:`core.devices.resolve_device`.  The requested
        batch size is clamped with :func:`core.devices.clamp_batch_size`
        (default 1, never below 1), then :func:`core.devices.budget_check` is
        run: ``refuse`` → error state; ``warn`` → the ``confirm_budget``
        callback must confirm, otherwise error state.  The adapter is built
        through ``bundle_factory`` (ONNX gets the provider list, torch gets
        ``device``) and ``backend.load()`` is called.

        A failure (adapter/decoder error, backend exception, budget refuse,
        experimental AMD failure via :func:`core.devices.handle_load_failure`)
        returns a :class:`LoadedModel` with ``state="error"`` and the message;
        the model is not loaded and other models keep working.  An unknown
        slug raises ``KeyError``; loading a slug that is already loaded
        replaces it (the old bundle is closed first).
        """
        spec = registry.get(slug)
        device_id = devices.resolve_device(device, self.device_list)
        requested = _normalise_batch_size(batch_size)
        threads = self.cpu_threads

        if slug in self._models:
            self.unload_model(slug)

        clamped = devices.clamp_batch_size(
            slug,
            device_id,
            requested,
            ram_budget_mb=self.ram_budget_mb,
            device_list=self.device_list,
            probe=self.probe_result,
        )
        check = devices.budget_check(
            slug,
            device_id,
            clamped,
            ram_budget_mb=self.ram_budget_mb,
            device_list=self.device_list,
            probe=self.probe_result,
        )
        if check.refuse:
            return self._record_error(
                slug, device_id, clamped, threads, check.message or f"budget refused on {device_id}"
            )
        if check.warn:
            confirmed = False
            if self.confirm_budget is not None:
                try:
                    confirmed = bool(self.confirm_budget(check))
                except Exception as exc:  # a broken dialog must not load anyway
                    logger.warning("budget confirmation callback failed for %s: %s", slug, exc)
                    confirmed = False
            if not confirmed:
                message = check.message or (
                    f"estimated peak {check.estimated_mb:.0f} MB exceeds the budget"
                )
                return self._record_error(
                    slug, device_id, clamped, threads, f"{message} (not confirmed)"
                )

        providers: Any = None
        device_arg: str | None = None
        if spec.loader.framework == "onnxruntime":
            providers = devices.build_ort_providers(
                device_id,
                self.probe_result,
                experimental_amd=self.device_list.experimental_amd,
            )
        else:
            device_arg = device_id
        directory = (self.model_root / slug) if self.model_root is not None else None

        bundle: AdapterBundle | None = None
        try:
            bundle = self.bundle_factory(
                slug, directory, threads=threads, providers=providers, device=device_arg
            )
            model_dir = adapters.resolve_model_dir(slug, directory)
            bundle.backend.load(model_dir, bundle.spec)
        except Exception as exc:
            if bundle is not None:
                try:
                    bundle.close()
                except Exception:  # pragma: no cover - defensive cleanup
                    logger.debug("closing a failed bundle for %s raised", slug, exc_info=True)
            message = self._handle_load_failure(slug, device_id, exc)
            return self._record_error(slug, device_id, clamped, threads, message)

        lock = self._device_lock(device_id)
        entry = _ModelEntry(
            slug=slug,
            device=device_id,
            batch_size=clamped,
            bundle=bundle,
            spec=bundle.spec,
            threads=threads,
            lock=lock,
        )
        record = LoadedModel(
            slug=slug,
            device=device_id,
            batch_size=clamped,
            state="ready",
            error=None,
            threads=threads,
        )
        with self._meta_lock:
            self._models[slug] = entry
            self._status[slug] = record
        logger.info(
            "loaded %s on %s (batch %d, threads %d)", slug, device_id, clamped, threads
        )
        return record

    def unload_model(self, slug: str) -> None:
        """Close the bundle, release the device-lock entry and forget *slug*.

        An in-flight backend call on the device is waited for before the
        bundle is closed (the device lock is acquired).  Unknown slugs and
        error-state models are removed quietly.
        """
        with self._meta_lock:
            entry = self._models.pop(slug, None)
            self._status.pop(slug, None)
        if entry is None:
            return
        with entry.lock:
            try:
                entry.bundle.close()
            except Exception:  # pragma: no cover - defensive
                logger.warning("closing the bundle for %s raised", slug, exc_info=True)
        with self._meta_lock:
            lock = self._device_locks.get(entry.device)
            still_used = any(other.device == entry.device for other in self._models.values())
            if lock is entry.lock and not still_used:
                self._device_locks.pop(entry.device, None)
        logger.info("unloaded %s from %s", slug, entry.device)

    def loaded(self) -> list[LoadedModel]:
        """The ready models, sorted by slug."""
        with self._meta_lock:
            return [self._status[slug] for slug in sorted(self._models)]

    def status(self, slug: str) -> LoadedModel | None:
        """The record of any tracked model (ready or error), or ``None``."""
        with self._meta_lock:
            return self._status.get(slug)

    def errors(self) -> dict[str, str]:
        """``slug -> message`` for the models in an error state."""
        with self._meta_lock:
            return {
                slug: record.error or ""
                for slug, record in self._status.items()
                if record.state == "error"
            }

    # -- inference ---------------------------------------------------------

    def predict(
        self,
        image: str | Path,
        *,
        request: PredictOptions | None = None,
        with_embeddings: bool = False,
        models: Sequence[str] | None = None,
    ) -> ImageResult:
        """Run the active models on one image and return its :class:`ImageResult`.

        ``request`` defaults to :class:`PredictOptions` (neutral); ``models``
        restricts the run to those loaded slugs (default: every loaded model);
        ``with_embeddings`` fills ``ModelOutput.embedding`` for the models
        that expose an embedding capability (and releases the temporary
        embedding models afterwards).  A single-shot call: it does not touch
        :attr:`results` (the batch path does).
        """
        options = request if request is not None else PredictOptions()
        entries = self._snapshot_models(models)
        try:
            return self._run_window(
                [Path(image)], entries, options, with_embeddings=with_embeddings
            )[0]
        finally:
            if with_embeddings:
                self._release_embeddings(entries)

    def predict_batch(
        self,
        images: Iterable[str | Path],
        *,
        request: PredictOptions | None = None,
        progress: Callable[[int, int], None] | None = None,
        cancel: Callable[[], bool] | None = None,
        with_embeddings: bool = False,
        models: Sequence[str] | None = None,
    ) -> Iterator[ImageResult]:
        """Yield one :class:`ImageResult` per image, batching by model batch size.

        Images are processed in windows of ``max(batch_size)`` images; each
        model runs its sub-batches of at most its own (budget-clamped) batch
        size under its device lock.  ``progress(done, total)`` is called once
        per yielded image.  ``cancel()`` is checked **between windows** (one
        image when every model uses batch size 1): the in-flight window
        finishes completely, its complete results are yielded, and the loop
        stops before the next window — no partial result is ever produced.
        Every yielded result is committed to :attr:`results` (upsert by
        path); :meth:`ResultStore.replace` swaps the store for a new run.
        """
        paths = [Path(image) for image in images]
        if not paths:
            return
        options = request if request is not None else PredictOptions()
        entries = self._snapshot_models(models)
        total = len(paths)
        window_size = max(1, max(entry.batch_size for entry in entries))
        groups = self._execution_groups(entries)
        executor: ThreadPoolExecutor | None = None
        if self.schedule_mode == "concurrent" and len(groups) > 1:
            executor = ThreadPoolExecutor(
                max_workers=len(groups), thread_name_prefix="bdt-engine"
            )
        try:
            index = 0
            done = 0
            while index < total:
                if cancel is not None and cancel():
                    return
                window = paths[index : index + window_size]
                results = self._run_window(
                    window,
                    entries,
                    options,
                    with_embeddings=with_embeddings,
                    groups=groups,
                    executor=executor,
                )
                for result in results:
                    index += 1
                    done += 1
                    self.results.update(result)
                    if progress is not None:
                        progress(done, total)
                    yield result
        finally:
            if executor is not None:
                executor.shutdown(wait=True)
            if with_embeddings:
                self._release_embeddings(entries)

    def refilter(
        self, result: ImageResult, request: PredictOptions | None = None
    ) -> ImageResult:
        """Re-run the decision pipeline on ``result.per_model`` — no inference.

        The backend is never called: ``per_model`` carries the dense vectors
        and the decoder's ``ThresholdArtifacts``.  ``path``, ``per_model`` and
        ``errors`` are kept; ``tags`` and ``mcut_threshold`` are recomputed
        with *request*.  When the image is in :attr:`results`, the stored
        result is replaced by the refiltered one.
        """
        options = request if request is not None else PredictOptions()
        outcome = evaluate_pipeline(result.per_model, options)
        updated = ImageResult(
            path=result.path,
            tags=outcome.tags,
            per_model=result.per_model,
            mcut_threshold=outcome.mcut_threshold,
            errors=list(result.errors),
        )
        if result.path in self.results:
            self.results.update(updated)
        return updated

    # -- internals: models, locks, windows ---------------------------------

    def _snapshot_models(self, models: Sequence[str] | None = None) -> list[_ModelEntry]:
        with self._meta_lock:
            if models is None:
                entries = [self._models[slug] for slug in sorted(self._models)]
            else:
                wanted: list[str] = []
                for slug in models:
                    slug = str(slug)
                    if slug not in self._models:
                        record = self._status.get(slug)
                        detail = (
                            f" ({record.state}: {record.error})" if record is not None else ""
                        )
                        raise ValueError(f"model {slug!r} is not loaded{detail}")
                    if slug not in wanted:
                        wanted.append(slug)
                entries = [self._models[slug] for slug in sorted(wanted)]
        if not entries:
            raise RuntimeError("no models loaded")
        return entries

    def _device_lock(self, device_id: str) -> threading.Lock:
        with self._meta_lock:
            lock = self._device_locks.get(device_id)
            if lock is None:
                lock = threading.Lock()
                self._device_locks[device_id] = lock
            return lock

    def _execution_groups(self, entries: Sequence[_ModelEntry]) -> list[list[_ModelEntry]]:
        """The execution groups of a window: ``devices.schedule``'s two modes.

        ``serial`` — one queue with every model in slug order (the models keep
        their device pins; each call still takes its device lock).
        ``concurrent`` — one group per device, devices in device-list order and
        models by slug; the groups run in parallel threads.
        """
        if self._schedule_mode == "serial":
            return [list(entries)]
        return self._device_groups(entries)

    def _device_groups(self, entries: Sequence[_ModelEntry]) -> list[list[_ModelEntry]]:
        """Group models by device: devices in device-list order, models by slug."""
        order = {entry.id: position for position, entry in enumerate(self.device_list.entries)}
        buckets: dict[str, list[_ModelEntry]] = {}
        for entry in entries:
            buckets.setdefault(entry.device, []).append(entry)
        return [
            buckets[device_id]
            for device_id in sorted(buckets, key=lambda d: (order.get(d, len(order)), d))
        ]

    def _run_window(
        self,
        window: list[Path],
        entries: Sequence[_ModelEntry],
        request: PredictOptions,
        *,
        with_embeddings: bool,
        groups: Sequence[Sequence[_ModelEntry]] | None = None,
        executor: ThreadPoolExecutor | None = None,
    ) -> list[ImageResult]:
        images: list[Image.Image | None] = []
        errors: list[list[str]] = [[] for _ in window]
        for index, path in enumerate(window):
            try:
                images.append(preprocess.load_image(path))
            except Exception as exc:
                images.append(None)
                errors[index].append(f"{path}: {type(exc).__name__}: {exc}")
        outputs: list[dict[str, ModelOutput]] = [{} for _ in window]
        valid = [index for index, image in enumerate(images) if image is not None]
        if valid:
            groups = groups if groups is not None else self._execution_groups(entries)
            if executor is not None and len(groups) > 1:
                futures = [
                    executor.submit(
                        self._run_group, group, window, images, valid, outputs, errors, with_embeddings
                    )
                    for group in groups
                ]
                for future in futures:
                    future.result()
            else:
                for group in groups:
                    self._run_group(
                        group, window, images, valid, outputs, errors, with_embeddings
                    )
        results: list[ImageResult] = []
        for index, path in enumerate(window):
            if images[index] is None or not outputs[index]:
                results.append(
                    ImageResult(
                        path=path,
                        tags=[],
                        per_model={},
                        mcut_threshold=None,
                        errors=errors[index],
                    )
                )
            else:
                outcome = evaluate_pipeline(outputs[index], request)
                results.append(
                    ImageResult(
                        path=path,
                        tags=outcome.tags,
                        per_model=outputs[index],
                        mcut_threshold=outcome.mcut_threshold,
                        errors=errors[index],
                    )
                )
        return results

    def _run_group(
        self,
        group: Sequence[_ModelEntry],
        window: list[Path],
        images: list[Image.Image | None],
        valid: list[int],
        outputs: list[dict[str, ModelOutput]],
        errors: list[list[str]],
        with_embeddings: bool,
    ) -> None:
        for entry in group:
            try:
                self._run_model(entry, window, images, valid, outputs, errors, with_embeddings)
            except Exception as exc:  # defensive: one model must not kill the batch
                message = f"{entry.slug}: {type(exc).__name__}: {exc}"
                for index in valid:
                    errors[index].append(f"{window[index]}: {message}")

    def _run_model(
        self,
        entry: _ModelEntry,
        window: list[Path],
        images: list[Image.Image | None],
        valid: list[int],
        outputs: list[dict[str, ModelOutput]],
        errors: list[list[str]],
        with_embeddings: bool,
    ) -> None:
        bundle = entry.bundle
        batch_size = max(1, entry.batch_size)
        for start in range(0, len(valid), batch_size):
            chunk = valid[start : start + batch_size]
            tensors: list[np.ndarray] = []
            ok: list[int] = []
            for index in chunk:
                image = images[index]
                assert image is not None
                try:
                    raw_tensor = bundle.preprocessor(image)
                    laid_out = bundle.layout.apply(raw_tensor)
                    tensors.append(np.asarray(laid_out, dtype=np.float32))
                    ok.append(index)
                except Exception as exc:
                    errors[index].append(
                        f"{window[index]}: {entry.slug}: {type(exc).__name__}: {exc}"
                    )
            if not ok:
                continue
            try:
                batch = np.stack(tensors, axis=0).astype(np.float32, copy=False)
            except Exception as exc:
                message = f"{entry.slug}: cannot stack the batch: {type(exc).__name__}: {exc}"
                for index in ok:
                    errors[index].append(f"{window[index]}: {message}")
                continue

            embedding: np.ndarray | None = None
            try:
                with entry.lock:
                    raw = bundle.backend.predict_batch(batch)
                    if with_embeddings and bundle.embedding is not None:
                        try:
                            extracted = np.asarray(
                                bundle.embedding.extract(batch), dtype=np.float32
                            )
                            if extracted.ndim != 2 or extracted.shape[0] != len(ok):
                                raise ValueError(
                                    f"embedding shape {extracted.shape} does not match a batch "
                                    f"of {len(ok)}"
                                )
                            embedding = extracted
                        except Exception as exc:
                            embedding = None
                            for index in ok:
                                errors[index].append(
                                    f"{window[index]}: {entry.slug}: embedding: "
                                    f"{type(exc).__name__}: {exc}"
                                )
            except Exception as exc:
                message = f"{entry.slug}: {type(exc).__name__}: {exc}"
                for index in ok:
                    errors[index].append(f"{window[index]}: {message}")
                continue

            try:
                probs = np.asarray(
                    bundle.decoder.decode(raw, apply_sigmoid=sigmoid_policy(entry.spec)),
                    dtype=np.float32,
                )
                if probs.ndim == 1:
                    probs = probs[None, :]
                if (
                    probs.ndim != 2
                    or probs.shape[0] != len(ok)
                    or probs.shape[1] != len(bundle.decoder.names)
                ):
                    raise ValueError(
                        f"decoder returned shape {probs.shape} for a batch of {len(ok)} "
                        f"and {len(bundle.decoder.names)} tags"
                    )
            except Exception as exc:
                message = f"{entry.slug}: {type(exc).__name__}: {exc}"
                for index in ok:
                    errors[index].append(f"{window[index]}: {message}")
                continue

            artifacts = bundle.decoder.threshold_artifacts()
            for row, index in enumerate(ok):
                outputs[index][entry.slug] = ModelOutput(
                    slug=entry.slug,
                    probs=probs[row],
                    names=bundle.decoder.names,
                    categories=bundle.decoder.categories,
                    embedding=None if embedding is None else embedding[row],
                    artifacts=artifacts,
                )

    def _release_embeddings(self, entries: Sequence[_ModelEntry]) -> None:
        """Close the embedding capabilities (the WD v3 torch model is released)."""
        for entry in entries:
            close = getattr(entry.bundle.embedding, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # pragma: no cover - defensive
                    logger.debug("embedding close failed for %s", entry.slug, exc_info=True)

    def _record_error(
        self, slug: str, device_id: str, batch_size: int, threads: int, message: str
    ) -> LoadedModel:
        record = LoadedModel(
            slug=slug,
            device=device_id,
            batch_size=batch_size,
            state="error",
            error=str(message),
            threads=threads,
        )
        with self._meta_lock:
            self._status[slug] = record
        logger.warning("model %s failed to load on %s: %s", slug, device_id, message)
        return record

    def _handle_load_failure(self, slug: str, device_id: str, exc: Exception) -> str:
        """Run the D-004 AMD failure path and return the error-state message."""
        try:
            devices.handle_load_failure(
                slug,
                device_id,
                exc,
                device_list=self.device_list,
                hook=self.amd_bug_report_hook,
            )
        except Exception as handled:
            return f"{type(handled).__name__}: {handled}"
        return f"{type(exc).__name__}: {exc}"  # pragma: no cover - handle_load_failure raises
