"""``TaggerWorker``: runs a batch off the UI thread (DESIGN §5, SPEC §1.2).

This is the only module in ``core/`` that imports PySide6 (DESIGN §1).  The
worker wraps :meth:`InferenceEngine.predict_batch` in a ``QThread``:

* ``progress(done, total)`` — one emission per finished image;
* ``diag(str)`` — warnings and per-image errors (``ImageResult.errors``);
* ``imageResult(object)`` — each complete :class:`ImageResult`, delivered as
  a queued signal (DESIGN §5: "emits imageResult via callback" — the signal
  is the callback the GUI's ``InferenceController`` consumes on its timer);
* ``finished()`` — ``QThread``'s own signal, emitted once when ``run()``
  returns, i.e. after the last result.  It is declared for the API and never
  emitted by hand (the name/signature is shared with ``QThread.finished``; a
  manual ``emit()`` would deliver it twice).

Cancellation follows SPEC §1.2: ``request_cancel()`` sets
``self._is_running = False`` (the attribute name the spec gives).  The engine
checks it between images, so the in-flight image finishes completely, its
complete ``ImageResult`` is delivered — no partial result is ever committed —
the loop exits cleanly before the next image and ``finished`` is still
emitted.

Qt signals emitted from ``run()`` are queued to the receivers' thread: the
worker never touches a widget.  Tests drive it with a ``QCoreApplication``
(``QT_QPA_PLATFORM=offscreen`` is set by ``tests/conftest.py``).
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal

from .pipeline import PredictOptions

__all__ = ["TaggerWorker"]


class TaggerWorker(QThread):
    """Run ``engine.predict_batch(images, request=...)`` on a worker thread.

    ``engine`` is an :class:`~booru_dataset_tagger.core.engine.InferenceEngine`
    (or any object with a compatible ``predict_batch``); ``images`` the image
    paths; ``request`` the :class:`PredictOptions` of the run.  Results are
    delivered through the ``imageResult`` signal and committed to the engine's
    results store by the engine as they are produced.
    """

    progress = Signal(int, int)     # done, total
    diag = Signal(str)              # warnings, per-image errors
    imageResult = Signal(object)    # each complete ImageResult
    finished = Signal()             # QThread's signal: emitted when run() returns

    def __init__(
        self,
        engine: Any,
        images: Iterable[str | Path],
        request: PredictOptions | None = None,
        *,
        with_embeddings: bool = False,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.engine = engine
        self.images = [Path(image) for image in images]
        self.request = request if request is not None else PredictOptions()
        self.with_embeddings = bool(with_embeddings)
        self._is_running = True

    # -- cancellation ------------------------------------------------------

    @property
    def is_running(self) -> bool:
        """Whether the run is still allowed to process the next image."""
        return self._is_running

    def request_cancel(self) -> None:
        """Ask the loop to stop between images (SPEC: ``_is_running = False``)."""
        self._is_running = False

    def _cancelled(self) -> bool:
        return not self._is_running

    # -- QThread -----------------------------------------------------------

    def run(self) -> None:
        try:
            for result in self.engine.predict_batch(
                self.images,
                request=self.request,
                progress=self._emit_progress,
                cancel=self._cancelled,
                with_embeddings=self.with_embeddings,
            ):
                for message in result.errors:
                    self.diag.emit(str(message))
                self.imageResult.emit(result)
        except Exception as exc:  # a broken engine must not kill the thread silently
            self.diag.emit(f"{type(exc).__name__}: {exc}")
        finally:
            self._is_running = False

    def _emit_progress(self, done: int, total: int) -> None:
        self.progress.emit(int(done), int(total))
