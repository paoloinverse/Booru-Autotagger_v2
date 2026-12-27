"""TaggerWorker tests: signals, thread affinity and graceful cancellation.

Driven with a real :class:`InferenceEngine` over the fake bundles of
``tests/engine_helpers.py`` (no weights) and a ``QCoreApplication``
(``QT_QPA_PLATFORM=offscreen`` is set by ``tests/conftest.py``).  Signals
emitted from ``run()`` are queued to the main thread, so each test runs a
``QEventLoop`` until ``finished``.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from engine_helpers import FakeModel, build_engine, make_image
from PySide6.QtCore import QCoreApplication, QEventLoop, QTimer

from booru_dataset_tagger.core.pipeline import ImageResult, PredictOptions
from booru_dataset_tagger.core.worker import TaggerWorker


@pytest.fixture(scope="module")
def qapp():
    app = QCoreApplication.instance()
    if app is None:
        app = QCoreApplication([])
    return app


def collect(worker: TaggerWorker):
    """Connect every signal and return the lists it fills."""
    progress: list[tuple[int, int]] = []
    diags: list[str] = []
    results: list[ImageResult] = []
    finished: list[bool] = []
    worker.progress.connect(lambda done, total: progress.append((done, total)))
    worker.diag.connect(diags.append)
    worker.imageResult.connect(results.append)
    worker.finished.connect(lambda: finished.append(True))
    return progress, diags, results, finished


def run_worker(worker: TaggerWorker, timeout_ms: int = 5000) -> bool:
    """Start *worker* and run the event loop until ``finished`` or the timeout.

    Returns True when ``finished`` arrived within the timeout.
    """
    loop = QEventLoop()
    done = []

    def _finished() -> None:
        done.append(True)
        loop.quit()

    worker.finished.connect(_finished)
    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(loop.quit)
    timer.start(timeout_ms)
    worker.start()
    loop.exec()
    timer.stop()
    worker.wait(2000)
    return bool(done)


# ---------------------------------------------------------------------------
# signals and thread affinity
# ---------------------------------------------------------------------------


def test_worker_emits_progress_diag_image_result_and_finished(qapp, tmp_path: Path) -> None:
    engine, factory = build_engine({"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1])})
    engine.load_model("wd-vit-v3", "cpu")
    good1 = make_image(tmp_path / "good1.png")
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    good2 = make_image(tmp_path / "good2.png")

    worker = TaggerWorker(engine, [good1, bad, good2], PredictOptions())
    progress, diags, results, finished = collect(worker)
    assert run_worker(worker) is True

    assert progress == [(1, 3), (2, 3), (3, 3)]
    assert [result.path for result in results] == [good1, bad, good2]
    assert [tag.tag for tag in results[0].tags] == ["1girl", "solo"]
    assert results[1].errors and "bad.png" in results[1].errors[0]
    assert results[1].per_model == {}
    assert [tag.tag for tag in results[2].tags] == ["1girl", "solo"]
    assert len(diags) == 1 and "bad.png" in diags[0]
    assert finished == [True]  # exactly once, after the last result
    assert worker._is_running is False
    assert worker.is_running is False
    assert factory.backends["wd-vit-v3"].calls == [(1, 3, 4, 4), (1, 3, 4, 4)]


def test_worker_runs_off_the_ui_thread(qapp, tmp_path: Path) -> None:
    main_thread = threading.get_ident()

    class RecordingEngine:
        def __init__(self) -> None:
            self.threads: list[int] = []

        def predict_batch(
            self,
            images,
            *,
            request=None,
            progress=None,
            cancel=None,
            with_embeddings=False,
        ):
            self.threads.append(threading.get_ident())
            total = len(images)
            for index, path in enumerate(images, start=1):
                if cancel is not None and cancel():
                    return
                if progress is not None:
                    progress(index, total)
                yield ImageResult(
                    path=Path(path), tags=[], per_model={}, mcut_threshold=None, errors=[]
                )

    fake_engine = RecordingEngine()
    images = [make_image(tmp_path / "a.png"), make_image(tmp_path / "b.png")]
    worker = TaggerWorker(fake_engine, images)
    progress, diags, results, finished = collect(worker)
    assert run_worker(worker) is True

    assert fake_engine.threads == [fake_engine.threads[0]]
    assert fake_engine.threads[0] != main_thread
    assert fake_engine.threads[0] != threading.get_ident()
    assert progress == [(1, 2), (2, 2)]
    assert len(results) == 2
    assert diags == []
    assert finished == [True]


def test_worker_results_match_the_engine_batch(qapp, tmp_path: Path) -> None:
    engine, _ = build_engine(
        {
            "wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1]),
            "cl-tagger": FakeModel("cl-tagger", [2.0, 0.0, -2.0]),
        }
    )
    engine.load_model("wd-vit-v3", "cpu")
    engine.load_model("cl-tagger", "cpu")
    images = [make_image(tmp_path / "a.png"), make_image(tmp_path / "b.png", (0, 0, 255))]
    request = PredictOptions(static_threshold=0.6)

    expected = list(engine.predict_batch(images, request=request))
    worker = TaggerWorker(engine, images, request)
    _progress, _diags, results, finished = collect(worker)
    assert run_worker(worker) is True
    assert finished == [True]

    def rows(items):
        return [
            [(tag.tag, round(tag.score, 6), tag.category, tag.promoted, tag.sources) for tag in r.tags]
            for r in items
        ]

    assert rows(results) == rows(expected)
    assert [r.path for r in results] == images
    assert all(len(r.per_model) == 2 for r in results)


# ---------------------------------------------------------------------------
# cancellation
# ---------------------------------------------------------------------------


def test_cancel_sets_is_running_false_and_finishes_the_in_flight_image(
    qapp, tmp_path: Path
) -> None:
    started = threading.Event()
    release = threading.Event()

    def on_predict(backend, batch) -> None:
        if not started.is_set():
            started.set()
            assert release.wait(3.0)

    engine, factory = build_engine(
        {"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1], on_predict=on_predict)}
    )
    engine.load_model("wd-vit-v3", "cpu")
    images = [make_image(tmp_path / f"{i}.png") for i in range(4)]

    worker = TaggerWorker(engine, images, PredictOptions())
    progress, diags, results, finished = collect(worker)
    assert worker._is_running is True
    loop = QEventLoop()
    worker.finished.connect(loop.quit)
    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(loop.quit)
    timer.start(5000)
    worker.start()
    assert started.wait(3.0), "the worker never started the first image"
    # the first image is in flight: cancel now
    worker.request_cancel()
    assert worker._is_running is False
    release.set()
    loop.exec()
    timer.stop()
    worker.wait(2000)

    assert finished == [True]
    assert worker._is_running is False
    # the in-flight image finished completely and its complete result was delivered
    assert len(results) == 1
    assert results[0].path == images[0]
    assert results[0].errors == []
    assert list(results[0].per_model) == ["wd-vit-v3"]
    assert [tag.tag for tag in results[0].tags] == ["1girl", "solo"]
    assert progress == [(1, 4)]
    # no partial result committed, and the remaining images were never processed
    assert len(engine.results) == 1
    assert factory.backends["wd-vit-v3"].calls == [(1, 3, 4, 4)]
    assert diags == []


def test_cancel_before_start_processes_nothing_and_still_finishes(qapp, tmp_path: Path) -> None:
    engine, factory = build_engine({"wd-vit-v3": FakeModel("wd-vit-v3", [0.9, 0.6, 0.1])})
    engine.load_model("wd-vit-v3", "cpu")
    images = [make_image(tmp_path / f"{i}.png") for i in range(3)]

    worker = TaggerWorker(engine, images, PredictOptions())
    progress, diags, results, finished = collect(worker)
    worker.request_cancel()
    assert worker._is_running is False
    assert run_worker(worker) is True

    assert results == []
    assert progress == []
    assert diags == []
    assert finished == [True]
    assert factory.backends["wd-vit-v3"].calls == []
    assert len(engine.results) == 0


def test_worker_reports_an_engine_error_as_diag_and_still_finishes(
    qapp, tmp_path: Path
) -> None:
    engine, _ = build_engine({})  # nothing loaded -> predict_batch raises RuntimeError
    images = [make_image(tmp_path / "a.png")]
    worker = TaggerWorker(engine, images, PredictOptions())
    progress, diags, results, finished = collect(worker)
    assert run_worker(worker) is True

    assert results == []
    assert progress == []
    assert len(diags) == 1
    assert "RuntimeError" in diags[0]
    assert "no models loaded" in diags[0]
    assert finished == [True]
    assert worker._is_running is False
