from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtGui import QImage

from application.processing_worker import ProcessingWorker


class ProcessingController(QObject):
    preview_ready = Signal(QImage, QImage)
    progress_changed = Signal(int, int, int)
    status_changed = Signal(str)
    finished = Signal(object)
    failed = Signal(str)
    idle = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._thread: QThread | None = None
        self._worker: ProcessingWorker | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.isRunning()

    def start(
        self,
        input_path: str | Path,
        output_path: str | Path,
        weights_path: str | Path,
    ) -> None:
        if self.is_running:
            raise RuntimeError("Video processing is already running")

        thread = QThread(self)
        worker = ProcessingWorker(input_path, output_path, weights_path)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.preview_ready.connect(self.preview_ready)
        worker.progress_changed.connect(self.progress_changed)
        worker.status_changed.connect(self.status_changed)
        worker.finished.connect(self.finished)
        worker.failed.connect(self.failed)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(self._clear_references)
        thread.finished.connect(thread.deleteLater)
        self._thread = thread
        self._worker = worker
        thread.start()

    def stop(self) -> None:
        if self._worker is not None:
            self._worker.request_stop()

    def _clear_references(self) -> None:
        self._worker = None
        self._thread = None
        self.idle.emit()