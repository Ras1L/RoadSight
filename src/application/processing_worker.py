from __future__ import annotations

import gc
import threading
import uuid
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtGui import QImage

from infrastructure.video_processor import ProcessingResult, VideoProcessor
from infrastructure.yolo_detector import CudaOutOfMemoryError, YoloDetector


class ProcessingWorker(QObject):
    preview_ready = Signal(QImage, QImage)
    progress_changed = Signal(int, int, int)
    status_changed = Signal(str)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        input_path: str | Path,
        output_path: str | Path,
        weights_path: str | Path,
        tracker: str = "bytetrack.yaml",
    ) -> None:
        super().__init__()
        self._input_path = Path(input_path)
        self._output_path = Path(output_path)
        self._weights_path = Path(weights_path)
        self._tracker = tracker
        self._stop_event = threading.Event()

    def request_stop(self) -> None:
        self._stop_event.set()

    @Slot()
    def run(self) -> None:
        temp_path = self._output_path.with_name(
            f".{self._output_path.stem}.{uuid.uuid4().hex}.tmp"
            f"{self._output_path.suffix}"
        )
        try:
            if self._output_path.exists():
                raise FileExistsError(f"Output file already exists: {self._output_path}")

            device = YoloDetector.default_device()
            self.status_changed.emit(
                "Устройство обработки: GPU (CUDA)" if device != "cpu"
                else "Устройство обработки: CPU"
            )
            retry_on_cpu = False
            try:
                result = self._process_on_device(temp_path, device)
            except CudaOutOfMemoryError:
                if device == "cpu":
                    raise
                retry_on_cpu = True

            if retry_on_cpu:
                self.status_changed.emit(
                    "Недостаточно памяти GPU; повторная обработка на CPU. "
                    "Она может занять больше времени."
                )
                gc.collect()
                try:
                    torch.cuda.empty_cache()
                except RuntimeError:
                    pass
                result = self._process_on_device(temp_path, "cpu")

            if result.output_path is None:
                self.finished.emit(result)
                return

            final_path = self._partial_path() if result.partial else self._output_path
            if final_path.exists():
                raise FileExistsError(f"Output file already exists: {final_path}")
            temp_path.replace(final_path)
            self.finished.emit(replace(result, output_path=final_path))
        except Exception as error:
            temp_path.unlink(missing_ok=True)
            message = str(error).strip() or error.__class__.__name__
            self.failed.emit(message)

    def _process_on_device(self, output_path: Path, device: str) -> ProcessingResult:
        detector = YoloDetector(
            self._weights_path,
            device=device,
            tracker=self._tracker,
        )

        def on_frame(
            source: np.ndarray,
            annotated: np.ndarray,
            processed: int,
            unique_tracks: int,
        ) -> None:
            if processed % 3 == 0 or processed == 1:
                self.preview_ready.emit(
                    self._to_qimage(source), self._to_qimage(annotated)
                )

        def on_progress(processed: int, total: int, unique_tracks: int) -> None:
            if processed % 3 == 0 or processed == 1 or processed == total:
                self.progress_changed.emit(processed, total, unique_tracks)

        return VideoProcessor().process(
            self._input_path,
            output_path,
            detector,
            stop_requested=self._stop_event.is_set,
            on_frame=on_frame,
            on_progress=on_progress,
        )

    def _partial_path(self) -> Path:
        return self._output_path.with_name(
            f"{self._output_path.stem}_partial{self._output_path.suffix}"
        )

    @staticmethod
    def _to_qimage(frame: np.ndarray) -> QImage:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        return QImage(
            rgb.data,
            width,
            height,
            channels * width,
            QImage.Format.Format_RGB888,
        ).copy()