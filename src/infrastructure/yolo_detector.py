from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics import YOLO

from infrastructure.video_processor import Detection


class CudaOutOfMemoryError(RuntimeError):
    pass


class YoloDetector:
    def __init__(
        self,
        weights_path: str | Path,
        *,
        device: str | int | None = None,
        tracker: str = "bytetrack.yaml",
        model: Any | None = None,
    ) -> None:
        self.device = device if device is not None else self.default_device()
        self.tracker = tracker
        if model is not None:
            self._model = model
            return

        weights = Path(weights_path)
        if not weights.is_file():
            raise FileNotFoundError(f"YOLO weights not found: {weights}")
        self._model = YOLO(str(weights))

    @staticmethod
    def default_device() -> str:
        return "0" if torch.cuda.is_available() else "cpu"

    def track(self, frame: np.ndarray) -> list[Detection]:
        try:
            results = self._model.track(
                frame,
                persist=True,
                tracker=self.tracker,
                device=self.device,
                verbose=False,
            )
        except RuntimeError as error:
            if self.device != "cpu" and "cuda out of memory" in str(error).lower():
                raise CudaOutOfMemoryError(str(error)) from error
            raise

        if not results:
            return []

        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        coordinates = boxes.xyxy.detach().cpu().tolist()
        confidences = boxes.conf.detach().cpu().tolist()
        class_ids = boxes.cls.detach().cpu().tolist()
        identities = (
            boxes.id.detach().cpu().tolist() if boxes.id is not None else [None] * len(boxes)
        )
        names = result.names

        return [
            Detection(
                x1=coordinates[index][0],
                y1=coordinates[index][1],
                x2=coordinates[index][2],
                y2=coordinates[index][3],
                confidence=confidences[index],
                class_name=str(names[int(class_id)]),
                track_id=int(identity) if identity is not None else None,
            )
            for index, (class_id, identity) in enumerate(zip(class_ids, identities))
        ]