from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_name: str
    track_id: int | None


class FrameDetector(Protocol):
    def track(self, frame: np.ndarray) -> list[Detection]: ...


@dataclass(frozen=True)
class ProcessingResult:
    output_path: Path | None
    frames_processed: int
    unique_tracks: int
    partial: bool


class VideoProcessingError(Exception):
    pass


class VideoProcessor:
    def __init__(self, output_codec: str = "avc1") -> None:
        if len(output_codec) != 4:
            raise ValueError("Video codec must be a four-character code")
        self._output_codec = output_codec

    def process(
        self,
        input_path: str | Path,
        output_path: str | Path,
        detector: FrameDetector,
        *,
        stop_requested: Callable[[], bool] = lambda: False,
        on_frame: Callable[[np.ndarray, np.ndarray, int, int], None] | None = None,
        on_progress: Callable[[int, int, int], None] | None = None,
    ) -> ProcessingResult:
        input_file = Path(input_path)
        output_file = Path(output_path)
        if output_file.exists():
            raise FileExistsError(f"Output file already exists: {output_file}")

        capture = cv2.VideoCapture(str(input_file))
        if not capture.isOpened():
            capture.release()
            raise VideoProcessingError(f"Cannot open input video: {input_file}")

        writer: cv2.VideoWriter | None = None
        frames_processed = 0
        track_ids: set[int] = set()
        completed = False
        stopped = False
        failed = False
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not fps or not np.isfinite(fps) or fps <= 0:
            fps = 25.0
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames < 1:
            total_frames = 0

        try:
            while True:
                if stop_requested():
                    stopped = True
                    break

                has_frame, frame = capture.read()
                if not has_frame:
                    completed = True
                    break

                if writer is None:
                    output_file.parent.mkdir(parents=True, exist_ok=True)
                    height, width = frame.shape[:2]
                    writer = self._open_writer(
                        output_file, float(fps), (width, height)
                    )

                detections = detector.track(frame)
                annotated = frame.copy()
                for detection in detections:
                    self._draw_detection(annotated, detection)
                    if detection.track_id is not None:
                        track_ids.add(detection.track_id)

                writer.write(annotated)
                frames_processed += 1
                if on_frame is not None:
                    on_frame(frame.copy(), annotated.copy(), frames_processed, len(track_ids))
                if on_progress is not None:
                    on_progress(frames_processed, total_frames, len(track_ids))

            if stopped and frames_processed == 0:
                return ProcessingResult(None, 0, 0, True)
            if completed and frames_processed == 0:
                raise VideoProcessingError("Input video contains no readable frames")
            return ProcessingResult(
                output_file,
                frames_processed,
                len(track_ids),
                partial=stopped,
            )
        except Exception:
            failed = True
            raise
        finally:
            capture.release()
            if writer is not None:
                writer.release()
            if failed:
                try:
                    output_file.unlink(missing_ok=True)
                except OSError:
                    pass

    def _open_writer(
        self, output_file: Path, fps: float, frame_size: tuple[int, int]
    ) -> cv2.VideoWriter:
        codecs = [self._output_codec]
        if self._output_codec == "avc1":
            codecs.append("mp4v")

        for codec in codecs:
            writer: cv2.VideoWriter | None = None
            try:
                fourcc = cv2.VideoWriter_fourcc(*codec)
                writer = cv2.VideoWriter(
                    str(output_file), fourcc, fps, frame_size
                )
                if writer.isOpened():
                    return writer
            except cv2.error:
                pass
            if writer is not None:
                writer.release()

        if self._output_codec == "avc1":
            raise VideoProcessingError(
                f"OpenCV could not open a video writer using either codec "
                f"avc1 or mp4v: {output_file}"
            )
        raise VideoProcessingError(
            f"Cannot create output video with codec {self._output_codec}: "
            f"{output_file}"
        )

    @staticmethod
    def _draw_detection(frame: np.ndarray, detection: Detection) -> None:
        height, width = frame.shape[:2]
        x1 = max(0, min(width - 1, round(detection.x1)))
        y1 = max(0, min(height - 1, round(detection.y1)))
        x2 = max(0, min(width - 1, round(detection.x2)))
        y2 = max(0, min(height - 1, round(detection.y2)))
        cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 220, 40), 2)
        identity = f" #{detection.track_id}" if detection.track_id is not None else ""
        label = f"{detection.class_name}{identity} {detection.confidence:.2f}"
        cv2.putText(
            frame,
            label,
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (40, 220, 40),
            1,
            cv2.LINE_AA,
        )