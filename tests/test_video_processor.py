from pathlib import Path

import cv2
import numpy as np
import pytest

from infrastructure.video_processor import (
    Detection,
    VideoProcessingError,
    VideoProcessor,
)


class FakeDetector:
    def __init__(self, frames: list[list[int | None]]) -> None:
        self._frames = iter(frames)

    def track(self, frame: np.ndarray) -> list[Detection]:
        return [
            Detection(2, 2, 14, 14, 0.9, "pothole", track_id)
            for track_id in next(self._frames)
        ]


def make_video(path: Path, frame_count: int = 4) -> None:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 24)
    )
    if not writer.isOpened():
        pytest.skip("OpenCV mp4v encoder is unavailable")
    for frame_index in range(frame_count):
        frame = np.full((24, 32, 3), frame_index * 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_counts_unique_track_ids(tmp_path: Path) -> None:
    input_path = tmp_path / "input.mp4"
    output_path = tmp_path / "processed.mp4"
    make_video(input_path)

    result = VideoProcessor(output_codec="mp4v").process(
        input_path,
        output_path,
        FakeDetector([[4], [4, 5], [5, None], []]),
    )

    assert result.frames_processed == 4
    assert result.unique_tracks == 2
    assert not result.partial
    assert output_path.is_file()


def test_stop_keeps_partial_video_and_count(tmp_path: Path) -> None:
    input_path = tmp_path / "input.mp4"
    output_path = tmp_path / "processed_partial.mp4"
    make_video(input_path)
    stop = False

    def on_frame(
        source: np.ndarray, annotated: np.ndarray, processed: int, count: int
    ) -> None:
        nonlocal stop
        if processed == 2:
            stop = True

    result = VideoProcessor(output_codec="mp4v").process(
        input_path,
        output_path,
        FakeDetector([[7], [7, 8], [8], [9]]),
        stop_requested=lambda: stop,
        on_frame=on_frame,
    )

    assert result.frames_processed == 2
    assert result.unique_tracks == 2
    assert result.partial
    assert output_path.is_file()


def test_reports_unavailable_h264_writer(tmp_path: Path, monkeypatch) -> None:
    input_path = tmp_path / "input.mp4"
    output_path = tmp_path / "processed.mp4"
    make_video(input_path)

    class ClosedWriter:
        def isOpened(self) -> bool:
            return False

        def release(self) -> None:
            pass

    monkeypatch.setattr(cv2, "VideoWriter", lambda *args: ClosedWriter())

    with pytest.raises(VideoProcessingError, match="cannot write MP4/H.264"):
        VideoProcessor().process(input_path, output_path, FakeDetector([[]]))

    assert not output_path.exists()