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


class StubVideoWriter:
    def __init__(self, opened: bool) -> None:
        self.opened = opened
        self.released = False
        self.frames_written = 0

    def isOpened(self) -> bool:
        return self.opened

    def write(self, frame: np.ndarray) -> None:
        self.frames_written += 1

    def release(self) -> None:
        self.released = True


def install_video_writers(monkeypatch, opened_states: list[bool]):
    attempts: list[str] = []
    writers: list[StubVideoWriter] = []
    monkeypatch.setattr(
        cv2, "VideoWriter_fourcc", lambda *codec: "".join(codec)
    )

    def create_writer(path, codec: str, fps: float, frame_size: tuple[int, int]):
        attempts.append(codec)
        writer = StubVideoWriter(opened_states[len(attempts) - 1])
        writers.append(writer)
        return writer

    monkeypatch.setattr(cv2, "VideoWriter", create_writer)
    return attempts, writers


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


def test_uses_avc1_when_writer_opens(tmp_path: Path, monkeypatch) -> None:
    input_path = tmp_path / "input.mp4"
    output_path = tmp_path / "processed.mp4"
    make_video(input_path)
    attempts, writers = install_video_writers(monkeypatch, [True])

    result = VideoProcessor().process(input_path, output_path, FakeDetector([[]] * 4))

    assert result.frames_processed == 4
    assert attempts == ["avc1"]
    assert writers[0].frames_written == 4
    assert writers[0].released


def test_falls_back_to_mp4v_when_avc1_does_not_open(
    tmp_path: Path, monkeypatch
) -> None:
    input_path = tmp_path / "input.mp4"
    output_path = tmp_path / "processed.mp4"
    make_video(input_path)
    attempts, writers = install_video_writers(monkeypatch, [False, True])

    result = VideoProcessor().process(input_path, output_path, FakeDetector([[]] * 4))

    assert result.frames_processed == 4
    assert attempts == ["avc1", "mp4v"]
    assert writers[0].released
    assert writers[1].frames_written == 4
    assert writers[1].released


def test_reports_when_both_video_codecs_are_unavailable(
    tmp_path: Path, monkeypatch
) -> None:
    input_path = tmp_path / "input.mp4"
    output_path = tmp_path / "processed.mp4"
    make_video(input_path)
    attempts, writers = install_video_writers(monkeypatch, [False, False])

    with pytest.raises(VideoProcessingError, match="avc1 or mp4v"):
        VideoProcessor().process(input_path, output_path, FakeDetector([[]] * 4))

    assert attempts == ["avc1", "mp4v"]
    assert all(writer.released for writer in writers)
    assert not output_path.exists()