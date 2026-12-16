from pathlib import Path

import torch

from application.processing_worker import ProcessingWorker
from infrastructure.video_processor import ProcessingResult
from infrastructure.yolo_detector import CudaOutOfMemoryError, YoloDetector


def test_cuda_oom_retries_once_on_cpu(tmp_path: Path, monkeypatch) -> None:
    output_path = tmp_path / "processed.mp4"
    worker = ProcessingWorker("input.mp4", output_path, "best.pt")
    devices: list[str] = []

    def process_on_device(path: Path, device: str) -> ProcessingResult:
        devices.append(device)
        if device != "cpu":
            raise CudaOutOfMemoryError("CUDA out of memory")
        path.write_bytes(b"video")
        return ProcessingResult(path, 3, 2, False)

    monkeypatch.setattr(worker, "_process_on_device", process_on_device)
    monkeypatch.setattr(YoloDetector, "default_device", staticmethod(lambda: "0"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    results: list[ProcessingResult] = []
    errors: list[str] = []
    worker.finished.connect(results.append)
    worker.failed.connect(errors.append)

    worker.run()

    assert devices == ["0", "cpu"]
    assert not errors
    assert len(results) == 1
    assert results[0].output_path == output_path
    assert output_path.read_bytes() == b"video"