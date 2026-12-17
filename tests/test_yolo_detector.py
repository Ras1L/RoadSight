import numpy as np
import pytest
import torch

from infrastructure.yolo_detector import CudaOutOfMemoryError, YoloDetector


class FakeBoxes:
    xyxy = torch.tensor(
        [[1.0, 2.0, 10.0, 12.0], [3.0, 4.0, 13.0, 14.0], [5.0, 6.0, 15.0, 16.0]]
    )
    conf = torch.tensor([0.91, 0.82, 0.73])
    cls = torch.tensor([0.0, 1.0, 2.0])
    id = torch.tensor([6.0, 7.0, 8.0])

    def __len__(self) -> int:
        return len(self.xyxy)


class FakeResult:
    boxes = FakeBoxes()
    names = {0: "line", 1: "block", 2: "pit"}


class FakeModel:
    def __init__(self) -> None:
        self.options: dict[str, object] = {}

    def track(self, frame: np.ndarray, **options: object) -> list[FakeResult]:
        self.options = options
        return [FakeResult()]


def test_uses_persistent_ultralytics_tracking() -> None:
    model = FakeModel()
    detector = YoloDetector("unused.pt", model=model, device="cpu")

    detections = detector.track(np.zeros((16, 16, 3), dtype=np.uint8))

    assert model.options["persist"] is True
    assert model.options["tracker"] == "bytetrack.yaml"
    assert [item.track_id for item in detections] == [6, 7, 8]
    assert [item.class_name for item in detections] == ["line", "block", "pit"]


def test_loads_the_requested_checkpoint(tmp_path, monkeypatch) -> None:
    weights_path = tmp_path / "exp1" / "best.pt"
    weights_path.parent.mkdir()
    weights_path.touch()
    loaded_paths: list[str] = []

    class FakeYOLO:
        def __init__(self, path: str) -> None:
            loaded_paths.append(path)

    monkeypatch.setattr("infrastructure.yolo_detector.YOLO", FakeYOLO)

    YoloDetector(weights_path, device="cpu")

    assert loaded_paths == [str(weights_path)]


def test_reports_missing_checkpoint(tmp_path) -> None:
    weights_path = tmp_path / "exp1" / "best.pt"

    with pytest.raises(FileNotFoundError, match="YOLO weights not found"):
        YoloDetector(weights_path, device="cpu")


def test_converts_cuda_oom_to_fallback_error() -> None:
    class OutOfMemoryModel:
        def track(self, frame: np.ndarray, **options: object) -> list[FakeResult]:
            raise RuntimeError("CUDA out of memory")

    detector = YoloDetector("unused.pt", model=OutOfMemoryModel(), device="0")

    with pytest.raises(CudaOutOfMemoryError):
        detector.track(np.zeros((16, 16, 3), dtype=np.uint8))