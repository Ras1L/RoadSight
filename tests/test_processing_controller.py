from PySide6.QtGui import QImage

from application.processing_controller import ProcessingController
from application.processing_worker import ProcessingWorker


def test_controller_accepts_worker_qimage_preview_signal(qtbot) -> None:
    controller = ProcessingController()
    worker = ProcessingWorker("input.mp4", "output.mp4", "weights.pt")
    previews: list[tuple[QImage, QImage]] = []
    controller.preview_ready.connect(lambda first, second: previews.append((first, second)))
    worker.preview_ready.connect(controller.preview_ready)

    frame = QImage(1, 1, QImage.Format.Format_RGB32)
    with qtbot.waitSignal(controller.preview_ready, timeout=1000):
        worker.preview_ready.emit(frame, frame)

    assert len(previews) == 1
    assert all(isinstance(image, QImage) for image in previews[0])