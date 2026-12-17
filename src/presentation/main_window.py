from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)

from application.processing_controller import ProcessingController
from infrastructure.video_processor import ProcessingResult
from presentation.video_player import VideoPlayer


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("RoadSight")
        self.resize(1280, 900)
        self._input_path: Path | None = None
        self._output_path: Path | None = None
        self._last_processed_frame: QImage | None = None
        self._controller = ProcessingController(self)
        self._build_ui()
        self._connect_controller()

    def _build_ui(self) -> None:
        self.open_button = QPushButton("Выбрать MP4", self)
        self.output_button = QPushButton("Путь результата", self)
        self.start_button = QPushButton("Начать обработку", self)
        self.stop_button = QPushButton("Остановить", self)
        self.save_frame_button = QPushButton("Сохранить кадр", self)
        self.stop_button.setEnabled(False)

        self.input_label = QLabel("Входное видео не выбрано", self)
        self.output_label = QLabel("Результат не выбран", self)
        self.input_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.output_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        controls = QHBoxLayout()
        for button in (
            self.open_button,
            self.output_button,
            self.start_button,
            self.stop_button,
            self.save_frame_button,
        ):
            controls.addWidget(button)

        source_group = QGroupBox("Исходный материал", self)
        source_layout = QVBoxLayout(source_group)
        self.source_player = VideoPlayer("Воспроизведение исходного видео", source_group)
        self.source_preview = self._make_preview("Исходный кадр появится при обработке")
        source_layout.addWidget(self.source_player, 2)
        source_layout.addWidget(self.source_preview, 1)

        output_group = QGroupBox("Результат обработки", self)
        output_layout = QVBoxLayout(output_group)
        self.output_player = VideoPlayer("Воспроизведение обработанного видео", output_group)
        self.processed_preview = self._make_preview("Размеченный кадр появится при обработке")
        output_layout.addWidget(self.output_player, 2)
        output_layout.addWidget(self.processed_preview, 1)

        videos = QHBoxLayout()
        videos.addWidget(source_group, 1)
        videos.addWidget(output_group, 1)

        self.status_label = QLabel("Готово к обработке", self)
        self.count_label = QLabel("Уникальных ID объектов: 0", self)
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.addLayout(controls)
        layout.addWidget(self.input_label)
        layout.addWidget(self.output_label)
        layout.addLayout(videos, 1)
        layout.addWidget(self.status_label)
        layout.addWidget(self.count_label)
        layout.addWidget(self.progress_bar)
        self.setCentralWidget(central)

        self.open_button.clicked.connect(self._choose_input)
        self.output_button.clicked.connect(self._choose_output)
        self.start_button.clicked.connect(self._start_processing)
        self.stop_button.clicked.connect(self._stop_processing)
        self.save_frame_button.clicked.connect(self._save_processed_frame)

    @staticmethod
    def _make_preview(placeholder: str) -> QLabel:
        label = QLabel(placeholder)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setMinimumSize(320, 180)
        label.setStyleSheet("background: #202426; color: #d7ddda;")
        return label

    def _connect_controller(self) -> None:
        self._controller.preview_ready.connect(self._show_preview)
        self._controller.progress_changed.connect(self._show_progress)
        self._controller.status_changed.connect(self.status_label.setText)
        self._controller.finished.connect(self._processing_finished)
        self._controller.failed.connect(self._processing_failed)
        self._controller.idle.connect(self._set_idle)

    def _choose_input(self) -> None:
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Выберите видео", "", "Видео MP4 (*.mp4)"
        )
        if not file_name:
            return
        self._input_path = Path(file_name)
        self._input_path = self._input_path.resolve()
        self.input_label.setText(f"Вход: {self._input_path}")
        self.source_player.set_source(self._input_path)
        if self._output_path is None:
            self._output_path = self._input_path.with_name(
                f"{self._input_path.stem}_processed.mp4"
            )
            self.output_label.setText(f"Результат: {self._output_path}")

    def _choose_output(self) -> None:
        initial = str(self._output_path) if self._output_path else "processed.mp4"
        file_name, _ = QFileDialog.getSaveFileName(
            self, "Сохранить обработанное видео", initial, "Видео MP4 (*.mp4)"
        )
        if not file_name:
            return
        path = Path(file_name)
        if path.suffix.lower() != ".mp4":
            path = path.with_suffix(".mp4")
        self._output_path = path.resolve()
        self.output_label.setText(f"Результат: {self._output_path}")

    @staticmethod
    def _model_weights_path() -> Path:
        project_root = Path(__file__).resolve().parents[2]
        return project_root / "model" / "exp1" / "best.pt"

    def _start_processing(self) -> None:
        if self._input_path is None or self._output_path is None:
            QMessageBox.warning(self, "RoadSight", "Сначала выберите входное видео.")
            return
        if self._output_path.exists():
            QMessageBox.warning(
                self,
                "RoadSight",
                "Файл результата уже существует. Выберите другой путь, чтобы не перезаписать его.",
            )
            return

        self._last_processed_frame = None
        self.count_label.setText("Уникальных ID объектов: 0")
        self.progress_bar.setValue(0)
        self.status_label.setText("Загрузка модели...")
        self._set_busy()
        self._controller.start(
            self._input_path, self._output_path, self._model_weights_path()
        )

    def _stop_processing(self) -> None:
        self._controller.stop()
        self.stop_button.setEnabled(False)
        self.status_label.setText("Останавливаю после текущего кадра...")

    def _show_preview(self, source: QImage, processed: QImage) -> None:
        self._last_processed_frame = processed
        self._set_image(self.source_preview, source)
        self._set_image(self.processed_preview, processed)

    @staticmethod
    def _set_image(label: QLabel, image: QImage) -> None:
        label.setPixmap(
            QPixmap.fromImage(image).scaled(
                label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def _show_progress(self, processed: int, total: int, unique_tracks: int) -> None:
        self.count_label.setText(f"Уникальных ID объектов: {unique_tracks}")
        if total > 0:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(processed)
        else:
            self.progress_bar.setRange(0, 0)

    def _processing_finished(self, result: ProcessingResult) -> None:
        self.count_label.setText(f"Уникальных ID объектов: {result.unique_tracks}")
        if result.output_path is None:
            self.status_label.setText("Обработка остановлена до первого кадра; файл не создан.")
            return

        self.output_player.set_source(result.output_path)
        if result.partial:
            self.status_label.setText(
                f"Частичный результат сохранён: {result.output_path} "
                f"({result.frames_processed} кадров)"
            )
        else:
            self.status_label.setText(f"Обработка завершена: {result.output_path}")
        if self.progress_bar.maximum() > 0:
            self.progress_bar.setValue(self.progress_bar.maximum())

    def _processing_failed(self, message: str) -> None:
        self.status_label.setText(f"Ошибка обработки: {message}")
        QMessageBox.critical(self, "Ошибка обработки", message)

    def _save_processed_frame(self) -> None:
        if self._last_processed_frame is None:
            QMessageBox.information(self, "RoadSight", "Нет обработанного кадра для сохранения.")
            return
        file_name, _ = QFileDialog.getSaveFileName(
            self, "Сохранить обработанный кадр", "roadsight_frame.png",
            "Изображение PNG (*.png);;Изображение JPEG (*.jpg *.jpeg)",
        )
        if file_name and not self._last_processed_frame.save(file_name):
            QMessageBox.warning(self, "RoadSight", "Не удалось сохранить изображение.")

    def _set_busy(self) -> None:
        self.open_button.setEnabled(False)
        self.output_button.setEnabled(False)
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.save_frame_button.setEnabled(False)

    def _set_idle(self) -> None:
        self.open_button.setEnabled(True)
        self.output_button.setEnabled(True)
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.save_frame_button.setEnabled(self._last_processed_frame is not None)