from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)


class VideoPlayer(QWidget):
    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.player = QMediaPlayer(self)
        self.audio = QAudioOutput(self)
        self.audio.setMuted(True)
        self.player.setAudioOutput(self.audio)

        self.video_widget = QVideoWidget(self)
        self.player.setVideoOutput(self.video_widget)
        self.play_button = QPushButton("Воспроизвести", self)
        self.position_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.error_label = QLabel(self)
        self.error_label.setWordWrap(True)

        controls = QHBoxLayout()
        controls.addWidget(self.play_button)
        controls.addWidget(self.position_slider, 1)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(title, self))
        layout.addWidget(self.video_widget, 1)
        layout.addLayout(controls)
        layout.addWidget(self.error_label)

        self.play_button.clicked.connect(self._toggle_playback)
        self.position_slider.sliderMoved.connect(self.player.setPosition)
        self.player.positionChanged.connect(self.position_slider.setValue)
        self.player.durationChanged.connect(self._set_duration)
        self.player.playbackStateChanged.connect(self._set_play_button)
        self.player.errorOccurred.connect(self._show_error)

    def set_source(self, path: str | Path) -> None:
        self.error_label.clear()
        self.player.stop()
        self.position_slider.setValue(0)
        self.player.setSource(QUrl.fromLocalFile(str(Path(path).resolve())))

    def _toggle_playback(self) -> None:
        if self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()
        else:
            self.player.play()

    def _set_duration(self, duration: int) -> None:
        self.position_slider.setRange(0, duration)

    def _set_play_button(self, state: QMediaPlayer.PlaybackState) -> None:
        text = (
            "Пауза"
            if state == QMediaPlayer.PlaybackState.PlayingState
            else "Воспроизвести"
        )
        self.play_button.setText(text)

    def _show_error(self, error: QMediaPlayer.Error, message: str) -> None:
        if error != QMediaPlayer.Error.NoError:
            self.error_label.setText(
                f"Не удалось воспроизвести видео. Проверьте формат и системные кодеки. {message}"
            )