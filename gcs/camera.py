"""Local webcam preview adapter for the desktop Ground Control Station."""

from __future__ import annotations

import time
from datetime import datetime, timezone

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QImage
from PySide6.QtMultimedia import (
    QCamera,
    QCameraDevice,
    QMediaCaptureSession,
    QMediaDevices,
    QVideoFrame,
    QVideoSink,
)


class LocalWebcamCapture(QObject):
    """Asynchronous webcam preview; does not inject frames into flight control."""

    frame_ready = Signal(QImage, str, int, int, float)
    status_changed = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._camera: QCamera | None = None
        self._session: QMediaCaptureSession | None = None
        self._sink: QVideoSink | None = None
        self._last_frame_time: float | None = None
        self._frame_rate = 0.0

    @staticmethod
    def available_devices() -> tuple[QCameraDevice, ...]:
        """Enumerate local camera devices without opening or capturing them."""
        return tuple(QMediaDevices.videoInputs())

    def start(self, device_id_hex: str) -> None:
        """Start the selected camera, reporting missing devices and errors."""
        self.stop()
        device = next(
            (
                candidate
                for candidate in self.available_devices()
                if bytes(candidate.id()).hex() == device_id_hex
            ),
            None,
        )
        if device is None:
            self.status_changed.emit("ERROR: selected camera is unavailable")
            return

        camera = QCamera(device, self)
        session = QMediaCaptureSession(self)
        sink = QVideoSink(self)
        session.setCamera(camera)
        session.setVideoSink(sink)
        camera.errorOccurred.connect(self._on_camera_error)
        camera.activeChanged.connect(self._on_active_changed)
        sink.videoFrameChanged.connect(self._on_video_frame)
        self._camera = camera
        self._session = session
        self._sink = sink
        self._last_frame_time = None
        self._frame_rate = 0.0
        self.status_changed.emit(f"INITIALIZING: {device.description()}")
        camera.start()

    def stop(self) -> None:
        """Stop capture and clear device objects so stale frames are not displayed."""
        camera = self._camera
        self._camera = None
        self._session = None
        self._sink = None
        self._last_frame_time = None
        self._frame_rate = 0.0
        if camera is not None:
            camera.stop()
            camera.deleteLater()

    def _on_active_changed(self, active: bool) -> None:
        if self._camera is None or self.sender() is not self._camera:
            return
        state = "CONNECTED" if active else "DISCONNECTED"
        self.status_changed.emit(f"{state}: {self._camera.cameraDevice().description()}")

    def _on_camera_error(self, _error: QCamera.Error, message: str) -> None:
        camera = self._camera
        if camera is None or self.sender() is not camera:
            return
        detail = message or camera.errorString()
        self.status_changed.emit(f"ERROR: {detail}")

    def _on_video_frame(self, frame: QVideoFrame) -> None:
        if (
            self._camera is None
            or self.sender() is not self._sink
            or not frame.isValid()
        ):
            return
        image = frame.toImage()
        if image.isNull():
            self.status_changed.emit("ERROR: camera produced an invalid image frame")
            return
        now = time.perf_counter()
        if self._last_frame_time is not None:
            delta = now - self._last_frame_time
            if delta > 0.0:
                self._frame_rate = 1.0 / delta
        self._last_frame_time = now
        timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        copied = image.convertToFormat(QImage.Format.Format_RGB888).copy()
        self.frame_ready.emit(
            copied,
            timestamp,
            copied.width(),
            copied.height(),
            self._frame_rate,
        )
