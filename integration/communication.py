"""Line-delimited JSON IPC channel over an isolated Python subprocess."""

from __future__ import annotations

import json
import queue
import subprocess
import threading
from pathlib import Path
from typing import Any


class SubprocessIpcError(RuntimeError):
    """Raised when the isolated HCD1 subprocess fails or times out."""


class JsonSubprocessChannel:
    """Manages a child Python process communicating via newline-delimited JSON."""

    def __init__(
        self,
        command: list[str],
        cwd: str | Path | None = None,
    ) -> None:
        self._command = command
        self._cwd = str(cwd) if cwd is not None else None
        self._proc: subprocess.Popen[str] | None = None
        self._stdout_queue: queue.Queue[str | None] = queue.Queue()
        self._stderr_lines: list[str] = []
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def stderr_tail(self) -> str:
        return "\n".join(self._stderr_lines[-20:])

    def start(self) -> None:
        if self.is_running:
            return
        self._stdout_queue = queue.Queue()
        self._stderr_lines = []
        self._proc = subprocess.Popen(
            self._command,
            cwd=self._cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

    def _read_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            for line in self._proc.stdout:
                self._stdout_queue.put(line)
        finally:
            self._stdout_queue.put(None)

    def _read_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        for line in self._proc.stderr:
            self._stderr_lines.append(line.rstrip())

    def send_request(self, payload: dict[str, Any], timeout_s: float = 5.0) -> dict[str, Any]:
        with self._lock:
            if not self.is_running or self._proc is None or self._proc.stdin is None:
                raise SubprocessIpcError("HCD1 subprocess is not running.")
            try:
                self._proc.stdin.write(json.dumps(payload) + "\n")
                self._proc.stdin.flush()
            except OSError as exc:
                raise SubprocessIpcError(f"Failed to write to HCD1 subprocess: {exc}") from exc

            try:
                line = self._stdout_queue.get(timeout=timeout_s)
            except queue.Empty as exc:
                raise SubprocessIpcError(
                    f"Timed out waiting for HCD1 subprocess response ({timeout_s:.1f}s)."
                ) from exc

            if line is None:
                tail = self.stderr_tail
                raise SubprocessIpcError(
                    f"HCD1 subprocess exited unexpectedly. {tail}".strip()
                )

            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SubprocessIpcError(
                    f"Invalid JSON from HCD1 subprocess: {line!r}"
                ) from exc

            if not isinstance(data, dict):
                raise SubprocessIpcError("HCD1 subprocess response must be a JSON object.")
            return data

    def stop(self) -> None:
        if self._proc is None:
            return
        try:
            if self.is_running and self._proc.stdin is not None:
                try:
                    self._proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                    self._proc.stdin.flush()
                except OSError:
                    pass
                self._proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        finally:
            self._proc = None
