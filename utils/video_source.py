from __future__ import annotations
import threading
import time
import cv2
import numpy as np


class VideoSource:
    _BACKENDS = {
        "dshow": cv2.CAP_DSHOW,
        "msmf": cv2.CAP_MSMF,
        "any": cv2.CAP_ANY,
    }

    def __init__(
        self,
        source_type: str = "usb",
        source_uri: str = "0",
        resolution: tuple = (1280, 720),
        fps: int | float | None = None,
        backend: str = "dshow",
        fourcc: str | None = None,
        buffer_size: int | None = 1,
        enhancement: dict | None = None,
        threaded_capture: bool = False,
        max_stale_frame_s: float = 1.5,
    ):
        self.source_type = source_type
        self.source_uri = source_uri
        self.configured_source_uri = source_uri
        self.resolution = resolution
        self.fps = fps
        self.backend = backend
        self.fourcc = fourcc
        self.buffer_size = buffer_size
        self.enhancement = enhancement or {}
        self.threaded_capture = threaded_capture
        self.max_stale_frame_s = float(max_stale_frame_s)
        self._failed_reads = 0
        self._actual_backend = str(backend).lower()
        self._cap = None
        self._latest_frame = None
        self._latest_ts = 0.0
        self._latest_seq = 0
        self._last_read_seq = 0
        self._frame_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._reopen_event = threading.Event()
        self._thread = None
        self._open()
        if self.threaded_capture and self.source_type == "usb":
            self._thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._thread.start()

    def _open(self):
        if self.source_type == "usb":
            requested_backend = str(self.backend).lower()
            backend_names = [requested_backend] + [name for name in ("dshow", "msmf", "any") if name != requested_backend]
            try:
                requested_idx = int(self.source_uri)
            except ValueError:
                requested_idx = 0
            candidates = [requested_idx] + [idx for idx in range(4) if idx != requested_idx]
            self._cap = None
            for backend_name in backend_names:
                for idx in candidates:
                    cap = self._try_open_usb(idx, backend_name)
                    if cap is not None:
                        self._cap = cap
                        self.source_uri = str(idx)
                        self._actual_backend = backend_name
                        break
                if self._cap is not None:
                    break
        elif self.source_type == "rtsp":
            self._cap = cv2.VideoCapture(self.source_uri)
            self._actual_backend = "stream"
        elif self.source_type == "file":
            self._cap = cv2.VideoCapture(self.source_uri)
            self._actual_backend = "file"
        else:
            raise ValueError(f"Unsupported source type: {self.source_type}")

        if self._cap and self._cap.isOpened():
            self._configure_capture(self._cap)

    def _configure_capture(self, cap):
        if self.fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc[:4]))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
        if self.fps:
            cap.set(cv2.CAP_PROP_FPS, float(self.fps))
        if self.buffer_size is not None:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, int(self.buffer_size))

    def _try_open_usb(self, idx: int, backend_name: str):
        backend_id = self._BACKENDS.get(backend_name, cv2.CAP_ANY)
        cap = cv2.VideoCapture(idx, backend_id)
        if not cap.isOpened():
            cap.release()
            return None
        self._configure_capture(cap)
        ret, frame = self._warmup_read(cap)
        if not ret or frame is None:
            cap.release()
            return None
        return cap

    def _warmup_read(self, cap):
        ret, frame = False, None
        for _ in range(3):
            ret, frame = cap.read()
            if ret and frame is not None:
                return ret, frame
            time.sleep(0.02)
        return ret, frame

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.threaded_capture and self.source_type == "usb":
            deadline = time.time() + 0.08
            while time.time() < deadline:
                with self._frame_lock:
                    has_new_frame = self._latest_frame is not None and self._latest_seq != self._last_read_seq
                if has_new_frame:
                    break
                time.sleep(0.005)
            with self._frame_lock:
                frame = None if self._latest_frame is None else self._latest_frame.copy()
                latest_age = time.time() - self._latest_ts if self._latest_ts else None
                self._last_read_seq = self._latest_seq
            if latest_age is not None and latest_age > self.max_stale_frame_s:
                self._reopen_event.set()
                return False, None
            return (frame is not None), frame

        return self._read_from_cap()

    def _read_from_cap(self) -> tuple[bool, np.ndarray | None]:
        if self._cap is None or not self._cap.isOpened():
            self.reopen()
            return False, None
        ret, frame = self._cap.read()
        if not ret and self.source_type == "file":
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self._cap.read()
        if not ret or frame is None:
            self._failed_reads += 1
            if self._failed_reads >= 30:
                self.reopen()
            return False, None
        self._failed_reads = 0
        if ret and frame is not None:
            frame = self._enhance_frame(frame)
        return ret, frame

    def _capture_loop(self):
        interval = 1.0 / max(1.0, float(self.fps or 30))
        while not self._stop_event.is_set():
            if self._reopen_event.is_set():
                self._reopen_event.clear()
                self.reopen()
                time.sleep(0.05)
                continue
            ret, frame = self._read_from_cap()
            if ret and frame is not None:
                with self._frame_lock:
                    self._latest_frame = frame
                    self._latest_ts = time.time()
                    self._latest_seq += 1
            else:
                time.sleep(0.05)
                continue
            time.sleep(min(interval, 0.03))

    def _enhance_frame(self, frame: np.ndarray) -> np.ndarray:
        if not self.enhancement.get("enabled", False):
            return frame

        original = frame
        strength = float(self.enhancement.get("strength", 1.0))
        if self.enhancement.get("adaptive", True):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            median = float(np.percentile(gray, 50))
            target = float(self.enhancement.get("target_median", 70.0))
            low = float(self.enhancement.get("low_median", 20.0))
            if target > low:
                strength *= max(0.0, min(1.0, (target - median) / (target - low)))

        if strength <= 0.01:
            return frame

        alpha = float(self.enhancement.get("contrast", 1.0))
        beta = float(self.enhancement.get("brightness", 0.0))
        gamma = float(self.enhancement.get("gamma", 1.0))
        clahe_clip = float(self.enhancement.get("clahe_clip", 0.0))

        enhanced = frame
        if alpha != 1.0 or beta != 0.0:
            enhanced = cv2.convertScaleAbs(enhanced, alpha=alpha, beta=beta)

        if gamma > 0 and gamma != 1.0:
            table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype("uint8")
            enhanced = cv2.LUT(enhanced, table)

        if clahe_clip > 0:
            lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
            l_channel, a_channel, b_channel = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
            l_channel = clahe.apply(l_channel)
            enhanced = cv2.cvtColor(cv2.merge((l_channel, a_channel, b_channel)), cv2.COLOR_LAB2BGR)

        strength = max(0.0, min(1.0, strength))
        if strength < 1.0:
            enhanced = cv2.addWeighted(enhanced, strength, original, 1.0 - strength, 0)
        return enhanced

    def release(self):
        self._stop_event.set()
        if self._cap:
            self._cap.release()
            self._cap = None

    def reopen(self):
        if self._cap:
            self._cap.release()
            self._cap = None
        self._failed_reads = 0
        self._open()

    @property
    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    @property
    def status(self) -> dict:
        if not self.is_opened:
            return {"opened": False}
        fourcc = int(self._cap.get(cv2.CAP_PROP_FOURCC))
        fourcc_text = "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4)).strip()
        return {
            "opened": True,
            "source_type": self.source_type,
            "source_uri": self.source_uri,
            "configured_source_uri": self.configured_source_uri,
            "backend": self._actual_backend,
            "configured_backend": self.backend,
            "width": int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": self._cap.get(cv2.CAP_PROP_FPS),
            "fourcc": fourcc_text,
            "enhancement": bool(self.enhancement.get("enabled", False)),
            "threaded_capture": self.threaded_capture,
            "max_stale_frame_s": self.max_stale_frame_s,
            "latest_frame_age_s": round(max(0.0, time.time() - self._latest_ts), 3) if self._latest_ts else None,
            "failed_reads": self._failed_reads,
        }
