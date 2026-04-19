import os
import time
import datetime
import config


class AlertLogger:
    def __init__(self):
        if config.ENABLE_ALERTS:
            os.makedirs("output", exist_ok=True)
            self._f = open(config.ALERT_LOG_PATH, "a")
        else:
            self._f = None

    def face_detected(self, frame_id: int, count: int):
        if not config.UNKNOWN_FACE_ALERT or not self._f:
            return
        self._write(f"frame={frame_id}: {count} face(s) detected")

    def intrusion(self, frame_id: int, class_name: str, track_id: int):
        if not self._f:
            return
        self._write(f"frame={frame_id}: {class_name} (track #{track_id})")

    def close(self):
        if self._f:
            self._f.close()

    def _write(self, msg: str):
        line = f"[{_ts()}] ALERT {msg}\n"
        self._f.write(line)
        print(line.strip())


class FPSMeter:
    def __init__(self):
        self._prev = time.time()
        self._fps = 0.0
        self._alpha = 0.9   # EMA smoothing factor

    def tick(self) -> float:
        now = time.time()
        inst = 1.0 / max(now - self._prev, 1e-6)
        self._fps = self._alpha * self._fps + (1 - self._alpha) * inst
        self._prev = now
        return self._fps

    @property
    def fps(self) -> float:
        return self._fps


def _ts() -> str:
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
