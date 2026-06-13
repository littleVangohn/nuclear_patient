from __future__ import annotations

import threading


INFERENCE_LOCK = threading.RLock()
