import cv2
import threading
from flask import Blueprint, Response

stream_bp = Blueprint("stream", __name__)

_frame_buffer = None
_raw_frame_buffer = None
_frame_lock = threading.Lock()
_frame_event = threading.Event()


def _encode_jpeg(frame, width_limit=960, quality=80):
    h, w = frame.shape[:2]
    if w > width_limit:
        scale = width_limit / w
        frame = cv2.resize(frame, (width_limit, int(h * scale)), interpolation=cv2.INTER_LINEAR)
    _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buffer.tobytes()


def update_raw_frame(frame):
    global _raw_frame_buffer
    with _frame_lock:
        _raw_frame_buffer = _encode_jpeg(frame, width_limit=1280, quality=84)


def update_frame(frame):
    global _frame_buffer
    with _frame_lock:
        _frame_buffer = _encode_jpeg(frame, width_limit=960, quality=72)
    _frame_event.set()


def generate_mjpeg(raw=False):
    while True:
        _frame_event.wait(timeout=0.1)
        _frame_event.clear()
        with _frame_lock:
            frame = _raw_frame_buffer if raw else _frame_buffer
        if frame is not None:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            )


@stream_bp.route("/video_feed")
def video_feed():
    return Response(
        generate_mjpeg(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@stream_bp.route("/raw_video_feed")
def raw_video_feed():
    return Response(
        generate_mjpeg(raw=True),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@stream_bp.route("/camera_snapshot")
def camera_snapshot():
    with _frame_lock:
        frame = _raw_frame_buffer or _frame_buffer
    if frame is None:
        return Response("No camera frame available", status=503)
    return Response(frame, mimetype="image/jpeg")
