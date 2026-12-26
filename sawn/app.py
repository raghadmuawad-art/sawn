"""Dashboard server.

    python -m sawn.app                      # the synthetic clips in samples/
    python -m sawn.app --source my_videos/  # your own folder of clips
    python -m sawn.app --source 0           # a webcam
"""
import argparse
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
from flask import Flask, Response, abort, jsonify, send_from_directory

from .detector import STABLE, IncidentDetector

ROOT = Path(__file__).resolve().parent.parent
ACTIONS = {"confirm": "confirmed", "cancel": "cancelled", "suspend": "in progress"}


def draw(frame, detector, label):
    """Camera overlay: name, clock and the tracked shape."""
    h, w = frame.shape[:2]
    if detector.box:
        x, y, bw, bh = detector.box
        sx, sy = w / 320, h / 180
        colour = (60, 60, 220) if detector.last_alert else (120, 160, 60)
        cv2.rectangle(frame, (int(x * sx), int(y * sy)), (int((x + bw) * sx), int((y + bh) * sy)), colour, 2)
    cv2.putText(frame, label, (14, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 2, cv2.LINE_AA)
    return frame


class Reports:
    """In-memory list of alerts, shared by the camera threads."""

    def __init__(self):
        self.items = []
        self.lock = threading.Lock()

    def add(self, camera, location, alert):
        with self.lock:
            self.items.append({
                "id": len(self.items) + 1, "camera": camera, "location": location, "kind": alert.kind,
                "detail": alert.detail, "time": datetime.now().strftime("%H:%M:%S"), "state": "issued",
            })

    def act(self, report_id, action):
        with self.lock:
            for item in self.items:
                if item["id"] == report_id:
                    item["state"] = ACTIONS[action]
                    return dict(item)
        return None


class Camera(threading.Thread):
    def __init__(self, camera_id, source, reports):
        super().__init__(daemon=True)
        self.camera_id, self.source, self.reports = camera_id, source, reports
        self.location = f"Webcam {source}" if isinstance(source, int) else Path(source).stem.replace("-", " ").capitalize()
        self.status, self.jpeg = STABLE, None

    def run(self):
        while True:
            video = cv2.VideoCapture(self.source if isinstance(self.source, int) else str(self.source))
            if not video.isOpened():
                print(f"Cannot open {self.source}")
                return
            fps = video.get(cv2.CAP_PROP_FPS) or 15
            detector = IncidentDetector(fps)
            started, n = time.monotonic(), 0
            while True:
                ok, frame = video.read()
                if not ok:
                    break
                for alert in detector.process(frame):
                    self.reports.add(self.camera_id, self.location, alert)
                self.status = detector.status
                self.jpeg = cv2.imencode(".jpg", draw(frame, detector, self.location))[1].tobytes()
                n += 1
                if not isinstance(self.source, int):  # play files at normal speed
                    time.sleep(max(0, started + n / fps - time.monotonic()))
            video.release()
            if isinstance(self.source, int):
                return
            time.sleep(20)  # pause before the clip starts again


def create_app(sources, start=True):
    app = Flask(__name__, static_folder=None)
    reports = Reports()
    cameras = [Camera(i, source, reports) for i, source in enumerate(sources)]
    if start:
        for camera in cameras:
            camera.start()

    @app.get("/")
    def home():
        return send_from_directory(ROOT / "web", "index.html")

    @app.get("/<path:name>")
    def files(name):
        return send_from_directory(ROOT / "web", name)

    @app.get("/api/state")
    def state():
        return jsonify(
            cameras=[{"id": c.camera_id, "location": c.location, "status": c.status,
                      "image": f"api/cameras/{c.camera_id}/stream"} for c in cameras],
            reports=reports.items,
        )

    @app.post("/api/reports/<int:report_id>/<action>")
    def act(report_id, action):
        if action not in ACTIONS:
            abort(400)
        return jsonify(reports.act(report_id, action) or abort(404))

    @app.get("/api/cameras/<int:camera_id>/stream")
    def stream(camera_id):
        if camera_id >= len(cameras):
            abort(404)

        def frames():
            while True:
                if cameras[camera_id].jpeg:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + cameras[camera_id].jpeg + b"\r\n"
                time.sleep(0.07)

        return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

    app.reports = reports
    return app


def find_sources(value):
    if value.isdigit():
        return [int(value)]
    path = Path(value)
    if path.is_file():
        return [path]
    return sorted(p for p in path.glob("*") if p.suffix.lower() in {".mp4", ".avi", ".mov"})


def main():
    parser = argparse.ArgumentParser(description="Sawn dashboard")
    parser.add_argument("--source", default=str(ROOT / "samples"), help="folder, video file or webcam number")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    sources = find_sources(args.source)
    if not sources:
        parser.error("No videos found. Run: python tools/make_samples.py")
    print(f"Dashboard: http://127.0.0.1:{args.port}")
    create_app(sources).run(port=args.port, threaded=True)


if __name__ == "__main__":
    main()
