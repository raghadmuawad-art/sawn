"""Build web/demo/ so the dashboard also works as a static page (GitHub Pages).

The real detector runs here; the page only replays what it found.
"""
import json
import sys
from pathlib import Path

import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sawn.app import draw  # noqa: E402
from sawn.detector import analyse  # noqa: E402

out = ROOT / "web" / "demo"
out.mkdir(parents=True, exist_ok=True)
cameras = []
for i, path in enumerate(sorted((ROOT / "samples").glob("*.mp4"))):
    location = path.stem.replace("-", " ").capitalize()
    images, alerts = [], []
    for n, (frame, detector, new) in enumerate(analyse(path)):
        alerts += [{"kind": a.kind, "at": a.time, "detail": a.detail} for a in new]
        if n % 2 == 0:
            view = cv2.resize(draw(frame, detector, location), (480, 270), interpolation=cv2.INTER_AREA)
            images.append(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)))
    images[0].save(out / f"{path.stem}.webp", save_all=True, append_images=images[1:],
                   duration=133, loop=1, quality=45, method=4)
    cameras.append({"id": i, "location": location, "image": f"demo/{path.stem}.webp", "alerts": alerts})
(out / "demo.json").write_text(json.dumps(cameras, indent=2))
print(json.dumps(cameras, indent=2))
