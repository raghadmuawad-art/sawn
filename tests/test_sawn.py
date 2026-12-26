import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sawn.app import create_app  # noqa: E402
from sawn.detector import Alert, analyse  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def samples():
    subprocess.run([sys.executable, str(ROOT / "tools" / "make_samples.py")], check=True)


def alerts(name):
    return [a for _, _, new in analyse(ROOT / "samples" / f"{name}.mp4") for a in new]


@pytest.mark.parametrize("name", ["second-hallway", "classroom-4", "library"])
def test_normal_activity_is_stable(name):
    assert alerts(name) == []


@pytest.mark.parametrize("name, kind, earliest", [("back-stairs", "fall", 5.0), ("classroom-6", "agitation", 4.0)])
def test_incidents_raise_one_alert(name, kind, earliest):
    found = alerts(name)
    assert [a.kind for a in found] == [kind]
    assert earliest <= found[0].time <= earliest + 2.5


def test_missing_video_is_reported():
    with pytest.raises(FileNotFoundError):
        list(analyse("nope.mp4"))


def test_report_actions():
    app = create_app([], start=False)
    app.reports.add(0, "Back stairs", Alert("fall", 1.0, "test"))
    client = app.test_client()
    assert client.get("/api/state").json["reports"][0]["state"] == "issued"
    assert client.post("/api/reports/1/confirm").json["state"] == "confirmed"
    assert client.post("/api/reports/1/explode").status_code == 400
    assert client.post("/api/reports/9/cancel").status_code == 404
