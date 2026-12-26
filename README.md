# Sawn | صون

**A camera-based emergency alert system: it watches for incidents, flags the location, and lets an operator confirm or cancel the alert.**

> صون: نظام إنذار ذكي يراقب الكاميرات، يكتشف الحالات الخطرة مثل السقوط أو العراك، ويعرض الموقع والوقت للمشغّل عشان يأكد البلاغ أو يلغيه.

**[See the recorded demo](https://raghadmuawad-art.github.io/sawn/)**: the first alert appears after about 4 seconds.

![Alert](docs/alert.png)

## Background
Sawn was our team's entry to **AthkaU (أذكى U)**, the national AI competition for university students run by SDAIA with Microsoft, where we represented the Arab Open University (2024/25). Our submission was the concept, the UI/UX design, a pitch deck and a demo video.

**About this code:** it is a new, small implementation of that idea, written in December 2026. It is not the code from the competition. It was written with the help of an AI assistant (Claude).

## What it does
- Learns the empty scene of a fixed camera, then follows moving shapes
- **Fall:** someone who was upright goes down and stays down for 1.5 seconds
- **Agitation:** movement goes in many directions at once for a full second, as in a struggle
- Shows every camera with its location and status, and opens an alert when a status turns *Unstable*
- The operator can **Confirm**, **Suspend**, **Cancel** or **Skip**, and reports are filed by state

## Run it
```bash
pip install -r requirements.txt
python tools/make_samples.py     # creates five synthetic clips
python -m sawn.app               # open http://127.0.0.1:5000
```
Use your own videos with `--source folder/`, or a webcam with `--source 0`.

```bash
python -m pytest                 # tests
python tools/export_demo.py      # rebuilds the static demo in web/demo
```

## How it works
```
video -> background subtraction (MOG2) -> largest shape -> upright or lying? -> fall
                                       -> optical flow  -> disordered?       -> agitation
                                                                  |
                                              Flask API -> dashboard -> operator decision
```
`sawn/detector.py` holds the detection, `sawn/app.py` the server, and `web/index.html` the dashboard.

## Results and limits
| Clips | Result |
|---|---|
| 5 synthetic clips (3 normal, 1 fall, 1 struggle) | both incidents detected, no false alerts |
| 4 clips we filmed for the competition (not published) | no false alerts, but 1 staged collapse was **missed** |

The missed case is a person partly outside the picture and behind chairs. The detector uses hand-written rules, not a trained model, and follows only the largest shape, so crowds, blocked views and moving cameras are out of its reach. A trained pose or action-recognition model would be the next step. This is a learning project and must not be relied on for real safety.

**Privacy:** no footage of real people is included, there is no face recognition, and frames are never saved.

## Team
The AthkaU 2024/25 entry was made by a team of four from the Arab Open University, led by Raghad Muawad.
