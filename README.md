# H.A.W.K. UAV: Electrical Subsystem

Electrical design and integration for a low-cost, mostly 3D-printed autonomous quadcopter built to find abandoned campfires before they become wildfires. This was an ASU senior design capstone (EGR 401/402, Team 8) with industry partner Kutta Technologies.

> This repo covers **my part of a six-person team project**: the electrical system. The frame, mechanical design and sponsor deliverables belong to the team and aren't included here.

## My role

**Head Electrical Engineer** (a role the team assigned), one of three electrical engineers on the team. I owned:

- Flight-controller integration: Pixhawk 6C, M10 GPS, 915 MHz telemetry radio, four ESC/brushless motor channels, 4S Li-ion battery
- PWM output configuration, motor wiring and rotation checks, flight modes (Loiter, Alt Hold, RTL) in Mission Planner
- Comparing motors, propellers and batteries to balance flight time against payload
- A custom power-distribution PCB (below)
- The avionics and power architecture for a Raspberry Pi 5 companion computer, plus its on-board object-detection script

## Tech stack

| Area | Tools |
|---|---|
| Flight control | Pixhawk 6C, ArduCopter, Mission Planner |
| PCB | KiCad |
| Companion computer | Raspberry Pi 5, Picamera2, Python, OpenCV, Ultralytics YOLO (NCNN export) |

## Repository layout

```
pcb/power-distribution/   KiCad project, custom footprints, fabrication Gerbers
vision/yolo_pi5_detect.py Real-time YOLO detection on the Pi 5 camera with FPS readout
docs/                     Flight-test summary, images
```

## Power-distribution PCB

- 2-layer board, 70 × 70 mm, for the 14.8 V (4S) battery bus
- 7 two-pin power outputs, plus custom pads for the battery and ESCs
- Gerbers in `pcb/power-distribution/gerbers/`. The board **was fabricated** and has had no problems so far. It hasn't been formally load-tested yet because this was a rapid-prototyping build.

To view it, open `pcb/power-distribution/Power_Dis.kicad_pro` in KiCad 8 or later, or load the Gerbers into any Gerber viewer.

<!-- TODO: add docs/img/pcb-front.png and pcb-back.png (KiCad 3D viewer → export PNG) -->

## On-board detection (Raspberry Pi 5)

`vision/yolo_pi5_detect.py` captures frames from the Pi camera (Picamera2), runs a YOLO model (PyTorch `.pt` or an NCNN export for speed), draws the detections, and reports pipeline FPS and inference FPS separately.

**Result:** about **7 FPS at 640 × 360** on the Raspberry Pi 5.

```bash
pip install ultralytics opencv-python numpy   # picamera2 comes with Raspberry Pi OS
python vision/yolo_pi5_detect.py --model yolo11n_ncnn_model --source picamera0
```

Run `--help` to see every option (resolution, threshold, recording).

> I wrote this script with help from ChatGPT, starting from the common Ultralytics YOLO detection example, and adapted and tuned it for the Pi 5 camera pipeline.

## Flight testing

I flight-tested the drone in Mission Planner with GPS position hold and automatic return-to-launch (RTL). For one logged test session, see [`docs/flight-test-summary.md`](docs/flight-test-summary.md).

<!-- TODO: confirm the 30-minute uninterrupted flight log and add it here -->

Raw telemetry logs aren't published because they contain GPS coordinates of the test sites.

## Lessons learned

- [Mike to fill in, e.g. what changed between the first and second build, what you'd do differently on the power design]

## License

MIT. See [LICENSE](LICENSE).
