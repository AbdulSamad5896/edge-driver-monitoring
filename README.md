# Driver Monitoring System

An edge-AI driver-safety system for a car, inspired by commercial AI dash cams. A Raspberry Pi 5
with a Hailo-8 AI accelerator watches the **driver** and the **road** at the same time, warns
the driver out loud in real time, and keeps a 30-second video clip of every event for a
driver portal and phone app with safety scores.

Everything runs on the device in the car: no cloud is needed to detect or warn.

> **Demo (2 minutes):** _link coming with the next demo drive_  
> **One-page summary:** [docs/one-pager.md](docs/one-pager.md)

| | Driver camera | Road camera |
|---|---|---|
| Camera | Raspberry Pi Camera Module 3 Wide **NoIR** (sees at night with IR) | Camera Module 3 Wide |
| Rate | 1280x720 at **30 fps**, every frame judged | 1280x720 at 15 fps, recorded; the AI looks ~3.5 times a second |
| Detects | eyes closed (microsleep, sleep), drowsiness (PERCLOS), yawning, looking away, phone use, smoking, no seatbelt, who is driving | car ahead too close (tailgating), rolling stop at stop signs, lane departure; harsh braking / acceleration (from the OBD speed) |

## Measured on real drives

All numbers come from my own drives in Mississauga / Toronto (Nov-Dec 2026), day and night.

| What | Result |
|---|---|
| Driver frames processed | **19 of 61,361 dropped (0.03 %)** in a 34-minute night drive; 0.0-0.1 % on every drive since the pipeline rewrite |
| Time per driver frame | ~27 ms of the 33 ms budget (face, landmarks, objects on the Hailo-8; state machine ~1.3 ms on the CPU) |
| Road AI | yolov8s in the Hailo's spare time between driver frames: **3.3-3.8 looks a second** without slowing the driver camera |
| Car ahead found (highway) | **73 %** of looks with a 640x640 crop at full resolution, vs 19 % with the whole picture shrunk (same drive, same model) |
| Stop signs | on a recorded town drive: both real signs judged right (1 full stop, 1 rolling stop), all 5 look-alikes (orange work-zone signs, a worker's paddle) rejected by a colour check |
| Lane departure | 16 alerts of two night/dusk highway drives checked frame by frame: the 7 false ones (headlight glare, lane changes) removed, the real drifts kept |
| Camera calibration | measured automatically from the lane lines: found a 2.3 degree tilt of the road camera between two drives; agrees within 2-4 px with an independent estimate from car widths |
| Power cut | car switched off: drive saved and the Pi shut down safely on its UPS (Uninterruptible Power Supply) in 2-3 s; starts again with the car |
| Tests | ~1,200 automated tests (pytest), run on every change, many replaying recorded drives |

## How it works

```mermaid
flowchart LR
  subgraph Pi5["Raspberry Pi 5 (in the car)"]
    DC[Driver camera<br/>30 fps] --> FP[Face pipeline<br/>SCRFD + 468 landmarks]
    DC --> OB[Objects<br/>phone, cigarette, seatbelt]
    FP --> DS[Driver state<br/>eyes, head pose, mouth]
    OB --> DS
    RC[Road camera<br/>15 fps] --> SH[(shared memory<br/>640x640 crop)]
    SH --> RM[Road AI in spare time<br/>yolov8s + lane finder]
    RM --> RR[Road rules<br/>tailgating, stop signs, lanes]
    OBD[OBD-II speed] --> EV
    DS --> EV[Event engine<br/>severity, cooldowns, speed gates]
    RR --> EV
    EV --> AU[Voice alerts]
    EV --> CL[30 s clips<br/>driver + road]
    CL --> OUT[(upload outbox<br/>power-cut safe)]
  end
  OUT --> SV[Portal server] --> APP[Phone app<br/>trips, clips, scores, coaching]
  H8[[Hailo-8 26 TOPS]] -.runs.- FP & OB & RM
```

**Driver side.** Every frame: SCRFD finds the face, MediaPipe's face-landmark model gives 468
points, small networks of my own judge the eyes (open / closed), a cigarette and the seatbelt,
and an object model finds phones. A state machine turns them into conditions with times
(eyes closed 1 s = MICROSLEEP, 3 s = SLEEP; PERCLOS over a minute = DROWSY; looking away 3 s =
DISTRACTED ...). The event engine adds the rules a fleet needs: only above a speed (OBD-II),
cooldowns, escalation, one alert at a time. The driver is recognised by face and greeted.

**Road side.** The road camera is recorded by its own process and shares a 640x640 crop of
each picture through shared memory. When the Hailo-8 has spare time between two driver
frames, yolov8s looks at the newest crop (the driver camera never waits). From the boxes:

- **Tailgating** - distance from where the car ahead's wheels meet the road (flat-road
  camera geometry) checked against its width; gap in seconds from the OBD speed; an alert
  under 1 s for 15 s above 56 km/h.
- **Rolling stop** - a stop sign must be seen twice, on the right side, and measured red
  (orange work-zone signs look like stop signs to the model); the lowest speed until the car
  is past it decides: full stop or rolling stop.
- **Lane departure** - a top view of the road (inverse perspective mapping) finds the painted
  lines; the car's place in its lane tells a drift (comes back) from a lane change (jumps to
  the next lane) - the car gives no turn signal over OBD. Lines that lean (glare streaks) are
  dropped.
- **Auto-calibration** - on a straight road the two lane lines are parallel; how they lean in
  the top view measures the camera's tilt and direction, and the lane width (3.75 m on
  Ontario highways) its height. A new or moved camera calibrates itself while driving.

**Clips and portal.** Each event saves 15 s before and after from both cameras (stream copy,
no re-encoding). An outbox written with atomic file moves survives power cuts and uploads to
the portal server; the Expo (React Native) app shows trips, clips with the speed chart, a
safety score, coaching, and sends push notifications.

**In the car.** systemd starts a drive when the car powers the Pi; a watcher on the UPS HAT
saves the drive and shuts down cleanly when car power is gone for 10 s.

## Engineering decisions worth reading

- **Spare-time scheduling** instead of a second accelerator: the road model only runs when no
  driver job is queued and enough of the 33 ms frame budget is left - measured on the Pi
  with a small benchmark (`dms.chip_check`) before building it into the live loop.
- **A crop, not a shrunk picture**, for the road: the car ahead is small; a full-resolution
  crop around the horizon quadrupled how often it is found.
- **Every rule replayed on recorded drives.** `stop_replay`, `lane_replay`, `following_replay`,
  `harsh_replay` and `drive_replay` run the live code on recorded logs or video, so a rule
  change is judged on real data before it reaches the car.
- **Measure, then fix.** Each change came from a measured failure on a recorded drive (for
  example: the 2.3 degree camera tilt that made distances 40 % too long, found from the lane
  lines, now corrected automatically).

## Hardware

| Part | Role |
|---|---|
| Raspberry Pi 5, 8 GB, booting from a 1 TB SSD | Main computer |
| Raspberry Pi AI HAT+ (Hailo-8, 26 TOPS) | Runs every neural network |
| Camera Module 3 Wide NoIR + IR light | Driver camera, day and night |
| Camera Module 3 Wide | Road camera |
| Waveshare UPS HAT (E), 4x 21700 cells | Safe shutdown when the car is switched off |
| ELM327 OBD-II adapter (USB) | Vehicle speed |
| Bluetooth speaker | Voice alerts |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
python -m pytest -q                       # the test suite (no camera or Hailo needed)
python -m dms.driver_monitor --simulated --seconds 30   # a simulated drive, any computer
```

On the Pi, with the cameras, the Hailo-8 and the models in `models/`:

```bash
python -m dms.driver_monitor --vehicle obd-usb --audio auto --preview
./scripts/autostart.sh on                 # start a drive whenever the car powers the Pi
```

The Hailo model files (`.hef`) are not stored in git: download the versions matching the
installed HailoRT from the Hailo Model Zoo (HailoRT 4.23 = Model Zoo v2.18).

## Repository

| Folder | What |
|---|---|
| `src/dms/` | the system: cameras, models, driver state, road rules, event engine, clips, upload, replays |
| `tests/` | the test suite |
| `portal/server/` | the portal server (Python) |
| `portal/app/` | the phone app (Expo, React Native, TypeScript) |
| `scripts/` | start, auto-start (systemd), packing drives |
| `config/` | thresholds and the road camera's calibration |
| `training/` | notebook for the custom object model |

## Limits and next steps

- The road AI looks ~3.5 times a second; a faster or second accelerator would make far stop
  signs and quick lane drifts more reliable, especially at night.
- Without the turn signal, a lane change and a drift are told apart from the car's motion.
- Tested on one car and one driver; models and thresholds need a wider set of drivers.
- Next: forward-collision warning, road events in the portal, over-the-air updates.

Model licences: SCRFD (InsightFace) pretrained weights are for non-commercial research;
MediaPipe face landmarks Apache-2.0; yolov8s (Ultralytics YOLOv8, AGPL-3.0) from the Hailo
Model Zoo. This is a personal portfolio project, not a product.
