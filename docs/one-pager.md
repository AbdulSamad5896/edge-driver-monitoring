# Edge-AI driver safety on a Raspberry Pi - one-page summary

**Abdul Samad** - Mississauga, ON - [github.com/AbdulSamad5896/edge-driver-monitoring](https://github.com/AbdulSamad5896/edge-driver-monitoring)

## The problem

Fleet safety cameras have to judge a driver and the road in real time, in a car, on a small
power budget, without a network - and every alert must be right, or drivers learn to ignore
it. I wanted to build that whole loop myself: sensing, judging, warning, recording, reviewing.

## What I built (Oct-Dec 2026, solo)

A dual-camera system on a Raspberry Pi 5 with a Hailo-8 accelerator (26 TOPS):

- **Driver camera, 30 fps, every frame:** face detection + 468 landmarks, eye state, head pose,
  phone, cigarette and seatbelt detection -> microsleep, sleep, drowsiness (PERCLOS),
  yawning, distraction, phone use, smoking, no seatbelt; the driver is recognised by face.
- **Road camera:** tailgating (distance + time gap with OBD-II speed), rolling stops at stop
  signs, lane departure - with a self-calibrating camera model; harsh braking from the speed.
- **Event engine:** speed gates, cooldowns, escalation, voice alerts; 30-second clips from both
  cameras for every event.
- **Portal + phone app:** Python server and an Expo / React Native app with trips, clips,
  safety scores, coaching and push notifications; a power-cut-safe upload outbox.
- **Car-ready:** starts with the car (systemd), shuts down safely on a UPS when power drops.

## Engineering highlights

- **Two cameras, one accelerator, no dropped frames.** The road model runs only in the
  Hailo-8's spare time between driver frames (3.3-3.8 looks/s); driver frames lost on real
  drives: 0.0-0.1 %. I measured the scheduling options with a benchmark before building it.
- **A crop instead of a shrunk picture** for the road model: the car ahead was found in 73 %
  of highway looks instead of 19 %.
- **Fixing alerts with data.** I replay recorded drives through the live code. Example: 16
  lane alerts from two night drives checked frame by frame -> glare streaks and lane changes
  were the false ones; new rules removed all 7 and kept the real drifts.
- **Self-calibration.** The road camera's tilt changed 2.3 degrees between two drives, making
  distances 40 % wrong. The lane lines' geometry now measures the tilt, direction and height
  of the camera while driving (checked against car widths: within 2-4 px).
- **~1,200 automated tests**, many built from recorded drives; every change ships with tests.

## Results

| Measure | Value |
|---|---|
| Driver frames processed in a 34-min night drive | 61,342 of 61,361 (0.03 % dropped) |
| Time per driver frame | ~27 ms of a 33 ms budget |
| Stop signs, recorded town drive | 2/2 real signs judged right, 5/5 look-alikes rejected |
| Lane alerts, two night drives | 7/7 false alerts removed, real drifts kept |
| Safe shutdown on power loss | drive saved in 2-3 s |

## What I would do next

Forward-collision warning; road events in the portal; more drivers and cars for the
thresholds; a faster road model (a second accelerator) for far signs at night.

**Stack:** Python, NumPy, OpenCV, HailoRT, picamera2, systemd, pytest; TypeScript, React
Native (Expo); ffmpeg; Raspberry Pi 5, Hailo-8, OBD-II.
