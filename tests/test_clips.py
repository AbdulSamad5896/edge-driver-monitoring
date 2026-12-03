"""Stage 8: event clips - which alerts, which seconds, the files, the phone page."""

from __future__ import annotations

import http.client
import json
import os
import shutil
import subprocess
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import pytest

from dms import clips as cl
from dms.clips import (
    ClipEvent,
    ClipPlanner,
    ClipRecorder,
    ClipSettings,
    ClipTrigger,
    Encoder,
    Overlay,
)

HAS_FFMPEG = shutil.which("ffmpeg") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg is not installed here")


def ev(t: float, number: int = 1, condition: str = "PHONE_USE", reason: str = "first"):
    return ClipEvent(t, number, condition, "warning", reason, 50.0)


# --- which alerts -------------------------------------------------------------------------


def test_an_events_first_alert_gets_a_clip_reminders_do_not():
    trigger = ClipTrigger()
    assert trigger.wants(1, 1, "first")
    assert not trigger.wants(1, 1, "repeat")
    assert not trigger.wants(1, 1, "still on after cooldown")
    assert trigger.wants(2, 1, "first")  # another event


def test_a_worse_alert_of_the_same_event_gets_a_clip_again():
    trigger = ClipTrigger()
    assert trigger.wants(4, 1, "first")
    assert trigger.wants(4, 2, "escalated: still on after 10 s")
    assert not trigger.wants(4, 2, "escalated: again")  # not worse than the last clip
    assert not trigger.wants(4, 3, "repeat")  # a reminder, however loud
    assert ClipTrigger().wants(9, 3, "repeat offender")  # first alert, whatever it says


# --- which seconds ------------------------------------------------------------------------


def test_a_clip_is_15_s_before_and_15_s_after():
    planner = ClipPlanner(ClipSettings())
    assert planner.event(ev(100.0)) == "new"
    assert planner.due(114.9) is None
    plan = planner.due(115.0)
    assert plan is not None and (plan.start, plan.end) == (85.0, 115.0)
    assert plan.name == "0100.0_PHONE_USE_e1" and not plan.cut_short


def test_alerts_close_together_share_one_clip_up_to_its_maximum():
    s = ClipSettings(max_clip_s=50.0)
    planner = ClipPlanner(s)
    assert planner.event(ev(100.0, 1)) == "new"
    assert planner.event(ev(110.0, 2, "SMOKING")) == "joined"  # inside: end 125
    assert planner.event(ev(125.0, 3, "DISTRACTED")) == "joined"  # at the very end: 140
    assert planner.open is not None and planner.open.end == 135.0  # capped: 85 + 50
    plan = planner.due(135.0)
    assert plan is not None and [e.number for e in plan.events] == [1, 2, 3]
    assert planner.event(ev(136.0, 4)) == "new"  # after the end: a new clip


def test_the_start_of_the_drive_and_the_end_of_the_drive():
    planner = ClipPlanner(ClipSettings())
    planner.event(ev(4.0))
    assert planner.open is not None and planner.open.start == 0.0  # not before the drive
    plan = planner.finish()
    assert plan is not None and plan.cut_short and planner.finish() is None


def test_at_most_max_per_drive_clips():
    planner = ClipPlanner(ClipSettings(max_per_drive=2))
    for k in range(3):
        planner.event(ev(100.0 * (k + 1), k + 1))
        planner.due(100.0 * (k + 1) + 20)
    assert planner.planned == 2 and planner.refused == 1


def test_frames_are_kept_while_a_clip_needs_them():
    planner = ClipPlanner(ClipSettings())
    assert planner.keep_after(100.0) == pytest.approx(84.0)  # before_s + 1 s
    planner.event(ev(100.0))
    assert planner.keep_after(114.0) == 85.0  # the clip's start


def test_the_settings_refuse_nonsense():
    with pytest.raises(cl.ClipError):
        ClipSettings(before_s=-1)
    with pytest.raises(cl.ClipError):
        ClipSettings(after_s=0)
    with pytest.raises(cl.ClipError):
        ClipSettings(before_s=30, after_s=30, max_clip_s=40)


# --- what a frame shows ---------------------------------------------------------------------


def test_a_clip_frame_is_640_by_360_with_a_dark_bar():
    image = np.full((720, 1280, 3), 200, np.uint8)
    overlay = Overlay(52.0, ("PHONE_USE",), (500.0, 200.0, 700.0, 450.0),
                      (("phone", 0.8, (600.0, 470.0, 730.0, 715.0)),))  # fmt: skip
    small = cl.draw_frame(image, overlay, "2026-11-16 10:42:03", ClipSettings())
    assert small.shape == (360, 640, 3)
    assert small[2:20, 300:310].mean() < 120  # the bar is darkened ...
    assert small[100:110, 100:110].mean() == pytest.approx(200, abs=1)  # ... the rest is not
    assert (small[:22] > 240).any()  # white text in the bar
    grey = cl.draw_frame(np.full((720, 1280), 80, np.uint8), Overlay(), "x", ClipSettings())
    assert grey.shape == (360, 640, 3)


# --- the disk -----------------------------------------------------------------------------------


def make_clip_files(folder: Path, name: str, size: int, age_s: float) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder / f"{name}.mp4", folder / f"{name}.json"]
    files[0].write_bytes(b"x" * size)
    files[1].write_text("{}")
    when = time.time() - age_s
    for f in files:
        os.utime(f, (when, when))
    return files


def test_the_oldest_clips_go_first_when_the_disk_limit_is_reached(tmp_path):
    old = make_clip_files(tmp_path / "drive1_clips", "0010.0_PHONE_USE_e1", 1000, 300)
    mid = make_clip_files(tmp_path / "drive2_clips", "0020.0_SMOKING_e2", 1000, 200)
    new = make_clip_files(tmp_path / "drive2_clips", "0030.0_SMOKING_e3", 1000, 100)
    (tmp_path / "drive2_clips" / "notes.txt").write_text("not a clip: never deleted")
    deleted = cl.enforce_limit(tmp_path, 2100)
    assert set(deleted) == set(old)
    assert all(p.exists() for p in mid + new)
    deleted = cl.enforce_limit(tmp_path, 1100, keep={mid[0]})
    assert set(deleted) == set(new) and all(p.exists() for p in mid)
    assert (tmp_path / "drive2_clips" / "notes.txt").exists()


# --- the recorder, with the real ffmpeg -----------------------------------------------------------


def run_drive(rec: ClipRecorder, seconds: float, alerts: dict[float, tuple[int, str]]) -> None:
    image = np.full((720, 1280, 3), 90, np.uint8)
    for k in range(int(seconds * 30)):
        t = k / 30
        if rec.wants(t):
            rec.add(t, image, Overlay(50.0, ("PHONE_USE",)))
            time.sleep(0.004)  # faster than the camera (66 ms), slower than the clip thread
        for when, (number, condition) in alerts.items():
            if abs(t - when) < 1 / 60:
                rec.event(ev(t, number, condition), 1)


@needs_ffmpeg
def test_two_alerts_make_one_clip_and_a_later_one_another(tmp_path):
    rec = ClipRecorder(tmp_path / "drive99_clips", cl.find_encoder(),
                       ClipSettings(before_s=2, after_s=3, max_clip_s=20))  # fmt: skip
    run_drive(rec, 20.0, {5.0: (3, "PHONE_USE"), 6.0: (4, "SMOKING"), 15.0: (5, "DISTRACTED")})
    lines = rec.close()
    folder = tmp_path / "drive99_clips"
    names = sorted(p.name for p in folder.iterdir())
    assert names == [
        "0005.0_PHONE_USE_e3.json", "0005.0_PHONE_USE_e3.mp4",
        "0015.0_DISTRACTED_e5.json", "0015.0_DISTRACTED_e5.mp4",
    ], (names, lines)  # fmt: skip
    info = json.loads((folder / "0005.0_PHONE_USE_e3.json").read_text())
    assert [e["condition"] for e in info["events"]] == ["PHONE_USE", "SMOKING"]
    assert info["start_t"] == pytest.approx(3.0, abs=0.1)  # 2 s before 5.0
    assert info["end_t"] == pytest.approx(9.0, abs=0.1)  # 3 s after 6.0
    assert info["fps"] == pytest.approx(15.0, abs=0.5) and info["frames"] == pytest.approx(
        91, abs=2
    )
    assert info["file"] == "0005.0_PHONE_USE_e3.mp4" and info["drive"] == "drive99"
    assert rec.stats.saved == 2 and rec.stats.converted == 2 and rec.stats.skipped == 0
    if shutil.which("ffprobe"):
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,width,height",
             "-of", "csv=p=0", str(folder / "0005.0_PHONE_USE_e3.mp4")],
            capture_output=True, text=True,
        ).stdout.strip()  # fmt: skip
        assert probe == "h264,640,360"
    assert "2 saved" in rec.describe_run()


@needs_ffmpeg
def test_the_clip_still_recording_is_written_when_the_drive_ends(tmp_path):
    rec = ClipRecorder(tmp_path / "d_clips", cl.find_encoder(), ClipSettings(2, 10, 20))
    run_drive(rec, 8.0, {5.0: (1, "SMOKING")})
    rec.close()
    info = json.loads((tmp_path / "d_clips" / "0005.0_SMOKING_e1.json").read_text())
    assert info["cut_short"] and info["end_t"] == pytest.approx(7.93, abs=0.1)


@needs_ffmpeg
def test_without_libx264_the_clip_stays_avi(tmp_path):
    enc = cl.find_encoder()
    no_h264 = Encoder(enc.ffmpeg, enc.version, False, enc.nice)
    rec = ClipRecorder(tmp_path / "d_clips", no_h264, ClipSettings(1, 1, 5))
    run_drive(rec, 4.0, {2.0: (1, "PHONE_USE")})
    rec.close()
    assert sorted(p.suffix for p in (tmp_path / "d_clips").iterdir()) == [".avi", ".json"]
    assert "MJPEG .avi only" in no_h264.describe()


def test_a_broken_ffmpeg_fails_the_clip_not_the_drive(tmp_path):
    false = shutil.which("false") or "/bin/false"
    rec = ClipRecorder(tmp_path / "d_clips", Encoder(false, "0", True, None), ClipSettings(1, 1, 5))
    run_drive(rec, 4.0, {2.0: (1, "PHONE_USE")})
    lines = rec.close()
    assert rec.stats.failed == 1 and rec.stats.saved == 0
    assert any("FAILED" in line for line in lines)
    assert not list((tmp_path / "d_clips").glob("*.tmp"))  # nothing half-written left


def test_15_frames_a_second_from_a_30_fps_camera_and_never_a_wait(tmp_path):
    rec = ClipRecorder(tmp_path / "d_clips", Encoder("ffmpeg", "0", True, None))
    taken = 0
    image = np.zeros((720, 1280, 3), np.uint8)
    for k in range(300):  # 10 s, with a millisecond of jitter
        t = k / 30 + (0.001 if k % 2 else -0.001)
        if rec.wants(t):
            taken += 1
            start = time.perf_counter()
            rec.add(t, image, Overlay())
            assert time.perf_counter() - start < 0.01  # a queue.put, not the work
    rec.close()
    assert taken == 150


def test_frames_are_skipped_not_waited_for_when_the_thread_is_behind(tmp_path, monkeypatch):
    rec = ClipRecorder(tmp_path / "d_clips", Encoder("ffmpeg", "0", True, None),
                       ClipSettings(queue_frames=3))  # fmt: skip
    monkeypatch.setattr(rec._frames, "qsize", lambda: 3)  # the thread is 3 frames behind
    image = np.zeros((10, 10, 3), np.uint8)
    start = time.perf_counter()
    for k in range(10):
        rec.add(k / 15, image, Overlay())
    assert time.perf_counter() - start < 0.05  # never waited
    assert rec.stats.skipped == 10 and rec.stats.offered == 10
    rec.close()


# --- after a power cut, and on the phone ----------------------------------------------------------


@needs_ffmpeg
def test_convert_turns_a_left_over_avi_into_mp4(tmp_path):
    enc = cl.find_encoder()
    if not enc.h264:
        pytest.skip("no libx264 here")
    folder = tmp_path / "drive7_clips"
    folder.mkdir()
    jpeg = cv2.imencode(".jpg", np.full((360, 640, 3), 120, np.uint8))[1].tobytes()
    cl.write_avi(enc, [jpeg] * 30, 15.0, folder / "0042.0_SMOKING_e2.avi")
    (folder / "0042.0_SMOKING_e2.json").write_text(json.dumps({"file": "0042.0_SMOKING_e2.avi"}))
    lines = cl.convert(tmp_path)
    assert lines[0].endswith("(" + lines[0].split("(")[-1])  # one line, with its time
    assert sorted(p.name for p in folder.iterdir()) == [
        "0042.0_SMOKING_e2.json", "0042.0_SMOKING_e2.mp4"
    ]  # fmt: skip
    assert json.loads((folder / "0042.0_SMOKING_e2.json").read_text())["file"].endswith(".mp4")
    assert cl.convert(tmp_path) == ["nothing to convert"]


def make_page_clips(root: Path) -> Path:
    folder = root / "drive5_clips"
    folder.mkdir(parents=True)
    video = folder / "0412.3_PHONE_USE_e7.mp4"
    video.write_bytes(bytes(range(256)) * 40)  # 10240 bytes
    info = {"start_time": "2026-11-16T10:42:03-05:00",
            "events": [{"condition": "PHONE_USE", "number": 7, "severity": "warning",
                        "speed_kmh": 52.0, "t": 412.3}]}  # fmt: skip
    (folder / "0412.3_PHONE_USE_e7.json").write_text(json.dumps(info))
    return video


def test_the_page_lists_every_clip_with_a_player(tmp_path):
    make_page_clips(tmp_path)
    page = cl.clips_page(tmp_path)
    assert "PHONE_USE #7 (warning, 52 km/h)" in page
    assert 'src="/clips/drive5_clips/0412.3_PHONE_USE_e7.mp4"' in page and "playsinline" in page
    assert "No clips yet" in cl.clips_page(tmp_path / "empty")
    assert "1 clips, 0.0 MB" in cl.list_clips(tmp_path)[-1]


@pytest.fixture
def clip_server(tmp_path):
    video = make_page_clips(tmp_path)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), cl.ClipsHandler)
    httpd.root = tmp_path  # type: ignore[attr-defined]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd.server_address[1], video
    httpd.shutdown()
    httpd.server_close()


def get(port: int, path: str, headers: dict[str, str] | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", path, headers=headers or {})
    answer = conn.getresponse()
    return answer.status, dict(answer.getheaders()), answer.read()


def test_safari_gets_the_byte_ranges_it_asks_for(clip_server):
    port, video = clip_server
    data = video.read_bytes()
    url = "/clips/drive5_clips/0412.3_PHONE_USE_e7.mp4"
    status, head, body = get(port, url)
    assert status == 200 and body == data and head["Accept-Ranges"] == "bytes"
    assert head["Content-Type"] == "video/mp4"
    status, head, body = get(port, url, {"Range": "bytes=0-1"})  # Safari's first question
    assert status == 206 and body == data[:2] and head["Content-Range"] == "bytes 0-1/10240"
    status, head, body = get(port, url, {"Range": "bytes=10000-"})
    assert status == 206 and body == data[10000:]
    status, head, body = get(port, url, {"Range": "bytes=-100"})
    assert status == 206 and body == data[-100:]
    status, _, _ = get(port, url, {"Range": "bytes=20000-"})
    assert status == 416
    status, _, body = get(port, "/clips")
    assert status == 200 and b"PHONE_USE #7" in body


def test_only_clip_files_are_served(clip_server):
    port, _ = clip_server
    for bad in ("/clips/../secret.txt", "/clips/drive5_clips/../../etc/passwd",
                "/clips/drive5_clips/notes.txt", "/clips/config/settings.json",
                "/clips/drive5_clips/%2e%2e/x.mp4", "/elsewhere"):  # fmt: skip
        assert get(port, bad)[0] == 404, bad


def test_the_live_preview_shows_the_clips_too(tmp_path):
    from dms.preview import PreviewServer, PreviewSettings

    make_page_clips(tmp_path)
    with PreviewServer(PreviewSettings(port=0)) as preview:
        assert get(preview.port, "/clips")[0] == 404  # no clips root: no page
        preview.clips_root = tmp_path
        status, _, body = get(preview.port, "/clips")
        assert status == 200 and b"PHONE_USE #7" in body
        status, _, _ = get(preview.port, "/clips/drive5_clips/0412.3_PHONE_USE_e7.mp4",
                           {"Range": "bytes=0-9"})  # fmt: skip
        assert status == 206
        assert b'href="/clips"' in get(preview.port, "/")[2]


# --- the command line -------------------------------------------------------------------------


@needs_ffmpeg
def test_check_passes_with_ffmpeg(capsys):
    assert cl.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "Result   : PASS" in out and "ms each" in out


def test_check_without_ffmpeg_says_what_to_install(monkeypatch):
    monkeypatch.setattr(cl.shutil, "which", lambda name: None)
    ok, lines = cl.check()
    assert not ok and "sudo apt install -y ffmpeg" in lines[0]


def test_list_and_a_missing_folder(tmp_path, capsys):
    make_page_clips(tmp_path)
    assert cl.main(["--list", str(tmp_path)]) == 0
    assert "drive5_clips/0412.3_PHONE_USE_e7.mp4" in capsys.readouterr().out
    assert cl.main(["--list", str(tmp_path / "nowhere")]) == 1


# --- in the driver monitor ---------------------------------------------------------------------


def test_no_clips_without_files_or_when_switched_off():
    from dms import driver_monitor as dm

    args = dm.build_parser().parse_args(["--simulated", "--no-files"])
    assert dm.make_clips(args) == (None, "off (--no-files)")
    args = dm.build_parser().parse_args(["--simulated", "--clips", "off"])
    assert dm.make_clips(args) == (None, "off (--clips off)")
    args = dm.build_parser().parse_args([])
    assert (args.clips, args.clip_before, args.clip_after) == ("auto", 15.0, 15.0)


def test_without_ffmpeg_the_drive_goes_on_without_clips(monkeypatch, tmp_path):
    from dms import driver_monitor as dm

    monkeypatch.setattr(cl.shutil, "which", lambda name: None)
    args = dm.build_parser().parse_args(["--simulated", "--prefix", str(tmp_path / "d")])
    recorder, line = dm.make_clips(args)
    assert recorder is None and line.startswith("NOT recorded (no ffmpeg")


@needs_ffmpeg
def test_a_simulated_drive_saves_clips(tmp_path, capsys):
    from dms import driver_monitor as dm

    prefix = tmp_path / "recordings" / "desk1"
    argv = ["--simulated", "--seconds", "12", "--audio", "none", "--prefix", str(prefix),
            "--clip-before", "2", "--clip-after", "3"]  # fmt: skip
    dm.main(argv)
    out = capsys.readouterr().out
    assert "Event clips   : 2 s before + 3 s after each alert" in out
    assert "clip: NO_SEATBELT (#1)" in out and "clip saved: 0004.0_NO_SEATBELT_e1" in out
    assert "Event clips   : " in out.split("Frames")[0]  # the report line
    videos = list((tmp_path / "recordings" / "desk1_clips").glob("*.mp4"))
    assert videos and all(v.stat().st_size > 1000 for v in videos)
