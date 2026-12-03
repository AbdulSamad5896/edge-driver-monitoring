"""Step 5 (0.9.9 part 2 fix 2): the road picture on the live page, the drive that starts
at power-on, and the safe shutdown when the car's power goes (Waveshare UPS HAT E)."""

from __future__ import annotations

import ctypes
import os
import shutil
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from dms import ups_watch as uw
from dms.road_process import RoadProcess

ROOT = Path(__file__).resolve().parents[1]


class FakeBus:
    """The UPS HAT's registers (Waveshare's register manual)."""

    def __init__(self, vbus_mv=5100, powered=True, pct=80, battery_ma=250, comms=0x03):
        self.regs = {}
        self.set(vbus_mv, powered, pct, battery_ma, comms)
        self.writes = []
        self.fail = False

    def set(self, vbus_mv=5100, powered=True, pct=80, battery_ma=250, comms=0x03):
        r = self.regs
        r[0x03] = comms
        r[0x02] = (0x20 if powered else 0) | (0x80 if powered and pct < 100 else 0)
        for base, values in ((0x10, (vbus_mv, 900, 4500)), (0x20, (15800, battery_ma, pct))):
            for i, v in enumerate(values):
                v &= 0xFFFF
                r[base + 2 * i], r[base + 2 * i + 1] = v & 0xFF, v >> 8

    def read(self, register, count):
        if self.fail:
            raise uw.UpsError("no answer")
        return bytes(self.regs.get(register + i, 0) for i in range(count))

    def write(self, register, value):
        self.writes.append((register, value))

    def close(self):
        pass


# --- reading the UPS ---------------------------------------------------------------------------


def test_a_reading_is_decoded_as_the_register_manual_says():
    bus = FakeBus(vbus_mv=5123, pct=76, battery_ma=-1234)
    r = uw.read_ups(bus)
    assert r.vbus_powered and r.vbus_mv == 5123 and r.vbus_ma == 900
    assert r.battery_mv == 15800 and r.battery_ma == -1234 and r.battery_pct == 76
    assert r.power_present and "car power ON" in r.line() and "-1234 mA" in r.line()


def test_power_is_gone_only_when_all_three_agree():
    assert not uw.read_ups(FakeBus(vbus_mv=0, powered=False, battery_ma=-600)).power_present
    assert uw.read_ups(FakeBus(vbus_mv=5000, powered=False, battery_ma=-600)).power_present
    assert uw.read_ups(FakeBus(vbus_mv=0, powered=True, battery_ma=-600)).power_present
    assert uw.read_ups(FakeBus(vbus_mv=0, powered=False, battery_ma=0)).power_present
    assert uw.read_ups(FakeBus(vbus_mv=0, powered=False, battery_ma=-49)).power_present


def test_a_battery_chip_that_is_not_talking_is_an_error():
    with pytest.raises(uw.UpsError, match="battery chip is not talking"):
        uw.read_ups(FakeBus(comms=0x01))


def test_a_sleeping_charge_chip_still_gives_a_reading():
    r = uw.read_ups(FakeBus(vbus_mv=0, powered=False, battery_ma=-600, comms=0x02))
    assert not r.charger_talking and not r.power_present
    assert "(charge chip asleep)" in r.line()


def test_the_i2c_structures_match_the_kernels():
    # struct i2c_msg { __u16 addr, flags, len; __u8 *buf; } and
    # struct i2c_rdwr_ioctl_data { struct i2c_msg *msgs; __u32 nmsgs; }
    pointer = ctypes.sizeof(ctypes.c_void_p)
    assert ctypes.sizeof(uw._Msg) == (16 if pointer == 8 else 12)
    assert uw._Msg.buf.offset == (8 if pointer == 8 else 8 if pointer == 4 else 0)
    assert ctypes.sizeof(uw._RdWr) == 2 * pointer
    assert uw.I2C_RDWR == 0x0707 and uw.I2C_M_RD == 1


def test_no_i2c_device_is_a_clear_error(capsys, monkeypatch):
    monkeypatch.setattr(
        uw.os, "open", lambda *a: (_ for _ in ()).throw(FileNotFoundError(2, "No such file"))
    )
    assert uw.main(["--once"]) == 1
    assert "is I2C on? sudo raspi-config nonint do_i2c 0" in capsys.readouterr().err


# --- the rule -----------------------------------------------------------------------------------


def reading(powered=True, pct=80):
    return uw.read_ups(FakeBus(vbus_mv=5100 if powered else 0, powered=powered, pct=pct,
                               battery_ma=250 if powered else -600))  # fmt: skip


def test_never_armed_never_shuts_down():
    """A Pi started at home on its batteries alone."""
    rule = uw.PowerRule()
    assert not any(rule.update(t, reading(False)) for t in range(100))
    assert not rule.armed


def test_ten_seconds_without_power_and_a_short_dip_changes_nothing():
    rule = uw.PowerRule()
    assert not rule.update(0, reading(True)) and rule.armed
    assert not any(rule.update(t, reading(False)) for t in range(1, 9))  # 8 s off
    assert not rule.update(9, reading(True))  # back: the dip is forgotten
    assert not any(rule.update(t, reading(False)) for t in range(10, 20))
    assert rule.update(20, reading(False)) and "off for 10 s" in rule.reason


def test_read_errors_never_count():
    rule = uw.PowerRule()
    rule.update(0, reading(True))
    rule.update(1, reading(False))
    assert not any(rule.update(t, None) for t in range(2, 60))
    assert rule.update(60, reading(False))  # only a real reading decides


def test_a_low_battery_shuts_down_at_once():
    rule = uw.PowerRule()
    rule.update(0, reading(True))
    assert rule.update(1, reading(False, pct=5)) and "battery at 5 %" in rule.reason


# --- the actions --------------------------------------------------------------------------------


def test_the_shutdown_order_stop_sync_ups_poweroff():
    bus, steps, said = FakeBus(vbus_mv=0, powered=False, battery_ma=-600), [], []
    uw.shut_down(bus, said.append, run=lambda c: steps.append(" ".join(c)),
                 stop=lambda say: steps.append("stop drive") or True)  # fmt: skip
    assert steps == ["stop drive", "sync", "systemctl poweroff"]
    assert bus.writes == [(0x01, 0x55)]
    assert any("cut the power in ~30 s" in s for s in said)


def test_car_power_back_while_saving_restarts_the_pi():
    bus, steps, said = FakeBus(), [], []  # FakeBus: powered again
    uw.shut_down(bus, said.append, run=lambda c: steps.append(" ".join(c)), stop=lambda s: True)
    assert steps == ["sync", "systemctl reboot"] and bus.writes == []
    assert any("car power is back" in s for s in said)


def test_the_pi_still_shuts_down_cleanly_when_the_ups_cannot_be_told():
    class Deaf(FakeBus):
        def write(self, register, value):
            raise uw.UpsError("nak")

    steps, said = [], []
    uw.shut_down(
        Deaf(vbus_mv=0, powered=False, battery_ma=-600),
        said.append,
        run=lambda c: steps.append(c[0]),
        stop=lambda s: True,
    )
    assert steps == ["sync", "systemctl"] and any("could not tell the UPS" in s for s in said)


def test_stopping_the_drive_waits_until_it_has_saved():
    alive = {101, 102}
    sent, said, now = [], [], [0.0]

    def kill(pid, sig):
        sent.append((pid, sig))

    def sleep(s):
        now[0] += s
        if now[0] >= 3:
            alive.clear()  # they finished saving

    ok = uw.stop_drive(said.append, pids=lambda: sorted(alive), kill=kill,
                       clock=lambda: now[0], sleep=sleep)  # fmt: skip
    assert ok and sent == [(101, signal.SIGTERM), (102, signal.SIGTERM)]
    assert said[-1] == "the drive ended - its files are saved"


def test_a_drive_that_never_ends_does_not_block_the_shutdown():
    now = [0.0]
    ok = uw.stop_drive(lambda s: None, pids=lambda: [5], kill=lambda p, s: None,
                       clock=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s),
                       wait_s=10)  # fmt: skip
    assert not ok and now[0] >= 10


def test_drive_pids_finds_only_driver_monitors(tmp_path):
    for pid, cmd in ((11, "/home/p/.venv/bin/python -u -m dms.driver_monitor --vehicle obd-usb"),
                     (12, "python -m dms.road_record --prefix x"),
                     (13, "python -m dms.ups_watch --watch"),
                     (14, "bash scripts/auto_drive.sh"),
                     (15, "grep -m dms.driver_monitor logs/drive45.txt"),
                     (16, "nano -m dms.driver_monitor"),
                     (17, "python3.13 -m dms.driver_monitor --help")):  # fmt: skip
        (tmp_path / str(pid)).mkdir()
        (tmp_path / str(pid) / "cmdline").write_bytes(cmd.replace(" ", "\0").encode())
    (tmp_path / "self").mkdir()
    assert sorted(uw.drive_pids(tmp_path)) == [11, 17]


def test_watch_dry_run_never_acts_and_the_service_acts_once():
    bus = FakeBus()
    now = [0.0]
    said, acted = [], []

    def sleep(s):
        now[0] += s
        if now[0] >= 3:
            bus.set(vbus_mv=0, powered=False, battery_ma=-600)

    uw.watch(bus, True, said.append, clock=lambda: now[0], sleep=sleep,
             act=lambda: acted.append(1), max_loops=40)  # fmt: skip
    assert not acted and any("--dry-run: would stop the drive" in s for s in said)
    assert any("car power OFF" in s for s in said)
    bus.set()
    now[0] = 0.0
    code = uw.watch(bus, False, said.append, clock=lambda: now[0], sleep=sleep,
                    act=lambda: acted.append(1), max_loops=40)  # fmt: skip
    assert code == 0 and acted == [1]


def test_watch_survives_read_errors():
    bus = FakeBus()
    bus.fail = True
    said, acted = [], []
    uw.watch(bus, False, said.append, clock=lambda: 0.0, sleep=lambda s: None,
             act=lambda: acted.append(1), max_loops=15)  # fmt: skip
    assert not acted and sum("not counted as power loss" in s for s in said) == 2  # 1st, 10th


def test_watch_must_run_as_root(capsys, monkeypatch):
    monkeypatch.setattr(uw, "I2cBus", lambda bus: FakeBus())
    monkeypatch.setattr(uw.os, "geteuid", lambda: 1000)
    assert uw.main(["--watch"]) == 1
    assert "must run as root" in capsys.readouterr().err
    assert uw.main(["--once"]) == 0
    assert "car power ON" in capsys.readouterr().out


# --- the drive at power-on ------------------------------------------------------------------------


def make_project(tmp_path):
    project = tmp_path / "driver-monitoring-system"
    (project / "scripts").mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "auto_drive.sh", project / "scripts")
    (project / ".venv" / "bin").mkdir(parents=True)
    (project / ".venv" / "bin" / "activate").write_text("")
    shim = tmp_path / "bin"
    shim.mkdir()
    (shim / "python").write_text('#!/bin/sh\necho "$@" > "$OUT"\n')
    (shim / "python").chmod(0o755)
    return project, shim


def run_auto(project, shim, tmp_path):
    env = dict(os.environ, PATH=f"{shim}:{os.environ['PATH']}", OUT=str(tmp_path / "args"),
               AUTO_DRIVE_WAIT_S="1")  # fmt: skip
    return subprocess.run(["bash", str(project / "scripts" / "auto_drive.sh")], env=env,
                          capture_output=True, text=True, timeout=30)  # fmt: skip


def test_the_power_on_drive_takes_the_next_free_number(tmp_path):
    project, shim = make_project(tmp_path)
    (project / "logs").mkdir()
    (project / "recordings").mkdir()
    (project / "logs" / "drive45.txt").write_text("")
    (project / "logs" / "b15.txt").write_text("")
    (project / "recordings" / "drive9_signals.csv").write_text("")
    done = run_auto(project, shim, tmp_path)
    assert done.returncode == 0, done.stderr
    assert "starting drive46" in done.stdout
    args = (tmp_path / "args").read_text()
    assert "-m dms.driver_monitor --vehicle obd-usb --audio auto --object-every 2" in args
    assert "--seconds 43200 --preview --prefix recordings/drive46" in args
    assert (project / "logs" / "drive46.txt").exists()


def test_the_first_power_on_drive_is_drive1(tmp_path):
    project, shim = make_project(tmp_path)
    done = run_auto(project, shim, tmp_path)
    assert done.returncode == 0 and "starting drive1 " in done.stdout


def test_the_scripts_and_units_are_in_place():
    for name in ("auto_drive.sh", "autostart.sh"):
        path = ROOT / "scripts" / name
        assert path.stat().st_mode & stat.S_IXUSR
        assert subprocess.run(["bash", "-n", str(path)]).returncode == 0
    drive = (ROOT / "scripts" / "systemd" / "dms-drive.service").read_text()
    assert "ExecStart=%h/driver-monitoring-system/scripts/auto_drive.sh" in drive
    assert "Restart=no" in drive and "WantedBy=default.target" in drive
    assert "KillMode=mixed" in drive  # only the driver monitor gets SIGTERM, as with pkill
    ups = (ROOT / "scripts" / "systemd" / "dms-ups.service").read_text()
    assert "ExecStart=PROJECT/.venv/bin/python -u -m dms.ups_watch --watch" in ups
    assert "StandardOutput=append:PROJECT/logs/ups_watch.txt" in ups
    # a unit its target waits for must not wait for that target: systemd would drop a job
    assert "\nAfter=default.target" not in drive and "\nAfter=multi-user" not in ups
    auto = (ROOT / "scripts" / "autostart.sh").read_text()
    assert "dms.ups_watch --once ||" in auto  # never switched on without a UPS answering
    assert all(len(line) <= 100 for line in auto.splitlines())


# --- the road picture on the live page ----------------------------------------------------


def test_the_live_page_gets_the_road_models_numbers(tmp_path):
    road = RoadProcess(tmp_path / "rec" / "d", live_dir=tmp_path / "live")
    (tmp_path / "live").mkdir()
    (tmp_path / "live" / "status.json").write_text('{"on": true, "camera_fps": 15.0}')

    class Live:
        def status(self):
            return {"model_fps": 5.3, "lead": {"label": "car", "dist_m": 31, "width_dist_m": 29}}

    assert road.status()["model_fps"] is None
    road._status_at = 0
    road.live = Live()
    status = road.status()
    assert status["camera_fps"] == 15.0 and status["model_fps"] == 5.3
    assert status["lead"]["dist_m"] == 31

    class Broken:
        def status(self):
            raise RuntimeError("x")

    road.live = Broken()
    assert road.status()["camera_fps"] == 15.0  # the page never breaks the drive


def test_a_drive_started_by_hand_is_left_alone(tmp_path):
    project, shim = make_project(tmp_path)
    fake = tmp_path / "fake" / "dms"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text("")
    (fake / "driver_monitor.py").write_text("import time\ntime.sleep(20)\n")
    env = dict(os.environ, PYTHONPATH=str(tmp_path / "fake"))
    hand = subprocess.Popen([sys.executable, "-u", "-m", "dms.driver_monitor", "--preview"],
                            env=env)  # fmt: skip
    grep = subprocess.Popen(["sh", "-c", "sleep 20", "grep", "-m", "dms.driver_monitor"])
    try:
        time.sleep(0.5)
        assert hand.poll() is None
        done = run_auto(project, shim, tmp_path)
        assert "already running (started by hand)" in done.stdout
        assert not (tmp_path / "args").exists()
        assert uw.drive_pids() == [hand.pid]  # the shutdown stops the drive, not the grep
    finally:
        hand.kill()
        grep.kill()
        hand.wait()
        grep.wait()
    done = run_auto(project, shim, tmp_path)  # gone: the next power-on starts one
    assert "starting drive1 " in done.stdout
