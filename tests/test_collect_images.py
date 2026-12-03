"""Automated tests for dms.collect_images, with FakeCamera frames."""

import cv2
import numpy as np
import pytest

from dms import collect_images as ci
from dms.camera import Frame

SECOND = 1_000_000_000


def frame(seconds, index=0):
    return Frame(np.zeros((720, 1280, 3), dtype=np.uint8), round(seconds * SECOND), index)


def test_one_picture_per_interval_of_camera_time(tmp_path):
    saver = ci.PictureSaver(tmp_path, every_s=1.0, prefix="img")
    for n in range(91):  # 3 s at 30 fps
        saver(frame(10 + n / 30, n))
    # at 10.0, 11.0, 12.0 and 13.0 s of camera time
    assert [p.name for p in saver.saved] == [f"img_{n:05d}.jpg" for n in range(4)]
    assert cv2.imread(str(saver.saved[0])).shape == (720, 1280, 3)
    assert saver.progress_text() == "saved 4"


def test_main_simulated(tmp_path, capsys):
    out = tmp_path / "pictures"
    assert ci.main(["--simulated", "--seconds", "1.2", "--every", "0.5", "--out", str(out)]) == 0
    saved = sorted(out.glob("img_*.jpg"))
    assert len(saved) == 3  # at 0, 0.5 and 1.0 s
    assert f"Saved 3 pictures in {out}/" in capsys.readouterr().out


@pytest.mark.parametrize("options", [["--seconds", "0"], ["--every", "-1"]])
def test_bad_options(options):
    with pytest.raises(SystemExit) as stop:
        ci.main(["--simulated", *options])
    assert stop.value.code == 2
