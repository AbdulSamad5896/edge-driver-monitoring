"""Automated tests for dms.build_dataset, on tiny datasets made up inside each test."""

import cv2
import numpy as np
import pytest

from dms import build_dataset as bd


def picture(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.zeros((8, 8, 3), dtype=np.uint8))


def labels(path, *lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{line}\n" for line in lines))


@pytest.fixture
def roboflow(tmp_path):
    """A Roboflow-style export: data.yaml with a flow list, train/valid/test folders."""
    source = tmp_path / "fleet"
    (source).mkdir()
    (source / "data.yaml").write_text(
        "train: ../train/images\nval: ../valid/images\n\nnc: 4\n"
        "names: ['Phone', 'drowsiness', 'Seat-Belt', 'cigarette']\n\nroboflow:\n  version: 1\n"
    )
    picture(source / "train/images/a.jpg")
    labels(source / "train/labels/a.txt", "0 0.5 0.5 0.1 0.2", "1 0.5 0.5 0.9 0.9")
    picture(source / "train/images/b.jpg")
    labels(source / "train/labels/b.txt", "2 0.4 0.6 0.3 0.5", "3 0.5 0.4 0.05 0.02")
    picture(source / "valid/images/a.jpg")  # same name as in train: must not collide
    labels(source / "valid/labels/a.txt", "2 0.4 0.6 0.3 0.5")
    picture(source / "test/images/c.png")  # no label file: a background picture
    (source / "test/images/broken.jpg").write_bytes(b"half a download")  # skipped, counted
    return source


@pytest.fixture
def flat(tmp_path):
    """A Label Studio-style export: classes.txt, images/ and labels/, no splits."""
    source = tmp_path / "own"
    (source / "images").mkdir(parents=True)
    (source / "classes.txt").write_text("seatbelt\nphone\n")
    for n in range(20):
        picture(source / f"images/car_{n:02d}.jpg")
        labels(source / f"labels/car_{n:02d}.txt", "0 0.5 0.7 0.4 0.5")
    return source


def test_names_in_the_three_yaml_forms(tmp_path):
    where = tmp_path / "data.yaml"
    assert bd.parse_yaml_names("names: ['a', \"b c\"]\n", where) == ["a", "b c"]
    assert bd.parse_yaml_names("nc: 2\nnames:\n  - a\n  - b\nx: 1\n", where) == ["a", "b"]
    assert bd.parse_yaml_names("names:\n  0: a  # first\n  1: b\n", where) == ["a", "b"]
    assert bd.parse_yaml_names("names: [a,\n  b]\n", where) == ["a", "b"]
    with pytest.raises(bd.DatasetError, match="no names"):
        bd.parse_yaml_names("nc: 2\n", where)


def test_label_lines():
    assert bd.parse_label_line("1 0.5 0.5 0.2 0.4") == (1, 0.5, 0.5, 0.2, 0.4)
    # a polygon (segmentation export) becomes the box around it
    cls, cx, cy, w, h = bd.parse_label_line("0 0.1 0.2 0.3 0.2 0.3 0.6 0.1 0.6")
    assert (cls, cx, cy, w, h) == pytest.approx((0, 0.2, 0.4, 0.2, 0.4))
    for broken in ("", "x 0.5 0.5 0.1 0.1", "1 0.5 0.5 0.1", "1 0.5 0.5 0 0.1", "1 2 2 .1 .1"):
        assert bd.parse_label_line(broken) is None


def test_mapping_with_aliases_and_overrides():
    names = ["Phone", "drowsiness", "Seat-Belt", "Mobile_Phone"]
    assert bd.class_mapping(names, {}) == {
        "Phone": "phone",
        "drowsiness": "drop",
        "Seat-Belt": "seatbelt",
        "Mobile_Phone": "phone",
    }
    assert bd.class_mapping(["belt"], {"belt": "drop"}) == {"belt": "drop"}


def test_build_merges_sources(tmp_path, roboflow, flat):
    out = tmp_path / "dms_objects"
    text = bd.build([roboflow, flat], out, calib=5)

    # Every picture is copied once, with a unique name, into train or val.
    train = sorted(p.name for p in (out / "images/train").iterdir())
    val = sorted(p.name for p in (out / "images/val").iterdir())
    assert "fleet_train_a.jpg" in train and "fleet_valid_a.jpg" in val
    assert "fleet_test_c.png" in val
    assert len(train) + len(val) == 4 + 20
    assert 1 <= sum(name.startswith("own_") for name in val) <= 8  # about 15 % of 20

    # Class numbers are translated to ours (0 phone, 1 cigarette, 2 seatbelt).
    assert (out / "labels/train/fleet_train_a.txt").read_text() == (
        "0 0.500000 0.500000 0.100000 0.200000\n"  # Phone; drowsiness dropped
    )
    assert (out / "labels/train/fleet_train_b.txt").read_text().splitlines()[0].startswith("2 ")
    assert (out / "labels/train/fleet_train_b.txt").read_text().splitlines()[1].startswith("1 ")
    assert (out / "labels/val/fleet_test_c.txt").read_text() == ""  # background picture
    own = next((out / "labels").glob("*/own_all_car_00.txt"))
    assert own.read_text().startswith("2 ")  # seatbelt was class 0 in classes.txt

    data = (out / "data.yaml").read_text()
    assert f"path: {out.resolve()}" in data
    assert "train: images/train\nval: images/val\nnames:\n  0: phone\n  1: cigarette\n" in data
    assert len(list((out / "calib").iterdir())) == 5
    previews = list((out / "preview").iterdir())
    assert len(previews) == len(train) and cv2.imread(str(previews[0])) is not None

    assert "classes dropped : drowsiness" in text
    assert "picture sizes   : 8x8 (4)   (unreadable files 1)" in text
    assert "NOTE: " in text  # far fewer than 1500 boxes per class
    assert (out / "report.txt").read_text().startswith("Source fleet")


def test_build_refuses_to_overwrite(tmp_path, roboflow):
    out = tmp_path / "dms_objects"
    bd.build([roboflow], out, calib=1)
    with pytest.raises(bd.DatasetError, match="rm -r"):
        bd.build([roboflow], out)


def test_a_source_without_class_names_is_explained(tmp_path):
    (tmp_path / "x/images").mkdir(parents=True)
    with pytest.raises(bd.DatasetError, match="no data.yaml or classes.txt"):
        bd.build([tmp_path / "x"], tmp_path / "out")


def test_the_command_line(tmp_path, roboflow, capsys):
    out = tmp_path / "ds"
    assert bd.main([str(roboflow), "--out", str(out), "--map", "drowsiness=drop"]) == 0
    assert "Dataset written to" in capsys.readouterr().out
    assert bd.main([str(roboflow), "--out", str(out)]) == 1  # exists now
    with pytest.raises(SystemExit):
        bd.main([str(roboflow), "--out", str(out), "--map", "x=dog"])
