"""Automated tests for dms.driver_lock: which face is the driver (update 0.7.8).

The boxes come from drive 10's snapshots (a 1280x720 picture): the driver on the right of
the picture, the passenger at the left edge, where the wide-angle lens makes faces LARGER.
"""

import numpy as np
import pytest

from dms.driver_lock import DriverLock, SeatSettings, box_iou
from dms.face_detection import FaceDetection

W, H = 1280, 720
DRIVER = (750.0, 165.0, 882.0, 343.0)  # x1, y1, x2, y2: centre x 0.64, width 0.103
PASSENGER = (105.0, 120.0, 258.0, 310.0)  # centre x 0.14, width 0.12: larger than the driver
REAR = (560.0, 200.0, 620.0, 270.0)  # right of the middle, small: a back-seat passenger
CALIBRATED = SeatSettings(center_x=0.64, center_y=0.35, face_width=0.103)


def face(box, score=0.9):
    return FaceDetection(tuple(box), score, np.zeros((5, 2)))


def moved(box, dx=0.0, dy=0.0):
    return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


def test_the_passenger_is_never_the_driver_even_when_larger():
    lock = DriverLock()
    driver, passenger = face(DRIVER), face(PASSENGER)
    assert passenger.area > driver.area  # what fooled the old "largest face" rule
    pick = lock.pick([passenger, driver], W, H, now=0.0)
    assert pick.driver is driver and pick.reason == "seat" and pick.faces == 2


def test_no_face_in_the_seat_means_no_driver_never_the_passenger():
    """The driver hides his face or steps out: no driver - not the passenger."""
    lock = DriverLock(CALIBRATED)
    assert lock.pick([face(DRIVER), face(PASSENGER)], W, H, 0.0).driver is not None
    pick = lock.pick([face(PASSENGER)], W, H, 0.1)
    assert pick.driver is None and pick.reason == "no face in seat" and pick.faces == 1
    assert lock.pick([], W, H, 0.2).reason == "no face"


def test_a_back_seat_passenger_is_too_small_once_the_seat_is_known():
    lock = DriverLock(CALIBRATED)
    assert lock.pick([face(REAR)], W, H, 0.0).driver is None
    driver = face(DRIVER)
    assert lock.pick([face(REAR), driver], W, H, 0.1).driver is driver


def test_someone_leaning_in_front_of_the_camera_is_too_large():
    huge = (600.0, 50.0, 900.0, 450.0)  # 0.23 wide: more than 1.8 x the driver's face
    assert DriverLock(CALIBRATED).pick([face(huge)], W, H, 0.0).driver is None


def test_the_driver_may_move_his_head_within_the_seat():
    lock = DriverLock(CALIBRATED)
    for dx, dy in ((-180, 0), (150, 0), (0, 150), (0, -100)):  # leaning, slouching
        assert lock.pick([face(moved(DRIVER, dx, dy))], W, H, 0.0).driver is not None


def test_tracking_keeps_the_same_face_when_two_are_in_the_seat_zone():
    lock = DriverLock(CALIBRATED)
    first = face(moved(DRIVER, 120, 0))  # the driver, leaning towards the door
    assert lock.pick([first], W, H, 0.0).driver is first
    near_centre = face(moved(DRIVER, -60, 0))  # another face closer to the seat's centre
    follow = face(moved(DRIVER, 125, 2))  # the driver, a frame later
    pick = lock.pick([near_centre, follow], W, H, 0.03)
    assert pick.driver is follow and pick.reason == "same face"


def test_after_losing_the_face_the_face_nearest_the_seat_wins():
    lock = DriverLock(CALIBRATED)
    lock.pick([], W, H, 0.0)
    near, far = face(moved(DRIVER, 10, 0)), face(moved(DRIVER, 150, 0))
    assert lock.pick([far, near], W, H, 0.1).driver is near


def test_without_calibration_the_seat_is_learned_in_the_first_20_s():
    lock = DriverLock()
    assert lock.seat is None
    driver = face(DRIVER)
    for n in range(700):  # 23 s at 30 frames a second
        lock.pick([driver], W, H, n / 30)
    seat = lock.seat
    assert seat is not None
    assert seat.x == pytest.approx(0.6375, abs=1e-3) and seat.width == pytest.approx(
        0.103, abs=1e-3
    )
    # Now the back-seat passenger is too small, like with a calibrated seat
    assert lock.pick([face(REAR)], W, H, 30.0).driver is None


def test_a_few_glimpses_do_not_teach_the_seat():
    lock = DriverLock()
    lock.pick([face(DRIVER)], W, H, 0.0)
    lock.pick([face(DRIVER)], W, H, 25.0)  # 25 s apart, but only 2 frames
    assert lock.seat is None


def test_a_bumped_camera_relaxes_to_the_side_rule_after_30_s():
    lock = DriverLock(CALIBRATED)
    shifted = face(moved(DRIVER, -260, 0))  # the camera turned: the face sits elsewhere
    assert lock.pick([shifted], W, H, 0.0).driver is None
    assert lock.pick([shifted], W, H, 29.0).driver is None
    pick = lock.pick([shifted], W, H, 30.5)
    assert pick.driver is shifted and pick.reason == "seat relaxed"
    # the passenger alone never starts the safety valve: he is not on the driver's side
    other = DriverLock(CALIBRATED)
    for t in (0.0, 40.0, 80.0):
        assert other.pick([face(PASSENGER)], W, H, t).driver is None


def test_a_right_hand_drive_car_uses_the_left_side():
    lock = DriverLock(SeatSettings(driver_side="left"))
    mirrored = (W - DRIVER[2], DRIVER[1], W - DRIVER[0], DRIVER[3])
    pick = lock.pick([face(mirrored), face(moved(PASSENGER, 900, 0))], W, H, 0.0)
    assert pick.driver is not None and pick.driver.center[0] < W / 2


def test_side_any_switches_the_side_rule_off():
    lock = DriverLock(SeatSettings(driver_side="any"))
    assert lock.pick([face(PASSENGER)], W, H, 0.0).driver is not None


def test_box_iou():
    assert box_iou(DRIVER, DRIVER) == pytest.approx(1.0)
    assert box_iou(DRIVER, PASSENGER) == 0.0
    half = moved(DRIVER, (DRIVER[2] - DRIVER[0]) / 2, 0)
    assert box_iou(DRIVER, half) == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"driver_side": "middle"},
        {"side_limit": 1.2},
        {"min_size": 1.2},
        {"center_x": 0.5},  # the seat comes as three numbers together
    ],
)
def test_wrong_seat_settings_are_refused(kwargs):
    with pytest.raises(ValueError):
        SeatSettings(**kwargs)
