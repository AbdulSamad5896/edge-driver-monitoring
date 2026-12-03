"""Hardware test: the real OBD adapter, in the car, with the ignition on (Stage 6).

Skipped unless DMS_OBD_DEVICE says which adapter to use (Step 14), because it needs the
car with the ignition on:

    pytest tests/test_obd_hardware.py -rs
    DMS_OBD_TEST=1 pytest tests/test_obd_hardware.py -rs     # the wired USB adapter
"""

import asyncio
import os

import pytest

from dms.ble_link import open_elm327
from dms.obd_check import judge, measure
from dms.serial_link import open_serial_elm327, saved_port
from dms.speed_source import saved_device

DEVICE = saved_device()


@pytest.mark.hardware
@pytest.mark.skipif(not DEVICE, reason="set DMS_OBD_DEVICE to the adapter's address (in the car)")
def test_the_real_adapter_delivers_the_speed():
    async def check():
        async with open_elm327(DEVICE) as elm:
            return await measure(elm, 5.0, progress=lambda line: None)

    result = asyncio.run(check())
    passed, reason = judge(result)
    assert passed, reason


# Wired OBD update: the USB adapter. Only when you ask for it (DMS_OBD_TEST=1), because
# DMS_OBD_PORT stays set at your desk too - and there the car is not running.
PORT_TEST = os.environ.get("DMS_OBD_TEST") == "1"


@pytest.mark.hardware
@pytest.mark.skipif(not PORT_TEST, reason="in the car, ignition on: DMS_OBD_TEST=1 pytest ...")
def test_the_real_usb_adapter_delivers_the_speed():
    async def check():
        async with open_serial_elm327(saved_port()) as elm:
            return await measure(elm, 5.0, progress=lambda line: None)

    result = asyncio.run(check())
    passed, reason = judge(result)
    assert passed, reason
