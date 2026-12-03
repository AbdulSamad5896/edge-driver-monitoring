"""A pretend wired ELM327 on a real (virtual) serial port, for the tests of serial_link.py.

os.openpty() makes a PSEUDO-TERMINAL: a pair of connected endpoints. The "slave" end has
a path like /dev/pts/5 and behaves like a serial port - pyserial opens it exactly as it
opens /dev/ttyUSB0. The "master" end is ours: a thread reads the commands that arrive
there and writes FakeElm327Adapter's answers back. So the real pyserial, the real reader
thread and the real Elm327 are tested, without a USB adapter.
"""

import os
import threading
import time
import tty

from dms.simulated_obd import FakeElm327Adapter


class PtyAdapter:
    def __init__(self, car=lambda t: 42.0, answers=True, delay_s=0.0):
        self.adapter = FakeElm327Adapter(car)
        self.answers = answers  # False: the CH340 is there, the ELM327 is not (no 12 V)
        self.delay_s = delay_s  # a real adapter needs 30 to 100 ms to ask the car
        self.master, slave = os.openpty()
        tty.setraw(slave)  # no line editing in between: bytes pass as they are
        self.path = os.ttyname(slave)
        self._slave = slave
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self):
        try:
            self._loop()
        except OSError:
            pass  # unplugged: our end was closed under us

    def _loop(self):
        buffer = b""
        while not self._stop.is_set():
            buffer += os.read(self.master, 256)
            while b"\r" in buffer:
                line, buffer = buffer.split(b"\r", 1)
                command = line.decode("ascii", "replace").strip()
                if not self.answers:
                    continue
                if not command:  # a lone carriage return: just the prompt
                    os.write(self.master, b"\r>")
                    continue
                if command.upper() == "ATI":
                    os.write(self.master, b"ATI\rELM327 v1.5\r\r>")
                    continue
                time.sleep(self.delay_s)
                os.write(self.master, self.adapter.answer(command).encode("ascii"))

    def unplug(self):
        """Pull the cable: close our end. The other end's read() now fails."""
        self._stop.set()
        os.close(self.master)
        os.close(self._slave)

    def close(self):
        if not self._stop.is_set():
            self.unplug()
