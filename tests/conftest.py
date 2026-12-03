"""Shared test helpers. pytest loads conftest.py automatically before running any test.

A fixture is a function marked @pytest.fixture. A test that names it as a parameter
receives its return value - a fresh one for every test.
"""

import pytest

NANOSECONDS_PER_SECOND = 1_000_000_000


class FakeClock:
    """A clock that only moves when told to. sleep() moves it forward instantly.

    It lets timing tests run in microseconds, and give exactly the same result every run.
    """

    def __init__(self, start_s: float = 100.0) -> None:
        self.now_ns = round(start_s * NANOSECONDS_PER_SECOND)

    def monotonic_ns(self) -> int:
        return self.now_ns

    def monotonic(self) -> float:
        return self.now_ns / NANOSECONDS_PER_SECOND

    def sleep(self, seconds: float) -> None:
        self.now_ns += round(seconds * NANOSECONDS_PER_SECOND)


@pytest.fixture
def fake_clock() -> FakeClock:
    return FakeClock()
