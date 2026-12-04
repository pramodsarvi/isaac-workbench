import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


@pytest.fixture(scope="session")
def room():
    from lekiwi_mobile_pick.nav.room import RoomMap

    return RoomMap.load("room.yaml")


@pytest.fixture(scope="session")
def catalog():
    from lekiwi_mobile_pick import scene as S

    return S.load_catalog()


@pytest.fixture(scope="session")
def app_cfg():
    from lekiwi_mobile_pick import paths

    return paths.load_yaml("app.yaml")


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


@pytest.fixture
def fake_clock():
    return FakeClock()


@pytest.fixture
def mock_robot(room, catalog, app_cfg, fake_clock):
    """SafeLeKiwi(MockLeKiwi) with a fake wall clock for the watchdog (the thread never fires on its own)."""
    from lekiwi_mobile_pick.robot import make_robot

    r = make_robot("mock", room, app_cfg, catalog=catalog, clock=fake_clock)
    yield r
    r.close()
