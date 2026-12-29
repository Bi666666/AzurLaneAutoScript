"""Exercise both uses of the daily quick battle button on normalized frames."""
from unittest.mock import Mock

import numpy as np

from module.daily.daily import DAILY_SKIP, Daily
from module.device.resolution import REFERENCE_SIZE


def test_scaled_quick_battle_color_and_interval():
    DAILY_SKIP.ensure_template()
    daily = Daily.__new__(Daily)
    daily.interval_timer = {}
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    daily.device = Mock(image=frame, _last_frame_size=REFERENCE_SIZE)
    x, y, right, bottom = DAILY_SKIP.area
    patch = frame[y:bottom, x:right]
    patch[:] = DAILY_SKIP.image
    try:
        assert daily._daily_skip_visible()
        # Chroma distortion reduces RGB correlation while preserving the lettering.
        blue = patch[:, :, 2].astype(np.int16)
        blue[:, ::2] += 65
        blue[:, 1::2] -= 65
        patch[:, :, 2] = blue.clip(0, 255)
        assert not daily._daily_skip_visible()
        daily.device._last_frame_size = (3840, 2160)
        assert daily._daily_skip_visible(interval=5)
        assert not daily._daily_skip_visible(interval=5)
        # Checking for the end of a quick battle should not reset the click timer.
        assert daily._daily_skip_visible()
        assert not daily._daily_skip_visible(interval=5)
        patch[:] = patch // 2
        assert not daily._daily_skip_visible()
    finally:
        DAILY_SKIP.clear_offset()
