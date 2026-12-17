"""Replay the guild dispatch loop with local templates and no connected device."""
from unittest.mock import Mock

import numpy as np
import pytest

from module.device.resolution import REFERENCE_SIZE
from module.guild.assets import GUILD_DISPATCH_FLEET, GUILD_DISPATCH_FLEET_UNFILLED, GUILD_DISPATCH_RECOMMEND
from module.guild.operations import GuildOperations


def _dispatch_clicks(image, frame_size):
    ops = GuildOperations.__new__(GuildOperations)
    ops.interval_timer = {}
    ops.handle_popup_confirm = Mock(return_value=False)
    ops.device = Mock(image=image, _last_frame_size=frame_size)
    # Two consecutive frames must never issue two recommendation clicks.
    ops.device.screenshot.side_effect = [None, StopIteration]
    try:
        with pytest.raises(StopIteration):
            ops._guild_operations_dispatch_execute()
        return [args[0][0] for args in ops.device.click.call_args_list]
    finally:
        GUILD_DISPATCH_FLEET_UNFILLED.clear_offset()
        GUILD_DISPATCH_FLEET.clear_offset()


def test_scaled_dispatch_recommends_once_on_color_distortion():
    button = GUILD_DISPATCH_FLEET_UNFILLED
    button.ensure_template()
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    x, y, r, b = button.area
    patch = image[y:b, x:r]
    patch[:] = button.image
    # Simulate chroma variation without changing the button's mean color.
    blue = patch[:, :, 2].astype(np.int16)
    blue[:, ::2] += 25
    blue[:, 1::2] -= 25
    patch[:, :, 2] = blue.clip(0, 255)
    assert _dispatch_clicks(image, REFERENCE_SIZE) == []
    assert _dispatch_clicks(image, (3840, 2160)) == [GUILD_DISPATCH_RECOMMEND]
    # A matching label on the wrong background must not request a fleet.
    patch[:] = patch // 2
    assert _dispatch_clicks(image, (3840, 2160)) == []
