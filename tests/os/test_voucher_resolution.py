from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from module.device.resolution import REFERENCE_SIZE
from module.os.tasks.voucher import EXCHANGE_CHECK, EXCHANGE_ENTER, OpsiVoucher
from module.ui.ui import RESET_TICKET_POPUP, UI


def test_voucher_entry_does_not_wait_for_zone_text():
    task = OpsiVoucher.__new__(OpsiVoucher)
    task.loop = Mock(side_effect=[iter([None])])
    task.is_in_globe = Mock(return_value=True)
    task.ui_click = Mock()
    task._os_voucher_enter()
    task.is_in_globe.assert_called_once()
    task.ui_click.assert_called_once_with(click_button=EXCHANGE_ENTER, check_button=EXCHANGE_CHECK,
                                          offset=(200, 20), retry_wait=3, skip_first_screenshot=True)


def test_pinned_zone_still_required_for_navigation():
    task = OpsiVoucher.__new__(OpsiVoucher)
    task.loop = Mock(side_effect=[iter([None]), iter([None, None])])
    task.is_in_globe = Mock(return_value=True)
    task.is_zone_pinned = Mock(side_effect=[False, True])
    task.os_map_goto_globe(unpin=False)
    assert task.is_zone_pinned.call_count == 2


def test_reset_ticket_fallback_requires_scaled_cn_text_and_close_button():
    ui = UI.__new__(UI)
    ui.config = SimpleNamespace(SERVER='cn')
    ui.interval_timer = {}
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    ui.device = Mock(image=frame, _last_frame_size=REFERENCE_SIZE)
    button = RESET_TICKET_POPUP
    button.ensure_template()
    x, y, right, bottom = button.area
    patch = frame[y:bottom, x:right]
    patch[:] = button.image
    blue = patch[:, :, 2].astype(np.int16)
    blue[:, ::2] += 65
    blue[:, 1::2] -= 65
    patch[:, :, 2] = blue.clip(0, 255)
    close = frame[178:209, 871:918]
    try:
        close[:] = (204, 87, 79)
        assert not ui.ui_page_os_popups()
        ui.device._last_frame_size = (3840, 2160)
        close[:] = 0
        assert not ui.ui_page_os_popups()
        close[:] = (204, 87, 79)
        ui.config.SERVER = 'en'
        assert not ui.ui_page_os_popups()
        ui.config.SERVER = 'cn'
        assert ui.ui_page_os_popups()
        assert not ui.ui_page_os_popups()
        ui.device.click.assert_called_once_with(button)
    finally:
        button.clear_offset()
