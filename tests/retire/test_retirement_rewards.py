from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from module.retire.retirement import (DOCK_CHECK, EQUIP_CONFIRM_2, GET_ITEMS_1,
                                      GET_ITEMS_1_RETIREMENT_SAVE, IN_RETIREMENT_CHECK, Retirement)
from module.ui.assets import BACK_ARROW


def frame(*buttons):
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    for button in buttons:
        button.ensure_template()
        x, y, right, bottom = button.area
        image[y:bottom, x:right] = button.image
    return image


def replay(first, *rest):
    task = Retirement.__new__(Retirement)
    task.config = SimpleNamespace(OldRetire_SR=False, OldRetire_SSR=False, Retirement_RetireMode='old_retire')
    task.interval_timer = {}
    task.device = Mock(image=first)
    frames = iter(rest)

    def screenshot():
        task.device.image = next(frames)

    task.device.screenshot.side_effect = screenshot
    return task


@pytest.mark.parametrize('mode', ['one_click_retire', 'old_retire'])
def test_disassembly_reward_precedes_visible_retirement_page(mode):
    reward = frame(GET_ITEMS_1, IN_RETIREMENT_CHECK)
    task = replay(frame(EQUIP_CONFIRM_2), reward, reward, frame(IN_RETIREMENT_CHECK))
    task.config.Retirement_RetireMode = mode
    task.config.SERVER = 'cn'
    task._retirement_confirm()
    assert task.device.click.call_args_list == [call(EQUIP_CONFIRM_2), call(GET_ITEMS_1_RETIREMENT_SAVE)]
    assert task.device.screenshot.call_count == 3


def test_equipment_confirmation_allows_a_second_reward_without_waiting(monkeypatch):
    monkeypatch.setattr('module.base.timer.time', lambda: 1000.)
    task = replay(frame(GET_ITEMS_1), frame(EQUIP_CONFIRM_2), frame(GET_ITEMS_1), frame(IN_RETIREMENT_CHECK))
    task._retirement_confirm()
    assert task.device.click.call_args_list == [
        call(GET_ITEMS_1_RETIREMENT_SAVE), call(EQUIP_CONFIRM_2), call(GET_ITEMS_1_RETIREMENT_SAVE)
    ]


def test_late_reward_blocks_back_even_during_click_cooldown():
    reward = frame(GET_ITEMS_1, IN_RETIREMENT_CHECK, BACK_ARROW)
    task = replay(frame(IN_RETIREMENT_CHECK), reward, reward, frame(IN_RETIREMENT_CHECK, BACK_ARROW), frame())
    task._retirement_quit()
    assert task.device.click.call_args_list == [call(GET_ITEMS_1_RETIREMENT_SAVE), call(BACK_ARROW)]
    assert task.device.screenshot.call_count == 4


@pytest.mark.parametrize('page', [IN_RETIREMENT_CHECK, DOCK_CHECK])
def test_return_without_rewards_does_not_click_back_on_destination(page):
    task = replay(frame(page, BACK_ARROW), frame(BACK_ARROW))
    task._retirement_quit()
    task.device.click.assert_called_once_with(BACK_ARROW)


def test_reward_obscures_entire_dock():
    task = replay(frame(GET_ITEMS_1), frame(BACK_ARROW))
    task._retirement_quit()
    task.device.click.assert_called_once_with(GET_ITEMS_1_RETIREMENT_SAVE)
