"""Offline only. No emulator, live configuration or ADB client is created."""
from types import SimpleNamespace
from unittest.mock import Mock, call

import cv2
import numpy as np
import pytest
from lxml import etree

from module.base.base import ModuleBase
from module.device.control import Control
from module.device.method.maatouch import MaatouchBuilder
from module.device.method.minitouch import CommandBuilder
from module.device.method.nemu_ipc import NemuIpcImpl
from module.device.method.utils import HierarchyButton
from module.device.resolution import REFERENCE_SIZE, scale_point
from module.device.screenshot import Screenshot
from module.exception import RequestHumanTakeover
from module.handler.assets import AUTO_SEARCH_CHECK, AUTO_SEARCH_TITLE, AUTO_SEARCH_TITLE2, CLEAR_MODE_CHECK, CLEAR_MODE_TITLE
from module.handler.fast_forward import AUTO_SEARCH, CLEAR_MODE
from module.ui.assets import MAIN_GOTO_FLEET


class OfflineDevice(Screenshot, Control):
    def __init__(self):
        self.config = SimpleNamespace(
            Emulator_Serial='offline', Emulator_ScreenshotMethod='ADB',
            Emulator_ControlMethod='ADB', Emulator_ScreenshotDedithering=False,
            Error_SaveError=True, Error_ScreenshotLength=2, DEVICE_OVER_HTTP=False)
        self._screenshot_interval = Mock()
        self.adb_shell = Mock()
        self.sleep = Mock()
        self.u2 = Mock()
        self.get_orientation = Mock()
        self.app_is_running = Mock(return_value=True)

    def frame(self, image, method='ADB'):
        self.config.Emulator_ScreenshotMethod = method
        self.screenshot_methods = {method: lambda: image}
        return self.screenshot()


@pytest.fixture
def device():
    return OfflineDevice()


@pytest.fixture
def reference():
    return cv2.cvtColor(cv2.imread('assets/cn/ui/MAIN_GOTO_FLEET.png'), cv2.COLOR_BGR2RGB)


@pytest.mark.parametrize('size', [REFERENCE_SIZE, (1600, 900), (1920, 1080), (2560, 1440),
                                  (3200, 1800), (3840, 2160), (4096, 2304), (7680, 4320)])
def test_template_and_history(device, reference, size):
    native = cv2.resize(reference, size, interpolation=cv2.INTER_LINEAR)
    device.orientation = 1  # Android rotation, but the buffer is already landscape.
    result = device.frame(native)
    assert result.shape == (720, 1280, 3)
    assert device.display_size == size
    assert device.display_point(640, 360) == (size[0] // 2, size[1] // 2)
    assert device.screenshot_deque[-1]['image'] is result
    assert MAIN_GOTO_FLEET.match(result, offset=(5, 5))
    if size == REFERENCE_SIZE:
        assert result is native
    # The mapped click must hit the same button in the original frame.
    x, y = device.display_point(890, 390)
    assert int(859 * size[0] / 1280) <= x < int(936 * size[0] / 1280)
    assert int(372 * size[1] / 720) <= y < int(410 * size[1] / 720)


@pytest.mark.parametrize('orientation, rotation', [(1, cv2.ROTATE_90_CLOCKWISE),
                                                   (3, cv2.ROTATE_90_COUNTERCLOCKWISE)])
def test_portrait_capture(device, reference, orientation, rotation):
    native = cv2.resize(reference, (1920, 1080))
    device.get_orientation.side_effect = lambda: setattr(device, 'orientation', orientation)
    result = device.frame(cv2.rotate(native, rotation))
    assert device.display_size == (1920, 1080)
    assert MAIN_GOTO_FLEET.match(result, offset=(5, 5))


@pytest.mark.parametrize('size', [(1024, 576), (1920, 1200), (3440, 1440), (1024, 768)])
def test_invalid_frame_after_valid_frame(device, reference, size):
    device.frame(reference)
    with pytest.raises(RequestHumanTakeover):
        device.frame(cv2.resize(reference, size))
    assert len(device.screenshot_deque) == 1
    device.adb_shell.assert_not_called()
    device.resolution_uiautomator2 = Mock(return_value=size)
    with pytest.raises(RequestHumanTakeover):
        device.resolution_check_uiautomator2()


def test_scrcpy_stream_keeps_native_input_size(device, reference):
    device.resolution_uiautomator2 = Mock(return_value=(1080, 1920))
    assert device.resolution_check_uiautomator2() == (1080, 1920)
    device.frame(reference, 'scrcpy')
    device.click_adb(640, 360)
    device.adb_shell.assert_called_once_with(['input', 'tap', 960, 540])
    device.frame(reference, 'ADB')
    assert device.display_point(640, 360) == (640, 360)


def test_adb_gestures_and_drag_fallback(device, reference, monkeypatch):
    device.frame(cv2.resize(reference, (1920, 1080)))
    monkeypatch.setattr('module.device.control.random_rectangle_point', lambda box: box[:2])
    button = SimpleNamespace(button=(100, 200, 101, 201))
    device.click(button)
    device.long_click(button, duration=1)
    device.swipe((20, 40), (60, 80), duration=0.2)
    device.drag((20, 40), (60, 80), point_random=(0, 0, 0, 0))
    assert device.adb_shell.call_args_list == [
        call(['input', 'tap', 150, 300]),
        call(['input', 'swipe', 150, 300, 150, 300, 1000]),
        call(['input', 'swipe', 30, 60, 90, 120, 500]),
        call(['input', 'swipe', 30, 60, 90, 120, 500]),
        call(['input', 'tap', 90, 120]),
    ]


def test_native_bounds_do_not_scale_twice(device, monkeypatch):
    device.display_size = (2560, 1440)
    nodes = etree.fromstring(b'<hierarchy><node bounds="[1810,950][1900,996]"/></hierarchy>')
    monkeypatch.setattr('module.device.control.random_rectangle_point', lambda box: box[:2])
    device.click(HierarchyButton(nodes, '//node'))
    device.adb_shell.assert_called_once_with(['input', 'tap', 1810, 950])


def test_u2_motion_and_hermit(device):
    device.display_size = (1920, 1080)
    device.click_uiautomator2(100, 100)
    device.long_click_uiautomator2(100, 200, 1)
    device.swipe_uiautomator2((10, 20), (30, 40), 0.5)
    device._drag_along([(0, 0, 0), (10, 20, 0), (30, 40, 0)])
    assert device.u2.mock_calls == [
        call.click(150, 150), call.long_click(150, 300, duration=1),
        call.swipe(15, 30, 45, 60, duration=0.5),
        call.touch.down(0, 0), call.touch.move(15, 30), call.touch.up(45, 60)]
    device.hermit_send = Mock()
    device.click_hermit(100, 200)
    device.hermit_send.assert_called_once_with('/click', x=150, y=300)


def test_ipc_and_touch_builders(device):
    device.display_size = (1920, 1080)
    ipc = SimpleNamespace(width=1920, height=1080)
    assert NemuIpcImpl.convert_xy(ipc, 640, 360) == (540, 960)
    device.max_x, device.max_y = device.display_size
    for builder in (MaatouchBuilder(device), CommandBuilder(device)):
        assert builder.convert(640, 360) == (960, 540)
    device.max_x, device.max_y = (1080, 1920)
    device.orientation = 1
    assert CommandBuilder(device).convert(640, 360) == (540, 960)


def test_edge_clipping():
    assert scale_point(-10, 800, (3840, 2160)) == (0, 2159)
    assert scale_point(1300, -1, (3840, 2160)) == (3839, 0)


def test_native_adb_png_to_tap(device, reference):
    image = cv2.resize(reference, (3840, 2160))
    ok, png = cv2.imencode('.png', cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    assert ok
    device.adb_shell.return_value = png.tobytes()
    assert MAIN_GOTO_FLEET.match(device.screenshot(), offset=(5, 5))
    device.click(MAIN_GOTO_FLEET)
    tap = device.adb_shell.call_args[0][0]
    assert tap[:2] == ['input', 'tap']
    x1, y1, x2, y2 = MAIN_GOTO_FLEET.button
    assert 3 * x1 <= tap[2] <= 3 * x2 and 3 * y1 <= tap[3] <= 3 * y2


def test_raw_capture_without_benchmark(device):
    device.config.Emulator_ScreenshotMethod = 'DroidCast_raw'
    device.is_mumu_over_version_356 = False
    device.droidcast_raw_url = Mock(return_value='offline')
    device.droidcast_session = Mock()
    device.droidcast_session.get.return_value.content = np.full((1080, 1920), 65535, np.uint16).tobytes()
    device.resolution_uiautomator2 = Mock(return_value=(1920, 1080))
    assert device.screenshot().shape == (720, 1280, 3)
    assert device.display_size == (1920, 1080)
    device.screenshot()
    device.resolution_uiautomator2.assert_called_once_with()


def test_resolution_switch_and_no_cross_device_state(device, reference):
    for size in [(1920, 1080), (3840, 2160), REFERENCE_SIZE]:
        device.frame(cv2.resize(reference, size))
        assert device.display_size == size
        assert OfflineDevice().display_size == REFERENCE_SIZE


def test_mumu_droidcast_raw_portrait_buffer(device):
    device.config.Emulator_ScreenshotMethod = 'DroidCast_raw'
    device.is_mumu_over_version_356 = True
    device.droidcast_width, device.droidcast_height = 1080, 1920
    device.orientation = 1
    device.droidcast_raw_url = Mock(return_value='offline')
    device.droidcast_session = Mock()
    portrait = np.zeros((1920, 1080), np.uint16)
    portrait[:960] = 65535
    device.droidcast_session.get.return_value.content = portrait.tobytes()
    image = device.screenshot()
    assert device.display_size == (1920, 1080)
    assert image.shape == (720, 1280, 3)
    assert image[360, 320, 0] == 0 and image[360, 960, 0] == 255


def test_mumu_ipc_capture_and_input(device, reference):
    device.config.Emulator_ScreenshotMethod = 'nemu_ipc'
    device.config.Emulator_ControlMethod = 'nemu_ipc'
    device.nemu_ipc = Mock()
    device.adb_shell.return_value = 'Physical size: 1440x2560'
    native = cv2.resize(reference, (2560, 1440))
    device.nemu_ipc.screenshot.return_value = cv2.cvtColor(cv2.flip(native, 0), cv2.COLOR_RGB2RGBA)
    assert MAIN_GOTO_FLEET.match(device.screenshot(), offset=(5, 5))
    ipc = SimpleNamespace(width=2560, height=1440)
    device.click_nemu_ipc(100, 260)
    args = device.nemu_ipc.down.call_args[0]
    assert NemuIpcImpl.convert_xy(ipc, *args) == (920, 200)
    device.nemu_ipc.up.assert_called_once_with()


def test_ipc_capture_and_adb_control_have_different_sizes(device, reference):
    native = cv2.resize(reference, (1920, 1080))
    physical = 'Physical size: 1080x1920\r\n'
    # Same IPC framebuffer before and after changing the Android override.
    for override, logical in [('2160x3840', (3840, 2160)), ('720x1280', (1280, 720)),
                              ('', (1920, 1080))]:
        device.adb_shell.return_value = physical + ('Override size: ' + override if override else '')
        assert device.frame(native, method='nemu_ipc').shape == (720, 1280, 3)
        assert device.display_size == logical
        device.click_adb(640, 360)
        device.adb_shell.assert_called_with(['input', 'tap', logical[0] // 2, logical[1] // 2])
    device.adb_shell.return_value = physical + 'Override size: 2160x3840'
    device.frame(native, method='nemu_ipc')
    device.swipe_adb((530, 566), (530, 235), duration=0.6)
    device.adb_shell.assert_called_with(['input', 'swipe', 1590, 1698, 1590, 705, 600])


@pytest.mark.parametrize('output', ['Permission denied', 'Physical size: 1080x1920\nOverride size: 1920x1200'])
def test_ipc_rejects_ambiguous_input_size(device, reference, output):
    device.adb_shell.return_value = output
    with pytest.raises(RequestHumanTakeover):
        device.frame(reference, method='nemu_ipc')
    device.adb_shell.assert_called_once_with(['wm', 'size'])


@pytest.mark.parametrize('capture', ['ADB', 'nemu_ipc'])
def test_ipc_input_falls_back_only_while_sizes_differ(device, reference, monkeypatch, capture):
    device.config.Emulator_ControlMethod = 'nemu_ipc'
    device.nemu_ipc = Mock()
    monkeypatch.setattr('module.device.control.random_rectangle_point', lambda box: box[:2])
    button = SimpleNamespace(button=(100, 200, 101, 201))
    physical = 'Physical size: 1080x1920'
    device.adb_shell.return_value = physical + '\nOverride size: 2160x3840'
    frame = cv2.resize(reference, (1920, 1080))
    device.frame(frame if capture == 'nemu_ipc' else cv2.resize(reference, (3840, 2160)), capture)
    assert device.config.Emulator_ControlMethod == 'nemu_ipc'
    assert device.control_method == 'ADB'
    device.click(button)
    device.long_click(button, duration=1)
    device.swipe((20, 40), (60, 80), duration=0.2)
    device.drag((20, 40), (60, 80), point_random=(0, 0, 0, 0))
    assert device.adb_shell.call_args_list == [
        call(['wm', 'size']),
        call(['input', 'tap', 300, 600]),
        call(['input', 'swipe', 300, 600, 300, 600, 1000]),
        call(['input', 'swipe', 60, 120, 180, 240, 500]),
        call(['input', 'swipe', 60, 120, 180, 240, 500]),
        call(['input', 'tap', 180, 240]),
    ]
    device.nemu_ipc.down.assert_not_called()
    device.adb_shell.return_value = physical
    device.frame(frame, capture)
    assert device.control_method == 'nemu_ipc'
    device.click(button)
    device.nemu_ipc.down.assert_called_once_with(100, 200)
    device.nemu_ipc.up.assert_called_once_with()


@pytest.mark.parametrize('switch,title,check,on_color,off_color', [
    (CLEAR_MODE, CLEAR_MODE_TITLE, CLEAR_MODE_CHECK, (130, 229, 255), (255, 255, 255)),
    (AUTO_SEARCH, AUTO_SEARCH_TITLE, AUTO_SEARCH_CHECK, (158, 234, 94), (45, 45, 45)),
    (AUTO_SEARCH, AUTO_SEARCH_TITLE2, AUTO_SEARCH_CHECK, (158, 234, 94), (45, 45, 45)),
])
def test_scaled_map_switch_title(device, switch, title, check, on_color, off_color):
    main = ModuleBase.__new__(ModuleBase)
    main.device = device
    device.stuck_record_add = Mock()
    device.image = np.full((720, 1280, 3), 70, dtype=np.uint8)
    title.ensure_template()
    x, y, r, b = np.add(title.area, (-2, 1, -2, 1))
    cx, cy, cr, cb = np.add(check.area, (-2, 1, -2, 1))
    label = cv2.GaussianBlur(title.image, (7, 7), 1.6)
    try:
        device.image[y:b, x:r] = label
        device.image[cy:cb, cx:cr] = on_color
        device._last_frame_size = REFERENCE_SIZE
        assert switch.get(main) == 'unknown'
        device._last_frame_size = (1920, 1080)
        device.display_size = (3840, 2160)
        assert switch.get(main) == 'on'
        assert check.button == (cx, cy, cr, cb)
        device.image[cy:cb, cx:cr] = off_color
        assert switch.get(main) == 'off'
        # A similar silhouette on a dark overlay must not trigger the switch.
        device.image[y:b, x:r] = label // 3
        assert switch.get(main) == 'unknown'
        device.image[:] = 70
        device.image[cy:cb, cx:cr] = on_color
        assert switch.get(main) == 'unknown'
    finally:
        for button in [AUTO_SEARCH_CHECK, AUTO_SEARCH_TITLE, AUTO_SEARCH_TITLE2, CLEAR_MODE_CHECK, CLEAR_MODE_TITLE]:
            button.clear_offset()
