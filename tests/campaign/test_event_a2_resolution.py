"""Offline regression for the December event's faint A2 sea boundary."""
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from campaign.event_20261216_cn.a2 import Campaign, Config
from module.campaign.campaign_base import CampaignBase
from module.config.config_manual import ManualConfig
from module.map_detection.homography import Homography


class MapConfig(Config, ManualConfig):
    DETECTING_AREA = (0, 0, 900, 650)


@pytest.mark.parametrize('size, level, found', [
    ((1280, 720), 12, True),
    ((1280, 720), 29, False),
    ((3840, 2160), 29, True),
    ((3840, 2160), 45, False),
])
def test_a2_map_edges(size, level, found):
    campaign = Campaign.__new__(Campaign)
    campaign.config = MapConfig()
    campaign.device = SimpleNamespace(_last_frame_size=size)
    with patch.object(CampaignBase, 'map_init') as init:
        campaign.map_init(Campaign.MAP)
        init.assert_called_once_with(Campaign.MAP)

    # Rectified map, with a dark left border, a lighter top border and
    # a dark interior line that does not line up with the tile grid.
    detector = Homography(campaign.config)
    detector.homo_data = np.eye(3)
    detector.homo_loca = np.array((60, 50))
    detector.map_inner = np.array((460, 350))
    gray = np.full((650, 900), 120, np.uint8)
    gray[50:, 60] = 12
    gray[50, 60:] = level
    gray[300, 60:] = 12
    edges = cv2.inRange(gray, *campaign.config.HOMO_EDGE_COLOR_RANGE)
    detector.detect_edges(edges, hough_th=campaign.config.HOMO_EDGE_HOUGHLINES_THRESHOLD)
    assert detector.left_edge == 60
    assert detector.lower_edge == (50 if found else None)
    assert detector.upper_edge is None
    assert detector.right_edge is None
