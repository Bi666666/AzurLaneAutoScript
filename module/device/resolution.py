"""ALAS templates and gestures live in a fixed 1280 x 720 coordinate space."""

import re

REFERENCE_SIZE = (1280, 720)


def android_display_sizes(output):
    """Return physical and effective Android sizes in landscape order."""
    sizes = {}
    for key, width, height in re.findall(r'^(Physical|Override) size:\s*(\d+)x(\d+)\s*$', output, re.MULTILINE):
        width, height = int(width), int(height)
        sizes[key] = max(width, height), min(width, height)
    physical = sizes.get('Physical')
    return physical, sizes.get('Override', physical)


def supported_size(width, height):
    """Only accept full-frame landscape images with the same UI aspect ratio."""
    return width >= REFERENCE_SIZE[0] and width * 9 == height * 16


def scale_point(x, y, size):
    """Map a reference point to a device pixel, clipping gesture jitter."""
    if size == REFERENCE_SIZE:
        return x, y
    width, height = size
    px = int(x * width / REFERENCE_SIZE[0] + 0.5)
    py = int(y * height / REFERENCE_SIZE[1] + 0.5)
    return max(0, min(width - 1, px)), max(0, min(height - 1, py))
