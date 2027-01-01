"""Resolution tiers must follow the picture width too: scope (2.39:1) releases are cropped in height."""

import pytest

from enhanced_comparator import MetadataExtractor


def _label(w, h):
    return MetadataExtractor.__new__(MetadataExtractor)._get_resolution_label(w, h)


@pytest.mark.parametrize("w,h,expected", [
    (3840, 2160, "4K UHD"),
    (3832, 1600, "4K UHD"),     # 2160p scope release with an encoder crop (the Spider-Man case)
    (3840, 1608, "4K UHD"),
    (4096, 1716, "4K UHD"),     # DCI scope
    (2560, 1440, "1440p QHD"),
    (2560, 1072, "1440p QHD"),
    (1920, 1080, "1080p FHD"),
    (1920, 800, "1080p FHD"),   # 1080p scope
    (1916, 796, "1080p FHD"),   # cropped
    (1280, 720, "720p HD"),
    (1280, 536, "720p HD"),     # 720p scope
    (854, 480, "480p SD"),
    (320, 180, "Low-res"),
])
def test_resolution_label_follows_width_for_widescreen_crops(w, h, expected):
    assert _label(w, h) == expected
