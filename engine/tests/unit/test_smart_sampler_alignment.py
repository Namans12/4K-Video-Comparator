import numpy as np

from smart_sampler import SmartSampler, VideoAlignment


def _hamming_distance_hex(h1: str, h2: str) -> int:
    b1 = bin(int(h1, 16))[2:].zfill(len(h1) * 4)
    b2 = bin(int(h2, 16))[2:].zfill(len(h2) * 4)
    return sum(c1 != c2 for c1, c2 in zip(b1, b2))


def _flip_bits(hex_hash: str, bit_positions):
    value = int(hex_hash, 16)
    for pos in bit_positions:
        value ^= (1 << pos)
    return f"{value:016x}"


def test_fingerprint_is_hamming_compatible():
    sampler = SmartSampler()
    gradient = np.tile(np.linspace(0, 255, 256, dtype=np.uint8), (144, 1))
    frame1 = np.stack([gradient, gradient, gradient], axis=2)
    frame2 = np.clip(frame1.astype(np.int16) + 8, 0, 255).astype(np.uint8)

    h1 = sampler._calculate_fingerprint(frame1, robust=True)
    h2 = sampler._calculate_fingerprint(frame2, robust=True)

    assert len(h1) == 16
    assert len(h2) == 16
    assert _hamming_distance_hex(h1, h2) <= 24


def test_find_best_alignment_from_fuzzy_hash_matches():
    sampler = SmartSampler()
    base_hashes = [
        "0123456789abcdef",
        "89abcdef01234567",
        "f0f0f0f00f0f0f0f",
    ]
    fp1 = [(100, base_hashes[0]), (200, base_hashes[1]), (300, base_hashes[2])]
    fp2 = [
        (112, _flip_bits(base_hashes[0], [1, 3, 7])),
        (212, _flip_bits(base_hashes[1], [2, 6])),
        (312, _flip_bits(base_hashes[2], [0, 5, 10])),
    ]

    alignment = sampler._find_best_alignment(fp1, fp2)

    assert alignment.method == "fingerprint_matching"
    assert alignment.video1_offset_frames == 0
    assert alignment.video2_offset_frames == 12
    assert alignment.confidence >= 0.5


def test_timewarp_anchor_mapping_is_piecewise_linear():
    sampler = SmartSampler()
    alignment = VideoAlignment(
        video1_offset_frames=0,
        video2_offset_frames=0,
        timewarp_anchors=[(0.0, 0.0), (10.0, 12.0), (20.0, 24.0)],
    )

    mapped = sampler._map_video1_time_to_video2(15.0, alignment, fps1=24.0, fps2=24.0)
    assert abs(mapped - 18.0) < 1e-6


def test_timewarp_mapping_falls_back_to_global_offsets():
    sampler = SmartSampler()
    alignment = VideoAlignment(video1_offset_frames=48, video2_offset_frames=0, timewarp_anchors=[])

    mapped = sampler._map_video1_time_to_video2(10.0, alignment, fps1=24.0, fps2=24.0)
    assert abs(mapped - 8.0) < 1e-6
