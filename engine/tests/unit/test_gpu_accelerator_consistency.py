"""Cross-backend consistency of gpu_accelerator metrics.

The same frame must score the same whether OpenCV has CUDA or not, and a 10-bit
frame must not score differently from its 8-bit equivalent just because of dtype.
"""

import cv2
import numpy as np
import pytest

import gpu_accelerator as ga
from gpu_accelerator import GPUAccelerator, GPUBackend


def _textured_frame(h=270, w=480, seed=0):
    rng = np.random.default_rng(seed)
    base = np.tile(np.linspace(0, 255, w, dtype=np.float32), (h, 1))
    noise = rng.normal(0, 6, (h, w)).astype(np.float32)
    gray = np.clip(base + noise, 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


@pytest.fixture
def cpu_accel():
    acc = GPUAccelerator()
    acc.backend = GPUBackend.NONE
    return acc


def test_noise_reference_formula(cpu_accel):
    frame = _textured_frame()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    expected = min(100.0, 1.4826 * float(np.mean(cv2.absdiff(gray, cv2.medianBlur(gray, 3)))) / 2)
    assert cpu_accel.estimate_noise_gpu(frame) == pytest.approx(expected)
    assert ga._noise_score_u8(gray) == pytest.approx(expected)


def test_cuda_backend_noise_uses_reference_formula(cpu_accel):
    """With the CUDA backend selected, noise must equal the CPU reference (no CUDA calls)."""
    frame = _textured_frame(seed=3)
    ref = cpu_accel.estimate_noise_gpu(frame)
    cuda_accel = GPUAccelerator()
    cuda_accel.backend = GPUBackend.CUDA
    assert cuda_accel.estimate_noise_gpu(frame) == pytest.approx(ref)


def test_sharpness_uint16_matches_uint8_scale(cpu_accel):
    frame8 = _textured_frame(seed=1)
    frame16_msb = frame8.astype(np.uint16) << 8      # full 16-bit range
    frame10_lsb = frame8.astype(np.uint16) << 2      # 10-bit in 16
    s8 = cpu_accel.calculate_sharpness_gpu(frame8)
    assert cpu_accel.calculate_sharpness_gpu(frame16_msb) == pytest.approx(s8, rel=1e-6)
    assert cpu_accel.calculate_sharpness_gpu(frame10_lsb) == pytest.approx(s8, rel=1e-6)


def test_psnr_peak_by_dtype():
    a8 = np.zeros((4, 4), np.uint8)
    assert ga._psnr_peak(a8, a8) == 255.0
    a10 = np.full((4, 4), 1000, np.uint16)
    assert ga._psnr_peak(a10, a10) == 1023.0
    a16 = np.full((4, 4), 60000, np.uint16)
    assert ga._psnr_peak(a16, a10) == 65535.0  # decided jointly for the pair


def test_psnr_10bit_equals_8bit_equivalent(cpu_accel):
    rng = np.random.default_rng(7)
    ref8 = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    dist8 = np.clip(ref8.astype(int) + rng.integers(-3, 4, ref8.shape), 0, 255).astype(np.uint8)
    p8 = cpu_accel.calculate_psnr_gpu(ref8, dist8)
    # Same content at 16-bit scale (x257 maps 0..255 exactly onto 0..65535).
    p16 = cpu_accel.calculate_psnr_gpu(ref8.astype(np.uint16) * 257, dist8.astype(np.uint16) * 257)
    assert p16 == pytest.approx(p8, abs=1e-6)


@pytest.mark.skipif(
    not (hasattr(cv2, "cuda") and cv2.cuda.getCudaEnabledDeviceCount() > 0),
    reason="needs an OpenCV build with CUDA and a CUDA device",
)
def test_cuda_sharpness_matches_cpu(cpu_accel):
    frame = _textured_frame(seed=5)
    cuda_accel = GPUAccelerator()
    cuda_accel.backend = GPUBackend.CUDA
    assert cuda_accel.calculate_sharpness_gpu(frame) == pytest.approx(
        cpu_accel.calculate_sharpness_gpu(frame), rel=1e-4
    )
