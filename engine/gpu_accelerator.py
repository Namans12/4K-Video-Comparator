#!/usr/bin/env python3
"""
GPU Accelerator
GPU-accelerated frame processing with automatic CPU fallback
Enhanced with batch processing and GPU video decoding

GPU Video Decoding (NVDEC) Notes:
---------------------------------
NVDEC provides hardware-accelerated video decoding on NVIDIA GPUs.
To enable NVDEC in OpenCV:

1. Install NVIDIA Video Codec SDK:
   - Download from: https://developer.nvidia.com/nvidia-video-codec-sdk
   - Install headers to CUDA include directory

2. Rebuild OpenCV with:
   - WITH_NVCUVID=ON
   - WITH_NVCUVENC=ON (for encoding)
   - CUDA_nvcuvid_LIBRARY pointing to nvcuvid.lib

If NVDEC is not available, falls back to CPU decoding with MSMF backend
(Windows Media Foundation) which is ~1.6x faster than default backend.
"""

import runtime_bootstrap  # noqa: F401  (MUST be first: loads torch before numpy/cv2/scipy)
import cv2
import numpy as np
import logging
import subprocess
from bounded_subprocess import run_bounded
from ffmpeg_locator import find_tool
from typing import Optional, Tuple, List, Dict, Any
from enum import Enum
from pathlib import Path


def _to_uint8(frame: np.ndarray) -> np.ndarray:
    """Return an 8-bit view/copy of ``frame`` (the CUDA filters here are created for 8-bit).

    uint16 input is treated as 10-bit-in-16 (max <= 1023, shift 2) or full 16-bit (shift 8).
    Float input in [0, 1] is scaled to [0, 255].
    """
    if frame.dtype == np.uint8:
        return frame
    if frame.dtype == np.uint16:
        shift = 2 if int(frame.max(initial=0)) <= 1023 else 8
        return (frame >> shift).astype(np.uint8)
    if np.issubdtype(frame.dtype, np.floating):
        scale = 255.0 if float(frame.max(initial=0.0)) <= 1.0 else 1.0
        return np.clip(frame * scale, 0, 255).astype(np.uint8)
    return np.clip(frame, 0, 255).astype(np.uint8)


def _gray_u8(frame: np.ndarray) -> np.ndarray:
    """8-bit single-channel version of a BGR/BGRA/gray frame (CPU)."""
    frame = _to_uint8(frame)
    if frame.ndim == 2:
        return frame
    if frame.shape[2] == 4:
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
    if frame.shape[2] == 1:
        return frame[:, :, 0]
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def _psnr_peak(frame1: np.ndarray, frame2: np.ndarray) -> float:
    """Peak signal value for PSNR, from the dtype (and 10-bit-in-16 content)."""
    if frame1.dtype == np.uint8 and frame2.dtype == np.uint8:
        return 255.0
    if frame1.dtype == np.uint16 and frame2.dtype == np.uint16:
        # Same convention as _to_uint8: values <= 1023 are LSB-aligned 10-bit. Decided
        # jointly so both frames of a pair always use the same peak.
        joint_max = max(int(frame1.max(initial=0)), int(frame2.max(initial=0)))
        return 1023.0 if joint_max <= 1023 else 65535.0
    if np.issubdtype(frame1.dtype, np.floating) and np.issubdtype(frame2.dtype, np.floating):
        return 1.0 if max(float(frame1.max(initial=0.0)), float(frame2.max(initial=0.0))) <= 1.0 else 255.0
    return 255.0


def _noise_score_u8(gray: np.ndarray) -> float:
    """Reference noise score (0-100) for an 8-bit gray frame.

    Mean absolute residual against a 3x3 median, scaled by 1.4826/2. This is the
    formula every backend must use so results don't depend on the machine; it is
    also what all historical (CPU-only OpenCV) runs were tuned on.
    """
    median = cv2.medianBlur(gray, 3)
    mad = float(np.mean(cv2.absdiff(gray, median)))
    return float(min(100.0, (1.4826 * mad) / 2))


def _blockiness_score(edges: np.ndarray) -> float:
    """8x8 grid-boundary periodicity score (0-100) from a Sobel edge map."""
    h, w = edges.shape
    rows = np.sum(edges, axis=1)
    cols = np.sum(edges, axis=0)

    row_peaks = 0
    for i in range(8, h - 8, 8):
        if rows[i] > rows[i - 1] and rows[i] > rows[i + 1]:
            row_peaks += 1

    col_peaks = 0
    for i in range(8, w - 8, 8):
        if cols[i] > cols[i - 1] and cols[i] > cols[i + 1]:
            col_peaks += 1

    total_blocks = (h // 8) + (w // 8)
    if total_blocks > 0:
        score = ((row_peaks + col_peaks) / total_blocks) * 100 * 5  # Scale up
        return float(min(100, score))
    return 0.0


def _banding_score(grad_x: np.ndarray, grad_y: np.ndarray) -> float:
    """Low-gradient-region banding score (0-100) from Sobel x/y gradient maps."""
    mag = np.sqrt(grad_x.astype(np.float32) ** 2 + grad_y.astype(np.float32) ** 2)
    threshold = np.mean(mag) * 0.1
    low_grad_pixels = (mag > 0.1) & (mag < threshold)
    if np.any(low_grad_pixels):
        ratio = np.sum(low_grad_pixels) / mag.size
        return float(min(100, ratio * 1000))
    return 0.0


class GPUBackend(Enum):
    """GPU backend types"""
    NONE = "none"
    CUDA = "cuda"
    OPENCL = "opencl"


def check_gpu_video_codec_support() -> Dict[str, Any]:
    """
    Check if GPU video decoding (NVDEC) is available.
    
    NVDEC requires:
    1. NVIDIA GPU with hardware video decoder (most GTX 600+ and all RTX)
    2. OpenCV compiled with NVIDIA Video Codec SDK (WITH_NVCUVID=ON)
    3. CUDA drivers installed
    
    If NVDEC is not available, video decoding falls back to:
    - Windows: MSMF backend (1.6x faster than default)
    - Linux: FFmpeg/GStreamer backend
    
    Returns:
        Dictionary with codec support status and instructions
    """
    result = {
        'available': False,
        'cudacodec_module': False,
        'video_reader': False,
        'video_writer': False,
        'reason': 'Not checked',
        'fallback': 'CPU (MSMF on Windows)',
        'how_to_enable': (
            'Rebuild OpenCV with WITH_NVCUVID=ON after installing '
            'NVIDIA Video Codec SDK from developer.nvidia.com'
        )
    }
    
    # Check if cudacodec module exists
    if not hasattr(cv2, 'cudacodec'):
        result['reason'] = 'cv2.cudacodec module not found in OpenCV build'
        return result
    
    result['cudacodec_module'] = True
    
    # Check if VideoReader exists
    if not hasattr(cv2.cudacodec, 'createVideoReader'):
        result['reason'] = 'createVideoReader not found in cudacodec'
        return result
    
    # Try to create a dummy reader (this will fail if NVDEC not available)
    # We need an actual video file to test, so we'll mark as "untested"
    result['video_reader'] = True
    result['video_writer'] = hasattr(cv2.cudacodec, 'createVideoWriter')
    result['reason'] = 'Module available (NVDEC test requires video file)'
    
    return result


class FFmpegHWDecoder:
    """
    FFmpeg-based hardware video decoder using NVIDIA CUVID or DXVA2.
    
    This provides GPU-accelerated video decoding without requiring
    OpenCV to be rebuilt with NVIDIA Video Codec SDK.
    
    IMPORTANT: FFmpeg subprocess decoding has overhead from:
    - Process spawning
    - Raw video data transfer through pipe
    - Memory allocation for raw frames
    
    For most use cases, CPU MSMF backend is faster for frame-by-frame access.
    FFmpeg HW decoding is beneficial for:
    - Very high resolution (8K+) video
    - Batch processing where many frames are read at once
    - When CPU is heavily loaded with other tasks
    
    Supported hardware decoders:
    - h264_cuvid / hevc_cuvid: NVIDIA GPU (NVDEC)
    - h264_qsv / hevc_qsv: Intel Quick Sync
    """
    
    # Class-level cache for detected hardware decoder
    _hw_decoder_tested = False
    _hw_decoder_available = None  # Will be 'cuvid', 'qsv', or None
    _process = None  # Persistent FFmpeg process for batch reading
    
    @classmethod
    def detect_hw_decoder(cls, video_path: str) -> Optional[str]:
        """Detect the best available hardware decoder for a video."""
        if cls._hw_decoder_tested:
            return cls._hw_decoder_available
        
        # Get video codec
        try:
            probe_cmd = [
                find_tool('ffprobe') or 'ffprobe', '-v', 'error',
                '-select_streams', 'v:0',
                '-show_entries', 'stream=codec_name',
                '-of', 'default=noprint_wrappers=1:nokey=1',
                str(video_path)
            ]
            result = run_bounded(probe_cmd, capture_output=True, text=True, timeout=10)
            codec = result.stdout.strip().lower()
        except Exception:
            codec = 'h264'  # Default assumption
        
        # Map codec to hardware decoder names
        hw_decoders = []
        if codec in ('h264', 'avc'):
            hw_decoders = ['h264_cuvid', 'h264_qsv']
        elif codec in ('hevc', 'h265'):
            hw_decoders = ['hevc_cuvid', 'hevc_qsv']
        elif codec == 'vp9':
            hw_decoders = ['vp9_cuvid', 'vp9_qsv']
        elif codec == 'av1':
            hw_decoders = ['av1_cuvid', 'av1_qsv']
        
        # Test each decoder
        for decoder in hw_decoders:
            try:
                test_cmd = [
                    find_tool('ffmpeg') or 'ffmpeg', '-v', 'error',
                    '-c:v', decoder,
                    '-i', str(video_path),
                    '-frames:v', '1',
                    '-f', 'null', '-'
                ]
                result = run_bounded(test_cmd, capture_output=True, timeout=10)
                if result.returncode == 0:
                    cls._hw_decoder_tested = True
                    cls._hw_decoder_available = decoder
                    return decoder
            except Exception:
                continue
        
        cls._hw_decoder_tested = True
        cls._hw_decoder_available = None
        return None
    
    @staticmethod
    def read_frames_ffmpeg(
        video_path: str,
        start_frame: int,
        count: int,
        width: int,
        height: int,
        fps: float,
        hw_decoder: Optional[str] = None
    ) -> List[np.ndarray]:
        """
        Read frames using FFmpeg with optional hardware decoding.
        
        Note: Due to subprocess overhead, this is mainly useful for:
        - Large batch reads (100+ frames)
        - Very high resolution video (8K+)
        - When CPU is loaded with other tasks
        
        For typical frame-by-frame reading, CPU MSMF is faster.
        
        Args:
            video_path: Path to video file
            start_frame: Starting frame number
            count: Number of frames to read
            width: Video width
            height: Video height
            fps: Video FPS
            hw_decoder: Hardware decoder name (e.g., 'h264_cuvid')
            
        Returns:
            List of BGR frames as numpy arrays
        """
        # Calculate start time
        start_time = start_frame / fps if fps > 0 else 0
        
        # Build FFmpeg command
        cmd = [find_tool('ffmpeg') or 'ffmpeg', '-v', 'error']
        
        # Add hardware decoder if available
        if hw_decoder:
            cmd.extend(['-hwaccel', 'cuda', '-c:v', hw_decoder])
        
        # Seek and input
        cmd.extend([
            '-ss', str(start_time),
            '-i', str(video_path),
            '-frames:v', str(count),
            '-f', 'rawvideo',
            '-pix_fmt', 'bgr24',
            '-'
        ])
        
        try:
            result = run_bounded(
                cmd,
                capture_output=True,
                timeout=120
            )
            
            if result.returncode != 0:
                return []
            
            # Parse raw video data
            frame_size = width * height * 3
            data = result.stdout
            frames = []
            
            for i in range(count):
                start_idx = i * frame_size
                end_idx = start_idx + frame_size
                if end_idx > len(data):
                    break
                frame_data = data[start_idx:end_idx]
                frame = np.frombuffer(frame_data, dtype=np.uint8).reshape((height, width, 3))
                frames.append(frame.copy())
            
            return frames
            
        except Exception:
            return []
    
    @staticmethod
    def is_beneficial(width: int, height: int, frame_count: int) -> bool:
        """
        Determine if FFmpeg HW decoding would be beneficial.
        
        FFmpeg subprocess has significant overhead from:
        - Process spawning (~100-500ms)
        - Raw video data transfer through pipe (~24MB/frame at 4K)
        - Memory allocation for raw frames
        
        Due to this overhead, FFmpeg HW decoding via subprocess is generally
        SLOWER than CPU MSMF decoding for most use cases. It's only beneficial
        for truly extreme cases where CPU cannot keep up:
        
        - 8K+ resolution (very large decode workload)
        - Very long videos being processed from start
        
        For typical video analysis (sampling frames), CPU MSMF is faster.
        
        Args:
            width: Video width
            height: Video height
            frame_count: Number of frames to read
            
        Returns:
            True if FFmpeg HW would be beneficial (rarely True)
        """
        # Only for 8K or higher resolution
        if width >= 7680 or height >= 4320:
            return True
        
        # Otherwise, CPU MSMF is faster due to subprocess overhead
        return False


class GPUVideoReader:
    """
    GPU-accelerated video reader with multiple backend support.
    
    Decoding priority:
    1. OpenCV CUDA codec (NVDEC) - if OpenCV built with NVCUVID
    2. FFmpeg CUVID (NVIDIA GPU) - works with standard FFmpeg
    3. FFmpeg QSV (Intel GPU) - for Intel integrated graphics
    4. CPU MSMF (Windows) - ~1.6x faster than default
    5. CPU default - fallback
    
    The FFmpeg backends don't require rebuilding OpenCV!
    """
    
    # Class-level flags to avoid repeated failed attempts
    _nvdec_tested = False
    _nvdec_available = False
    _ffmpeg_hw_decoder = None
    _ffmpeg_hw_tested = False
    
    def __init__(self, video_path: Path, logger: Optional[logging.Logger] = None,
                 prefer_gpu: bool = True):
        """
        Initialize video reader.
        
        Args:
            video_path: Path to video file
            logger: Optional logger instance
            prefer_gpu: Whether to prefer GPU decoding (if available)
        """
        self.video_path = video_path
        self.logger = logger or logging.getLogger(__name__)
        self.gpu_reader = None
        self.cpu_reader = None
        self.use_gpu = False
        self.use_ffmpeg_hw = False
        self.total_frames = 0
        self.fps = 24.0
        self.width = 0
        self.height = 0
        self.prefer_gpu = prefer_gpu
        self.backend_name = "unknown"
        self.hw_decoder = None
        
    def __enter__(self) -> 'GPUVideoReader':
        """Open video with best available decoder"""
        
        # First, get video info using CPU reader (always needed for metadata)
        temp_cap = cv2.VideoCapture(str(self.video_path), cv2.CAP_MSMF)
        if not temp_cap.isOpened():
            temp_cap = cv2.VideoCapture(str(self.video_path))
        
        if temp_cap.isOpened():
            self.total_frames = int(temp_cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.fps = temp_cap.get(cv2.CAP_PROP_FPS) or 24.0
            self.width = int(temp_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(temp_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            temp_cap.release()
        else:
            raise RuntimeError(f"Cannot open video: {self.video_path}")
        
        if self.prefer_gpu:
            # Try 1: OpenCV CUDA codec (NVDEC)
            if not GPUVideoReader._nvdec_tested or GPUVideoReader._nvdec_available:
                try:
                    if hasattr(cv2, 'cudacodec') and hasattr(cv2.cudacodec, 'createVideoReader'):
                        self.gpu_reader = cv2.cudacodec.createVideoReader(str(self.video_path))
                        format_info = self.gpu_reader.format()
                        self.width = format_info.width
                        self.height = format_info.height
                        self.use_gpu = True
                        self.backend_name = "NVDEC (OpenCV CUDA)"
                        GPUVideoReader._nvdec_tested = True
                        GPUVideoReader._nvdec_available = True
                        # NVDEC cannot seek: keep a CPU reader for random access
                        # (read_frame / read_frames_at_positions) and as a fallback
                        # when GPU decoding fails mid-stream.
                        self.cpu_reader = self._open_cpu_reader()
                        self.logger.info("🚀 GPU video decoding: NVDEC (OpenCV)")
                        return self
                except Exception as e:
                    # createVideoReader() (or format()) can raise on unsupported
                    # codecs/profiles; make sure no half-initialised reader is kept.
                    self.gpu_reader = None
                    self.use_gpu = False
                    GPUVideoReader._nvdec_tested = True
                    GPUVideoReader._nvdec_available = False
                    self.logger.debug(f"OpenCV NVDEC not available: {e}")
            
            # Try 2: FFmpeg hardware decoder (CUVID/QSV) - detected for optional use
            # Note: Due to subprocess overhead, this is only used when beneficial
            # (8K+ resolution or large batches at 4K+). See is_beneficial() method.
            if not GPUVideoReader._ffmpeg_hw_tested:
                GPUVideoReader._ffmpeg_hw_decoder = FFmpegHWDecoder.detect_hw_decoder(
                    str(self.video_path)
                )
                GPUVideoReader._ffmpeg_hw_tested = True
            
            if GPUVideoReader._ffmpeg_hw_decoder:
                self.hw_decoder = GPUVideoReader._ffmpeg_hw_decoder
                self.use_ffmpeg_hw = True
                # Don't set use_gpu=True since we use CPU by default
                # FFmpeg HW is only used when is_beneficial() returns True
                decoder_type = 'NVIDIA CUVID' if 'cuvid' in self.hw_decoder else 'Intel QSV'
                self.logger.info(f"🎬 FFmpeg {decoder_type} available (used for large batches/8K+)")
                
                # CPU reader is primary, FFmpeg HW is optional
                self.cpu_reader = cv2.VideoCapture(str(self.video_path), cv2.CAP_MSMF)
                if not self.cpu_reader.isOpened():
                    self.cpu_reader = cv2.VideoCapture(str(self.video_path))
                self.backend_name = "CPU (MSMF) + FFmpeg HW available"
                return self
        
        # Fallback: CPU VideoCapture with MSMF backend (Windows)
        self.cpu_reader = cv2.VideoCapture(str(self.video_path), cv2.CAP_MSMF)
        
        if not self.cpu_reader.isOpened():
            self.cpu_reader = cv2.VideoCapture(str(self.video_path))
            self.backend_name = "CPU (default)"
        else:
            self.backend_name = "CPU (MSMF)"
        
        if not self.cpu_reader.isOpened():
            raise RuntimeError(f"Cannot open video: {self.video_path}")
        
        self.use_gpu = False
        return self
    
    def _open_cpu_reader(self) -> Optional[cv2.VideoCapture]:
        """Open a CPU VideoCapture (MSMF first, then default); None if it cannot be opened."""
        reader = cv2.VideoCapture(str(self.video_path), cv2.CAP_MSMF)
        if not reader.isOpened():
            reader.release()
            reader = cv2.VideoCapture(str(self.video_path))
        if not reader.isOpened():
            reader.release()
            return None
        return reader

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Release resources"""
        if self.cpu_reader:
            self.cpu_reader.release()
            self.cpu_reader = None
        self.gpu_reader = None
    
    def read_frame(self, frame_index: int) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read a specific frame (random access).
        
        Note: Random access always uses CPU reader for reliability.
        For sequential reading, use read_sequential_frames() which can use GPU.
        
        Args:
            frame_index: Frame number to read
            
        Returns:
            Tuple of (success, frame)
        """
        # Random access uses CPU reader (GPU decoders don't support seeking well)
        if self.cpu_reader:
            self.cpu_reader.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            return self.cpu_reader.read()
        
        # If only GPU reader available, read sequentially (slow for random access)
        if self.use_gpu and self.gpu_reader:
            try:
                # Skip to frame (inefficient but works)
                for _ in range(frame_index):
                    self.gpu_reader.nextFrame()
                ret, gpu_frame = self.gpu_reader.nextFrame()
                if ret:
                    frame = gpu_frame.download()
                    if frame.ndim == 3 and frame.shape[2] == 4:
                        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                    return True, frame
            except Exception:
                pass
        
        return False, None
    
    def read_sequential_frames(self, start_frame: int, count: int, 
                                 force_ffmpeg_hw: bool = False) -> List[np.ndarray]:
        """
        Read sequential frames efficiently.
        
        This is optimized for GPU decoding - reads frames in order
        which is much faster than random access on GPU.
        
        Note: FFmpeg HW decoding via subprocess has overhead, so it's only
        used when beneficial (8K+ resolution or large batch reads at 4K+).
        For typical video analysis, CPU MSMF is faster.
        
        Args:
            start_frame: Starting frame index
            count: Number of frames to read
            force_ffmpeg_hw: Force FFmpeg HW decoding even if not beneficial
            
        Returns:
            List of BGR frames
        """
        frames = []
        
        # Method 1: OpenCV CUDA codec (best option - no subprocess overhead)
        if self.use_gpu and self.gpu_reader:
            try:
                # Seek by reading frames (cudacodec doesn't support seeking)
                for _ in range(start_frame):
                    self.gpu_reader.nextFrame()
                
                for _ in range(count):
                    ret, gpu_frame = self.gpu_reader.nextFrame()
                    if ret:
                        frame = gpu_frame.download()
                        if frame.ndim == 3 and frame.shape[2] == 4:
                            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                        frames.append(frame)
                    else:
                        break
                return frames
            except Exception as e:
                self.logger.warning(f"OpenCV GPU read failed: {e}")
                frames = []
        
        # Method 2: FFmpeg hardware decoder (only when beneficial due to overhead)
        # FFmpeg subprocess has significant overhead, so only use for:
        # - Very high resolution (8K+)
        # - Large batch reads (100+ frames at 4K+)
        use_ffmpeg = force_ffmpeg_hw or FFmpegHWDecoder.is_beneficial(
            self.width, self.height, count
        )
        
        if self.use_ffmpeg_hw and self.hw_decoder and use_ffmpeg:
            try:
                frames = FFmpegHWDecoder.read_frames_ffmpeg(
                    str(self.video_path),
                    start_frame,
                    count,
                    self.width,
                    self.height,
                    self.fps,
                    self.hw_decoder
                )
                if frames:
                    return frames
            except Exception as e:
                self.logger.warning(f"FFmpeg GPU read failed: {e}")
                frames = []
        
        # Fallback/Default: CPU reader (fastest for typical use cases)
        if self.cpu_reader:
            self.cpu_reader.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            for _ in range(count):
                ret, frame = self.cpu_reader.read()
                if ret and frame is not None:
                    frames.append(frame)
                else:
                    break
        
        return frames
    
    def read_frames_at_positions(self, frame_indices: List[int]) -> List[np.ndarray]:
        """
        Read frames at specific positions (random access).
        
        For random access, CPU reader is used as GPU decoders
        don't support efficient seeking.
        
        Args:
            frame_indices: List of frame indices to read
            
        Returns:
            List of frames (in same order as indices)
        """
        frames = []
        
        if self.cpu_reader:
            for idx in frame_indices:
                self.cpu_reader.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = self.cpu_reader.read()
                if ret and frame is not None:
                    frames.append(frame)
                else:
                    frames.append(None)
        
        return frames


class GPUFrameBatch:
    """Manages a batch of frames on GPU for efficient processing"""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
        self.gpu_frames: List[cv2.cuda_GpuMat] = []
        self.gpu_grays: List[cv2.cuda_GpuMat] = []
        self._uploaded = False
    
    def upload(self, frames: List[np.ndarray]) -> None:
        """Upload batch of frames to GPU memory"""
        self.gpu_frames = []
        self.gpu_grays = []

        try:
            for frame in frames:
                # The batch filters are 8-bit; 10/16-bit frames are reduced first.
                # GpuMat.upload also needs a contiguous array.
                frame = np.ascontiguousarray(_to_uint8(frame))
                gpu_frame = cv2.cuda_GpuMat()
                gpu_frame.upload(frame)
                self.gpu_frames.append(gpu_frame)

                # Pre-convert to grayscale on GPU
                if frame.ndim == 2:
                    gpu_gray = gpu_frame
                else:
                    gpu_gray = cv2.cuda.cvtColor(gpu_frame, cv2.COLOR_BGR2GRAY)
                self.gpu_grays.append(gpu_gray)
        except Exception:
            # Free whatever was already uploaded (CUDA OOM on a 4 GB card) before
            # the caller falls back to CPU.
            self.clear()
            raise

        self._uploaded = True
    
    def process_sharpness_batch(self) -> List[float]:
        """Calculate sharpness for all frames in batch (data stays on GPU)"""
        if not self._uploaded:
            return []
        
        results = []
        
        for gpu_gray in self.gpu_grays:
            try:
                # Convert to float32 for Laplacian (CUDA requires matching types)
                gpu_gray_float = cv2.cuda_GpuMat()
                gray_cpu = gpu_gray.download()
                gray_float = gray_cpu.astype(np.float32)
                gpu_gray_float.upload(gray_float)
                
                # Create filter with matching types. ksize=1 is the 4-neighbour kernel that
                # cv2.Laplacian uses by default on the CPU path; ksize=3 is a different
                # kernel with a different variance scale, so CUDA and CPU machines would
                # score the same frame differently.
                laplacian_filter = cv2.cuda.createLaplacianFilter(cv2.CV_32F, cv2.CV_32F, ksize=1)
                gpu_lap = laplacian_filter.apply(gpu_gray_float)
                
                # Only download the small result for variance calculation
                lap = gpu_lap.download()
                results.append(float(lap.var() * 100))
            except Exception:
                # CPU fallback for this frame
                gray = gpu_gray.download()
                lap = cv2.Laplacian(gray, cv2.CV_64F)
                results.append(float(lap.var() * 100))
        
        return results
    
    def process_brightness_batch(self) -> List[float]:
        """Calculate brightness for all frames in batch"""
        if not self._uploaded:
            return []
        
        results = []
        for gpu_gray in self.gpu_grays:
            # Download gray and calculate mean
            gray = gpu_gray.download()
            results.append(float(gray.mean()))
        
        return results
    
    def process_noise_batch(self) -> List[float]:
        """Estimate noise for all frames in batch"""
        if not self._uploaded:
            return []
        
        # Use the CPU reference estimator on the already-converted gray frames so the
        # noise score is identical on CUDA and CPU-only machines (the old CUDA path used a
        # Gaussian residual scaled 2.5x vs. the CPU median residual scaled 0.74x — ~3.4x apart).
        return [_noise_score_u8(gpu_gray.download()) for gpu_gray in self.gpu_grays]
    
    def process_all_metrics(self) -> Dict[str, List[float]]:
        """Process all metrics for the batch efficiently"""
        return {
            'sharpness': self.process_sharpness_batch(),
            'brightness': self.process_brightness_batch(),
            'noise': self.process_noise_batch()
        }
    
    def clear(self) -> None:
        """Clear GPU memory"""
        self.gpu_frames = []
        self.gpu_grays = []
        self._uploaded = False


# Note: GPUBackend enum is defined at the top of this file (line 34)
# Do not duplicate the definition here


class GPUMemoryManager:
    """
    GPU VRAM Memory Manager for RTX 3050 Ti (4GB) and similar cards.
    
    Tracks GPU memory usage and enforces limits to prevent OOM errors.
    Default: 85% of VRAM (~3.5GB for 4GB cards) for best performance.
    
    Usage:
        manager = GPUMemoryManager(vram_total_mb=4096, usage_fraction=0.85)
        if manager.can_allocate(frame_size_mb):
            manager.allocate(frame_size_mb)
            # ... use GPU memory ...
            manager.free(frame_size_mb)
    """
    
    def __init__(
        self,
        vram_total_mb: int = 4096,
        usage_fraction: float = 0.85,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize GPU memory manager.
        
        Args:
            vram_total_mb: Total VRAM in MB (default 4096 for RTX 3050 Ti)
            usage_fraction: Fraction of VRAM to use (default 0.85 = 85%)
            logger: Optional logger
        """
        self.logger = logger or logging.getLogger(__name__)
        self.vram_total_mb = vram_total_mb
        self.usage_fraction = usage_fraction
        self.max_memory_mb = int(vram_total_mb * usage_fraction)
        self.current_usage_mb = 0.0
        
        # Try to detect actual VRAM
        self._detect_vram()
        
        self.logger.info(
            f"🎮 GPU Memory Manager: {self.max_memory_mb}MB limit "
            f"({self.usage_fraction*100:.0f}% of {self.vram_total_mb}MB)"
        )
    
    def _detect_vram(self) -> None:
        """Try to detect actual GPU VRAM."""
        try:
            import torch
            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                self.vram_total_mb = props.total_memory // (1024 * 1024)
                self.max_memory_mb = int(self.vram_total_mb * self.usage_fraction)
                self.logger.info(
                    f"   Detected GPU: {props.name} ({self.vram_total_mb}MB VRAM)"
                )
        except ImportError:
            pass
        except Exception as e:
            self.logger.debug(f"Could not detect VRAM via PyTorch: {e}")
    
    def can_allocate(self, size_mb: float) -> bool:
        """
        Check if we can allocate more GPU memory.
        
        Args:
            size_mb: Size to allocate in MB
            
        Returns:
            True if allocation would stay within limit
        """
        return (self.current_usage_mb + size_mb) <= self.max_memory_mb
    
    def allocate(self, size_mb: float) -> bool:
        """
        Track GPU memory allocation.
        
        Args:
            size_mb: Size allocated in MB
            
        Returns:
            True if allocation succeeded, False if would exceed limit
        """
        if self.can_allocate(size_mb):
            self.current_usage_mb += size_mb
            return True
        self.logger.warning(
            f"⚠️ GPU memory limit reached: {self.current_usage_mb:.1f}MB used, "
            f"cannot allocate {size_mb:.1f}MB (limit: {self.max_memory_mb}MB)"
        )
        return False
    
    def free(self, size_mb: float) -> None:
        """
        Track GPU memory deallocation.
        
        Args:
            size_mb: Size freed in MB
        """
        self.current_usage_mb = max(0.0, self.current_usage_mb - size_mb)
    
    def get_available_mb(self) -> float:
        """Get available GPU memory in MB."""
        return self.max_memory_mb - self.current_usage_mb
    
    def get_usage_mb(self) -> float:
        """Get current GPU memory usage in MB."""
        return self.current_usage_mb
    
    def get_usage_percent(self) -> float:
        """Get current GPU memory usage as percentage."""
        return (self.current_usage_mb / self.max_memory_mb) * 100 if self.max_memory_mb > 0 else 0
    
    def estimate_frame_size_mb(self, width: int, height: int, channels: int = 3) -> float:
        """
        Estimate memory size of a frame in MB.
        
        Args:
            width: Frame width
            height: Frame height
            channels: Number of channels (default 3 for BGR)
            
        Returns:
            Estimated size in MB
        """
        # 1 byte per pixel per channel (uint8)
        return (width * height * channels) / (1024 * 1024)
    
    def get_max_frames_at_resolution(self, width: int, height: int) -> int:
        """
        Calculate maximum frames that can fit in available memory.
        
        Args:
            width: Frame width
            height: Frame height
            
        Returns:
            Maximum number of frames
        """
        frame_size = self.estimate_frame_size_mb(width, height)
        if frame_size <= 0:
            return 0
        return int(self.get_available_mb() / frame_size)


class GPUAccelerator:
    """GPU-accelerated frame processing with automatic CPU fallback"""

    # Max persistent GPU memory (MB) used per uploaded chunk in process_frames_batch_optimized.
    _CUDA_BATCH_BUDGET_MB = 1024

    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        Initialize GPU accelerator
        
        Args:
            logger: Optional logger instance
        """
        self.logger = logger or logging.getLogger(__name__)
        self.backend = GPUBackend.NONE
        self.gpu_available = False
        self.device_name = "CPU"
        
        # Detect GPU availability
        self._detect_gpu()
    
    def _cuda_smoke_test(self) -> bool:
        """Run one tiny CUDA filter; False (with a warning) if CUDA kernels do not work."""
        try:
            gpu = cv2.cuda_GpuMat()
            gpu.upload(np.zeros((16, 16), dtype=np.uint8))
            out = cv2.cuda.createGaussianFilter(cv2.CV_8UC1, cv2.CV_8UC1, (3, 3), 0).apply(gpu)
            out.download()
            return True
        except Exception as e:
            self.logger.warning(
                f"OpenCV reports a CUDA device but a test kernel failed ({e}); "
                "using OpenCL/CPU instead."
            )
            return False

    def _detect_gpu(self) -> None:
        """Detect available GPU backend"""
        # Try CUDA first
        try:
            if hasattr(cv2, 'cuda') and cv2.cuda.getCudaEnabledDeviceCount() > 0:
                # A device count > 0 does not prove kernels run (e.g. build lacks this
                # GPU's compute capability, or the driver is too old): smoke-test first.
                if self._cuda_smoke_test():
                    self.backend = GPUBackend.CUDA
                    self.gpu_available = True
                    device_count = cv2.cuda.getCudaEnabledDeviceCount()
                    self.device_name = f"CUDA (Device 0/{device_count})"
                    self.logger.info(f"✓ GPU acceleration enabled: {self.device_name}")
                    return
        except Exception as e:
            self.logger.debug(f"CUDA not available: {e}")
        
        # Try OpenCL
        try:
            if cv2.ocl.haveOpenCL():
                cv2.ocl.setUseOpenCL(True)
                if cv2.ocl.useOpenCL():
                    self.backend = GPUBackend.OPENCL
                    self.gpu_available = True
                    self.device_name = "OpenCL"
                    self.logger.info(f"✓ GPU acceleration enabled: {self.device_name}")
                    return
        except Exception as e:
            self.logger.debug(f"OpenCL not available: {e}")
        
        # Fallback to CPU
        self.backend = GPUBackend.NONE
        self.gpu_available = False
        self.device_name = "CPU"
        self.logger.info(
            "OpenCV GPU backend not available, using CPU for this module "
            "(CuPy/Torch GPU paths may still be active elsewhere)."
        )
    
    def check_gpu_available(self) -> Tuple[bool, str]:
        """
        Check if GPU is available
        
        Returns:
            Tuple of (available, backend_name)
        """
        return self.gpu_available, self.backend.value
    
    def calculate_sharpness_gpu(self, frame: np.ndarray) -> float:
        """
        Calculate sharpness using GPU (if available)
        
        Args:
            frame: Input frame (BGR)
            
        Returns:
            Sharpness score
        """
        try:
            # Normalise to 8-bit scale first: a 16-bit frame's Laplacian variance is
            # ~66,000x an 8-bit one's, which would hand the "sharpness" win to whichever
            # video happened to decode as uint16.
            gray = _gray_u8(frame)

            if self.backend == GPUBackend.CUDA:
                # CUDA acceleration
                # Convert to float32 for CUDA Laplacian (requires srcType == dstType)
                gray_float = gray.astype(np.float32)
                gpu_frame = cv2.cuda_GpuMat()
                gpu_frame.upload(gray_float)

                # Laplacian on GPU - CV_32F in/out. ksize=1 matches cv2.Laplacian's
                # default kernel on the CPU/OpenCL paths so all backends agree.
                gpu_laplacian = cv2.cuda.createLaplacianFilter(
                    cv2.CV_32F, cv2.CV_32F, ksize=1
                )
                gpu_result = gpu_laplacian.apply(gpu_frame)
                
                # Download result
                laplacian = gpu_result.download()
                
            elif self.backend == GPUBackend.OPENCL:
                # OpenCL acceleration (UMat)
                umat_gray = cv2.UMat(gray)
                laplacian = cv2.Laplacian(umat_gray, cv2.CV_64F)
                laplacian = laplacian.get()  # Download from GPU
                
            else:
                # CPU fallback
                laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            
            return float(laplacian.var() * 100)
            
        except Exception as e:
            self.logger.warning(f"GPU sharpness calculation failed, using CPU: {e}")
            # CPU fallback
            gray = _gray_u8(frame)
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            return float(laplacian.var() * 100)
    
    def calculate_histogram_gpu(self, frame: np.ndarray) -> np.ndarray:
        """
        Calculate histogram using GPU (if available)
        
        Args:
            frame: Input frame (BGR)
            
        Returns:
            Histogram array
        """
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            if self.backend == GPUBackend.OPENCL:
                # OpenCL acceleration
                umat_gray = cv2.UMat(gray)
                hist = cv2.calcHist([umat_gray], [0], None, [256], [0, 256])
                return hist.get()
            else:
                # CPU (CUDA doesn't have histogram in cv2.cuda)
                hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
                return hist
                
        except Exception as e:
            self.logger.warning(f"GPU histogram calculation failed, using CPU: {e}")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
            return hist
    
    def process_frames_batch(
        self,
        frames: List[np.ndarray],
        operation: str = "sharpness"
    ) -> List[float]:
        """
        Process batch of frames on GPU (legacy method - use process_frames_batch_optimized for better performance)
        
        Args:
            frames: List of frames
            operation: Operation to perform ('sharpness', 'brightness', etc.)
            
        Returns:
            List of results
        """
        results = []
        
        if operation == "sharpness":
            for frame in frames:
                results.append(self.calculate_sharpness_gpu(frame))
        elif operation == "brightness":
            for frame in frames:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                results.append(float(gray.mean()))
        else:
            self.logger.warning(f"Unknown operation: {operation}")
            
        return results
    
    def process_frames_batch_optimized(
        self,
        frames: List[np.ndarray],
        operations: List[str] = None
    ) -> Dict[str, List[float]]:
        """
        Process batch of frames on GPU with optimized upload/download.
        Uploads all frames once, processes all operations, downloads results.
        
        Args:
            frames: List of frames to process
            operations: List of operations to perform. 
                       Options: 'sharpness', 'brightness', 'noise', 'all'
                       Default is ['sharpness']
            
        Returns:
            Dictionary mapping operation names to lists of results
        """
        if operations is None:
            operations = ['sharpness']
        
        if 'all' in operations:
            operations = ['sharpness', 'brightness', 'noise']
        
        results = {op: [] for op in operations}
        
        if not frames:
            return results
        
        if self.backend == GPUBackend.CUDA:
            # Upload in chunks so a long list of 4K frames cannot exhaust a 4 GB GPU.
            first = frames[0]
            per_frame_mb = (first.shape[0] * first.shape[1] * (first.shape[2] if first.ndim == 3 else 1)
                            + first.shape[0] * first.shape[1]) / (1024 * 1024)
            chunk = max(1, int(self._CUDA_BATCH_BUDGET_MB // max(per_frame_mb, 0.001)))
            done = 0
            try:
                for start in range(0, len(frames), chunk):
                    part = frames[start:start + chunk]
                    batch = GPUFrameBatch(self.logger)
                    try:
                        batch.upload(part)
                        part_results = {}
                        if 'sharpness' in operations:
                            part_results['sharpness'] = batch.process_sharpness_batch()
                        if 'brightness' in operations:
                            part_results['brightness'] = batch.process_brightness_batch()
                        if 'noise' in operations:
                            part_results['noise'] = batch.process_noise_batch()
                    finally:
                        batch.clear()
                    for op, vals in part_results.items():
                        results[op].extend(vals)
                    done = start + len(part)
                return results

            except Exception as e:
                self.logger.warning(
                    f"GPU batch processing failed after {done}/{len(frames)} frames, "
                    f"using CPU for the rest: {e}"
                )
                frames = frames[done:]

        # CPU fallback
        for frame in frames:
            gray = _gray_u8(frame)
            
            if 'sharpness' in operations:
                lap = cv2.Laplacian(gray, cv2.CV_64F)
                results['sharpness'].append(float(lap.var() * 100))
            
            if 'brightness' in operations:
                results['brightness'].append(float(gray.mean()))
            
            if 'noise' in operations:
                results['noise'].append(_noise_score_u8(gray))
        
        return results
    
    def create_video_reader(self, video_path: Path, prefer_gpu: bool = True) -> GPUVideoReader:
        """
        Create a GPU-accelerated video reader.
        
        GPU video decoding (NVDEC) requires OpenCV compiled with NVIDIA Video Codec SDK.
        Falls back to MSMF (Windows) or default CPU backend if NVDEC not available.
        
        Args:
            video_path: Path to video file
            prefer_gpu: Whether to prefer GPU decoding
            
        Returns:
            GPUVideoReader instance
        """
        return GPUVideoReader(video_path, self.logger, prefer_gpu=prefer_gpu)
    
    def check_video_codec_support(self) -> Dict[str, Any]:
        """
        Check GPU video codec (NVDEC/NVENC) support.
        
        Returns:
            Dictionary with codec support status
        """
        result = check_gpu_video_codec_support()
        result['gpu_compute_available'] = self.gpu_available
        result['backend'] = self.backend.value
        return result
    
    def apply_gaussian_blur_gpu(
        self,
        frame: np.ndarray,
        ksize: Tuple[int, int] = (3, 3),
        sigma: float = 0
    ) -> np.ndarray:
        """
        Apply Gaussian blur using GPU
        
        Args:
            frame: Input frame
            ksize: Kernel size
            sigma: Gaussian sigma
            
        Returns:
            Blurred frame
        """
        try:
            if self.backend == GPUBackend.CUDA:
                # CUDA acceleration
                depth = {np.dtype(np.uint8): cv2.CV_8U, np.dtype(np.uint16): cv2.CV_16U,
                         np.dtype(np.float32): cv2.CV_32F}.get(frame.dtype)
                if depth is None:
                    # e.g. float64/int32: no CUDA Gaussian filter for that depth
                    return cv2.GaussianBlur(frame, ksize, sigma)
                channels = 1 if frame.ndim == 2 else frame.shape[2]
                cv_type = cv2.CV_MAKETYPE(depth, channels)

                gpu_frame = cv2.cuda_GpuMat()
                gpu_frame.upload(np.ascontiguousarray(frame))

                # createGaussianFilter takes OpenCV type ids, not numpy dtypes
                gpu_filter = cv2.cuda.createGaussianFilter(
                    cv_type, cv_type, ksize, sigma
                )
                gpu_result = gpu_filter.apply(gpu_frame)
                
                return gpu_result.download()
                
            elif self.backend == GPUBackend.OPENCL:
                # OpenCL acceleration
                umat_frame = cv2.UMat(frame)
                result = cv2.GaussianBlur(umat_frame, ksize, sigma)
                return result.get()
                
            else:
                # CPU fallback
                return cv2.GaussianBlur(frame, ksize, sigma)
                
        except Exception as e:
            self.logger.warning(f"GPU blur failed, using CPU: {e}")
            return cv2.GaussianBlur(frame, ksize, sigma)
    
    def apply_sobel_gpu(
        self,
        frame: np.ndarray,
        dx: int = 1,
        dy: int = 0,
        ksize: int = 3
    ) -> np.ndarray:
        """
        Apply Sobel filter using GPU
        
        Args:
            frame: Input frame (grayscale)
            dx: Derivative order in x
            dy: Derivative order in y
            ksize: Kernel size
            
        Returns:
            Sobel result
        """
        try:
            if self.backend == GPUBackend.CUDA:
                # CUDA acceleration
                gpu_frame = cv2.cuda_GpuMat()
                gpu_frame.upload(frame)
                
                # Determine srcType based on frame dtype
                if frame.dtype == np.uint8:
                    src_type = cv2.CV_8UC1
                elif frame.dtype == np.uint16:
                    src_type = cv2.CV_16UC1
                elif frame.dtype == np.float32:
                    src_type = cv2.CV_32FC1
                else:
                    src_type = cv2.CV_8UC1
                
                gpu_filter = cv2.cuda.createSobelFilter(
                    src_type, cv2.CV_32F, dx, dy, ksize
                )
                gpu_result = gpu_filter.apply(gpu_frame)
                
                return gpu_result.download()
                
            elif self.backend == GPUBackend.OPENCL:
                # OpenCL acceleration
                umat_frame = cv2.UMat(frame)
                result = cv2.Sobel(umat_frame, cv2.CV_64F, dx, dy, ksize=ksize)
                return result.get()
                
            else:
                # CPU fallback
                return cv2.Sobel(frame, cv2.CV_64F, dx, dy, ksize=ksize)
                
        except Exception as e:
            self.logger.warning(f"GPU Sobel failed, using CPU: {e}")
            return cv2.Sobel(frame, cv2.CV_64F, dx, dy, ksize=ksize)
    
    def calculate_psnr_gpu(
        self,
        frame1: np.ndarray,
        frame2: np.ndarray
    ) -> float:
        """
        Calculate PSNR using GPU (if available)
        
        Args:
            frame1: First frame
            frame2: Second frame
            
        Returns:
            PSNR value (dB)
        """
        # cv2.PSNR assumes a peak of 255 unless told otherwise; 10/16-bit frames need
        # their real peak or the dB value is meaningless.
        peak = _psnr_peak(frame1, frame2)
        try:
            # PSNR is fast on CPU and CUDA implementation has compatibility issues
            # with certain GPU configurations, so we use CPU directly for reliability
            if self.backend == GPUBackend.OPENCL:
                # OpenCL acceleration works reliably
                umat1 = cv2.UMat(frame1)
                umat2 = cv2.UMat(frame2)
                psnr = cv2.PSNR(umat1, umat2, peak)
                return float(psnr)

            else:
                # CPU fallback
                return float(cv2.PSNR(frame1, frame2, peak))

        except Exception as e:
            self.logger.warning(f"GPU PSNR failed, using CPU: {e}")
            return float(cv2.PSNR(frame1, frame2, peak))

    def calculate_ssim_gpu(
        self,
        frame1: np.ndarray,
        frame2: np.ndarray
    ) -> float:
        """
        Calculate SSIM using GPU (if available)
        Note: Full SSIM on GPU is complex, using simplified version or CPU fallback
        
        Args:
            frame1: First frame
            frame2: Second frame
            
        Returns:
            SSIM value (0-1)
        """
        try:
            # For now, use CPU implementation as full SSIM on CUDA is complex to implement from scratch
            # and OpenCV doesn't have a direct cv2.cuda.SSIM function yet
            
            # Convert to grayscale
            gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
            
            # Use skimage if available (standard implementation)
            try:
                from skimage.metrics import structural_similarity as ssim
                return float(ssim(gray1, gray2))
            except ImportError:
                # Custom simple implementation if skimage not available
                C1 = (0.01 * 255)**2
                C2 = (0.03 * 255)**2
                
                img1 = gray1.astype(float)
                img2 = gray2.astype(float)
                
                kernel = cv2.getGaussianKernel(11, 1.5)
                window = np.outer(kernel, kernel.transpose())
                
                mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]  # valid mode
                mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
                
                mu1_sq = mu1**2
                mu2_sq = mu2**2
                mu1_mu2 = mu1 * mu2
                
                sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
                sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
                sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2
                
                ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
                return float(ssim_map.mean())
                
        except Exception as e:
            self.logger.warning(f"SSIM calculation failed: {e}")
            return 0.0

    def _estimate_noise_cpu(self, frame: np.ndarray) -> float:
        """CPU noise estimate (median absolute deviation); used as the fallback."""
        return _noise_score_u8(_gray_u8(frame))

    def estimate_noise_gpu(self, frame: np.ndarray) -> float:
        """
        Estimate noise level using GPU (Median Absolute Deviation approximation)

        Args:
            frame: Input frame (BGR or grayscale)

        Returns:
            Noise level (0-100)
        """
        try:
            # The CUDA/OpenCL filters below are 8-bit; reduce 10/16-bit frames first.
            frame = _to_uint8(frame)
            if self.backend == GPUBackend.CUDA:
                # A 3x3 median + mean on one 8-bit frame is a few ms on the CPU, and the
                # old CUDA approximation (Gaussian residual, 2.5x scale) gave ~3.4x
                # different scores than the CPU path. Use the reference estimator so
                # results don't depend on whether OpenCV was built with CUDA.
                return self._estimate_noise_cpu(frame)

            elif self.backend == GPUBackend.OPENCL:
                umat_frame = cv2.UMat(frame)
                if len(frame.shape) == 3 and frame.shape[2] == 3:
                    umat_gray = cv2.cvtColor(umat_frame, cv2.COLOR_BGR2GRAY)
                else:
                    umat_gray = umat_frame

                # OpenCL has medianBlur
                umat_median = cv2.medianBlur(umat_gray, 3)

                diff = cv2.absdiff(umat_gray, umat_median)
                mad = cv2.mean(diff)[0]

                noise_sigma = 1.4826 * mad
                return float(min(100, noise_sigma / 2))

            else:
                # CPU fallback
                return self._estimate_noise_cpu(frame)

        except Exception as e:
            # Previously returned 0.0 here, i.e. "no noise" after a CUDA OOM / kernel error.
            self.logger.warning(f"GPU noise estimation failed, using CPU: {e}")
            try:
                return self._estimate_noise_cpu(frame)
            except Exception as cpu_exc:
                self.logger.warning(f"CPU noise estimation failed: {cpu_exc}")
                return 0.0

    def _blockiness_cpu(self, frame: np.ndarray) -> float:
        gray = _gray_u8(frame)
        edges = cv2.Sobel(gray, cv2.CV_32F, 1, 1, ksize=3)
        return _blockiness_score(edges)

    def detect_blockiness_gpu(self, frame: np.ndarray) -> float:
        """
        Detect blockiness artifacts using GPU (Edge analysis)

        Args:
            frame: Input frame (BGR or grayscale)

        Returns:
            Blockiness score (0-100)
        """
        try:
            frame = _to_uint8(frame)
            if self.backend == GPUBackend.CUDA:
                gpu_frame = cv2.cuda_GpuMat()
                # Handle both BGR and grayscale input
                if len(frame.shape) == 3 and frame.shape[2] == 3:
                    gpu_frame.upload(np.ascontiguousarray(frame))
                    gpu_gray = cv2.cuda.cvtColor(gpu_frame, cv2.COLOR_BGR2GRAY)
                else:
                    # Already grayscale
                    gpu_frame.upload(np.ascontiguousarray(frame))
                    gpu_gray = gpu_frame

                # Calculate edges
                gpu_sobel = cv2.cuda.createSobelFilter(cv2.CV_8UC1, cv2.CV_32F, 1, 1, 3)
                gpu_edges = gpu_sobel.apply(gpu_gray)

                # Download for periodicity check (complex to do fully on GPU without custom kernel)
                edges = gpu_edges.download()
                return _blockiness_score(edges)

            # OpenCL / CPU backend: callers (AdvancedMetrics) do not fall back themselves,
            # and used to receive a constant 0.0 here. Compute the same score on the CPU.
            return self._blockiness_cpu(frame)

        except Exception as e:
            self.logger.warning(f"GPU blockiness detection failed, using CPU: {e}")
            try:
                return self._blockiness_cpu(frame)
            except Exception as cpu_exc:
                self.logger.warning(f"CPU blockiness detection failed: {cpu_exc}")
                return 0.0

    def _banding_cpu(self, frame: np.ndarray) -> float:
        gray = _gray_u8(frame)
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return _banding_score(grad_x, grad_y)

    def detect_banding_gpu(self, frame: np.ndarray) -> float:
        """
        Detect color banding using GPU (Gradient analysis)

        Args:
            frame: Input frame (BGR or grayscale)

        Returns:
            Banding score (0-100)
        """
        try:
            frame = _to_uint8(frame)
            if self.backend == GPUBackend.CUDA:
                gpu_frame = cv2.cuda_GpuMat()
                # Handle both BGR and grayscale input
                if len(frame.shape) == 3 and frame.shape[2] == 3:
                    gpu_frame.upload(np.ascontiguousarray(frame))
                    gpu_gray = cv2.cuda.cvtColor(gpu_frame, cv2.COLOR_BGR2GRAY)
                else:
                    # Already grayscale
                    gpu_frame.upload(np.ascontiguousarray(frame))
                    gpu_gray = gpu_frame

                # Calculate gradients
                gpu_sobel_x = cv2.cuda.createSobelFilter(cv2.CV_8UC1, cv2.CV_32F, 1, 0, 3)
                gpu_sobel_y = cv2.cuda.createSobelFilter(cv2.CV_8UC1, cv2.CV_32F, 0, 1, 3)

                grad_x = gpu_sobel_x.apply(gpu_gray)
                grad_y = gpu_sobel_y.apply(gpu_gray)

                # Download gradients and calculate magnitude on CPU
                # (cv2.cuda.magnitude requires CV_32FC2 which is complex, not two separate mats)
                return _banding_score(grad_x.download(), grad_y.download())

            # OpenCL / CPU backend: compute the same score on the CPU (was a constant 0.0).
            return self._banding_cpu(frame)

        except Exception as e:
            self.logger.warning(f"GPU banding detection failed, using CPU: {e}")
            try:
                return self._banding_cpu(frame)
            except Exception as cpu_exc:
                self.logger.warning(f"CPU banding detection failed: {cpu_exc}")
                return 0.0

    def get_performance_info(self) -> Dict[str, Any]:
        """
        Get GPU performance information
        
        Returns:
            Dictionary with performance info
        """
        info = {
            'backend': self.backend.value,
            'gpu_available': self.gpu_available,
            'device_name': self.device_name
        }
        
        if self.backend == GPUBackend.CUDA:
            try:
                info['cuda_device_count'] = cv2.cuda.getCudaEnabledDeviceCount()
                info['cuda_version'] = cv2.cuda.getCudaVersion() if hasattr(cv2.cuda, 'getCudaVersion') else 'unknown'
                # Add video codec info
                codec_info = check_gpu_video_codec_support()
                info['nvdec_available'] = GPUVideoReader._nvdec_available if GPUVideoReader._nvdec_tested else 'untested'
                info['cudacodec_module'] = codec_info['cudacodec_module']
            except Exception as e:
                if hasattr(self, 'logger') and self.logger:
                    self.logger.debug(f"Failed to gather CUDA performance info: {e}")
        elif self.backend == GPUBackend.OPENCL:
            try:
                info['opencl_available'] = cv2.ocl.haveOpenCL()
                info['opencl_enabled'] = cv2.ocl.useOpenCL()
            except Exception as e:
                if hasattr(self, 'logger') and self.logger:
                    self.logger.debug(f"Failed to gather OpenCL performance info: {e}")
        
        return info


# Convenience functions
def check_gpu_support() -> Tuple[bool, str, str]:
    """
    Check GPU compute support (CUDA/OpenCL)
    
    Returns:
        Tuple of (supported, backend, device_name)
    """
    accel = GPUAccelerator()
    available, backend = accel.check_gpu_available()
    return available, backend, accel.device_name


def check_nvdec_support() -> Dict[str, Any]:
    """
    Check NVIDIA hardware video decoding (NVDEC) support.
    
    NVDEC provides GPU-accelerated video decoding for H.264, H.265, VP9, AV1.
    Requires OpenCV compiled with NVIDIA Video Codec SDK.
    
    Returns:
        Dictionary with NVDEC support status
    """
    return check_gpu_video_codec_support()
