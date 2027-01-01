#!/usr/bin/env python3
"""
Custom Exception Classes for Video Comparator
Provides specific exceptions for better error handling and debugging
"""


class VideoComparatorError(Exception):
    """Base exception for all video comparator errors"""
    pass


class VideoValidationError(VideoComparatorError):
    """Raised when a video file fails validation"""
    def __init__(self, filepath: str, reason: str):
        self.filepath = filepath
        self.reason = reason
        super().__init__(f"Video validation failed for '{filepath}': {reason}")


class CodecNotSupportedError(VideoComparatorError):
    """Raised when video codec is not supported by OpenCV"""
    def __init__(self, filepath: str, codec: str):
        self.filepath = filepath
        self.codec = codec
        super().__init__(
            f"Codec '{codec}' in '{filepath}' is not supported. "
            f"Please install additional codec support or convert the video."
        )


class AnalysisTimeoutError(VideoComparatorError):
    """Raised when analysis operation exceeds timeout"""
    def __init__(self, operation: str, timeout_seconds: int):
        self.operation = operation
        self.timeout_seconds = timeout_seconds
        super().__init__(
            f"Operation '{operation}' exceeded timeout of {timeout_seconds} seconds"
        )


class InsufficientDiskSpaceError(VideoComparatorError):
    """Raised when there's not enough disk space for output"""
    def __init__(self, required_mb: float, available_mb: float):
        self.required_mb = required_mb
        self.available_mb = available_mb
        super().__init__(
            f"Insufficient disk space. Required: {required_mb:.1f} MB, "
            f"Available: {available_mb:.1f} MB"
        )


class MediaInfoNotFoundError(VideoComparatorError):
    """Raised when MediaInfo is not available"""
    def __init__(self):
        super().__init__(
            "MediaInfo library not found. Please install:\n"
            "  pip install pymediainfo\n"
            "And ensure MediaInfo CLI is installed on your system."
        )


class CorruptedVideoError(VideoValidationError):
    """Raised when video file appears to be corrupted"""
    def __init__(self, filepath: str):
        super().__init__(filepath, "File appears to be corrupted or unreadable")


class CacheError(VideoComparatorError):
    """Raised when cache operations fail"""
    pass
