"""
Unified Error Handling for Video Comparator
============================================
Provides centralized error handling with:
- Error codes and categories
- Recovery suggestions
- Error aggregation and reporting
- Exception chaining
"""

import logging
from enum import Enum, auto
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Callable, Type, Any, Tuple
from functools import wraps
from datetime import datetime
from pathlib import Path

logger = logging.getLogger('video_comparator.errors')

# =============================================================================
# ERROR CODES
# =============================================================================

class ErrorCategory(Enum):
    """Categories of errors for grouping and handling"""
    FILE_IO = auto()
    VIDEO_DECODE = auto()
    FRAME_EXTRACTION = auto()
    ANALYSIS = auto()
    GPU = auto()
    NEURAL = auto()
    CONFIGURATION = auto()
    MEMORY = auto()
    NETWORK = auto()
    DEPENDENCY = auto()
    VALIDATION = auto()
    UNKNOWN = auto()


class ErrorCode(Enum):
    """Specific error codes with descriptions"""
    
    # File I/O Errors (1000-1099)
    FILE_NOT_FOUND = (1000, ErrorCategory.FILE_IO, "File not found")
    FILE_NOT_READABLE = (1001, ErrorCategory.FILE_IO, "File cannot be read")
    FILE_NOT_WRITABLE = (1002, ErrorCategory.FILE_IO, "File cannot be written")
    INVALID_PATH = (1003, ErrorCategory.FILE_IO, "Invalid file path")
    PERMISSION_DENIED = (1004, ErrorCategory.FILE_IO, "Permission denied")
    DISK_FULL = (1005, ErrorCategory.FILE_IO, "Disk space full")
    
    # Video Decode Errors (1100-1199)
    INVALID_VIDEO = (1100, ErrorCategory.VIDEO_DECODE, "Invalid or corrupted video file")
    UNSUPPORTED_CODEC = (1101, ErrorCategory.VIDEO_DECODE, "Unsupported video codec")
    DECODE_FAILED = (1102, ErrorCategory.VIDEO_DECODE, "Video decode failed")
    NO_VIDEO_STREAM = (1103, ErrorCategory.VIDEO_DECODE, "No video stream found")
    DURATION_UNKNOWN = (1104, ErrorCategory.VIDEO_DECODE, "Cannot determine video duration")
    
    # Frame Extraction Errors (1200-1299)
    FRAME_EXTRACT_FAILED = (1200, ErrorCategory.FRAME_EXTRACTION, "Failed to extract frame")
    NO_FRAMES_EXTRACTED = (1201, ErrorCategory.FRAME_EXTRACTION, "No frames could be extracted")
    FRAME_CORRUPT = (1202, ErrorCategory.FRAME_EXTRACTION, "Extracted frame is corrupt")
    SEEK_FAILED = (1203, ErrorCategory.FRAME_EXTRACTION, "Failed to seek to frame position")
    
    # Analysis Errors (1300-1399)
    ANALYSIS_FAILED = (1300, ErrorCategory.ANALYSIS, "Analysis operation failed")
    INSUFFICIENT_DATA = (1301, ErrorCategory.ANALYSIS, "Insufficient data for analysis")
    METRIC_CALCULATION_FAILED = (1302, ErrorCategory.ANALYSIS, "Metric calculation failed")
    INCOMPATIBLE_VIDEOS = (1303, ErrorCategory.ANALYSIS, "Videos are not comparable")
    
    # GPU Errors (1400-1499)
    GPU_NOT_AVAILABLE = (1400, ErrorCategory.GPU, "GPU not available")
    GPU_OUT_OF_MEMORY = (1401, ErrorCategory.GPU, "GPU out of memory")
    CUDA_ERROR = (1402, ErrorCategory.GPU, "CUDA error occurred")
    GPU_INIT_FAILED = (1403, ErrorCategory.GPU, "GPU initialization failed")
    
    # Neural/ML Errors (1500-1599)
    MODEL_LOAD_FAILED = (1500, ErrorCategory.NEURAL, "Failed to load ML model")
    INFERENCE_FAILED = (1501, ErrorCategory.NEURAL, "Model inference failed")
    MODEL_NOT_FOUND = (1502, ErrorCategory.NEURAL, "ML model file not found")
    INVALID_MODEL = (1503, ErrorCategory.NEURAL, "Invalid or incompatible model")
    
    # Configuration Errors (1600-1699)
    CONFIG_INVALID = (1600, ErrorCategory.CONFIGURATION, "Invalid configuration")
    CONFIG_MISSING = (1601, ErrorCategory.CONFIGURATION, "Required configuration missing")
    CONFIG_PARSE_ERROR = (1602, ErrorCategory.CONFIGURATION, "Failed to parse configuration")
    
    # Memory Errors (1700-1799)
    OUT_OF_MEMORY = (1700, ErrorCategory.MEMORY, "Out of memory")
    MEMORY_LIMIT_EXCEEDED = (1701, ErrorCategory.MEMORY, "Memory limit exceeded")
    
    # Dependency Errors (1800-1899)
    MISSING_DEPENDENCY = (1800, ErrorCategory.DEPENDENCY, "Required dependency not installed")
    VERSION_MISMATCH = (1801, ErrorCategory.DEPENDENCY, "Dependency version mismatch")
    IMPORT_FAILED = (1802, ErrorCategory.DEPENDENCY, "Failed to import module")
    
    # Validation Errors (1900-1999)
    INVALID_INPUT = (1900, ErrorCategory.VALIDATION, "Invalid input provided")
    VALUE_OUT_OF_RANGE = (1901, ErrorCategory.VALIDATION, "Value out of acceptable range")
    TYPE_ERROR = (1902, ErrorCategory.VALIDATION, "Incorrect type")
    
    # Unknown/Generic (9000-9999)
    UNKNOWN_ERROR = (9000, ErrorCategory.UNKNOWN, "Unknown error occurred")
    INTERNAL_ERROR = (9001, ErrorCategory.UNKNOWN, "Internal error")
    
    def __init__(self, code: int, category: ErrorCategory, description: str):
        self._code = code
        self._category = category
        self._description = description
    
    @property
    def code(self) -> int:
        return self._code
    
    @property
    def category(self) -> ErrorCategory:
        return self._category
    
    @property
    def description(self) -> str:
        return self._description


# =============================================================================
# RECOVERY SUGGESTIONS
# =============================================================================

RECOVERY_SUGGESTIONS: Dict[ErrorCode, List[str]] = {
    ErrorCode.FILE_NOT_FOUND: [
        "Check if the file path is correct",
        "Verify the file exists in the specified location",
        "Check for typos in the filename",
    ],
    ErrorCode.INVALID_VIDEO: [
        "Try re-downloading the video file",
        "Check if the file is fully downloaded",
        "Try playing the video in VLC to verify it's valid",
        "The file may be corrupted - try a different source",
    ],
    ErrorCode.UNSUPPORTED_CODEC: [
        "Install additional codecs (K-Lite Codec Pack for Windows)",
        "Convert the video to a supported format (H.264/H.265)",
        "Install FFmpeg with full codec support",
    ],
    ErrorCode.GPU_NOT_AVAILABLE: [
        "Check if CUDA drivers are installed",
        "Verify GPU is recognized by the system",
        "Try updating graphics drivers",
        "Fall back to CPU processing (slower but works)",
    ],
    ErrorCode.GPU_OUT_OF_MEMORY: [
        "Reduce batch size in configuration",
        "Close other GPU-intensive applications",
        "Use CPU processing instead",
        "Reduce the number of frames to analyze",
    ],
    ErrorCode.MODEL_LOAD_FAILED: [
        "Download the model file again",
        "Check if model file exists in the models directory",
        "Verify you have the correct model version",
        "Check available disk space",
    ],
    ErrorCode.OUT_OF_MEMORY: [
        "Close other applications to free memory",
        "Reduce the number of frames to analyze",
        "Enable streaming mode for large videos",
        "Process videos one at a time",
    ],
    ErrorCode.MISSING_DEPENDENCY: [
        "Run: pip install -r requirements.txt",
        "Check if all optional dependencies are installed",
        "Verify Python version compatibility",
    ],
    ErrorCode.PERMISSION_DENIED: [
        "Run the application with appropriate permissions",
        "Check file/folder permissions",
        "Try saving to a different location",
    ],
}


# =============================================================================
# CUSTOM EXCEPTION CLASSES
# =============================================================================

@dataclass
class ErrorContext:
    """Context information for an error"""
    timestamp: datetime = field(default_factory=datetime.now)
    operation: str = ""
    video_path: str = ""
    frame_number: int = -1
    additional_info: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'timestamp': self.timestamp.isoformat(),
            'operation': self.operation,
            'video_path': self.video_path,
            'frame_number': self.frame_number,
            'additional_info': self.additional_info,
        }


class VideoComparatorError(Exception):
    """Base exception for all video comparator errors"""
    
    def __init__(
        self,
        error_code: ErrorCode,
        message: str = None,
        context: ErrorContext = None,
        cause: Exception = None,
        recoverable: bool = True
    ):
        self.error_code = error_code
        self.message = message or error_code.description
        self.context = context or ErrorContext()
        self.cause = cause
        self.recoverable = recoverable
        self.suggestions = RECOVERY_SUGGESTIONS.get(error_code, [])
        
        super().__init__(self.format_message())
    
    def format_message(self) -> str:
        """Format the full error message"""
        parts = [
            f"[{self.error_code.name}] {self.message}"
        ]
        
        if self.context.operation:
            parts.append(f"  Operation: {self.context.operation}")
        
        if self.context.video_path:
            parts.append(f"  Video: {self.context.video_path}")
        
        if self.context.frame_number >= 0:
            parts.append(f"  Frame: {self.context.frame_number}")
        
        if self.cause:
            parts.append(f"  Caused by: {type(self.cause).__name__}: {self.cause}")
        
        return "\n".join(parts)
    
    def get_recovery_suggestions(self) -> List[str]:
        """Get suggestions for recovering from this error"""
        return self.suggestions
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'error_code': self.error_code.name,
            'code_number': self.error_code.code,
            'category': self.error_code.category.name,
            'message': self.message,
            'context': self.context.to_dict(),
            'recoverable': self.recoverable,
            'suggestions': self.suggestions,
            'cause': str(self.cause) if self.cause else None,
        }


# Specific exception types for convenience
class FileError(VideoComparatorError):
    """File-related errors"""
    def __init__(self, error_code: ErrorCode, path: str, **kwargs):
        context = ErrorContext(video_path=path, operation="file_operation")
        super().__init__(error_code, context=context, **kwargs)


class VideoDecodeError(VideoComparatorError):
    """Video decoding errors"""
    def __init__(self, error_code: ErrorCode, video_path: str, **kwargs):
        context = ErrorContext(video_path=video_path, operation="video_decode")
        super().__init__(error_code, context=context, **kwargs)


class AnalysisError(VideoComparatorError):
    """Analysis errors"""
    def __init__(self, error_code: ErrorCode, operation: str, **kwargs):
        context = ErrorContext(operation=operation)
        super().__init__(error_code, context=context, **kwargs)


class GPUError(VideoComparatorError):
    """GPU-related errors"""
    def __init__(self, error_code: ErrorCode, **kwargs):
        context = ErrorContext(operation="gpu_operation")
        super().__init__(error_code, context=context, recoverable=True, **kwargs)


class ConfigurationError(VideoComparatorError):
    """Configuration errors"""
    def __init__(self, error_code: ErrorCode, config_key: str = None, **kwargs):
        context = ErrorContext(
            operation="configuration",
            additional_info={'config_key': config_key} if config_key else {}
        )
        super().__init__(error_code, context=context, **kwargs)


# =============================================================================
# ERROR HANDLER
# =============================================================================

class ErrorHandler:
    """
    Centralized error handler for aggregating and reporting errors.
    """
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._errors: List[VideoComparatorError] = []
            cls._instance._warnings: List[str] = []
            cls._instance._callbacks: List[Callable] = []
            cls._instance._suppress_categories: set = set()
        return cls._instance
    
    def record_error(self, error: VideoComparatorError):
        """Record an error (unless its category has been suppressed)"""
        if error.error_code.category in self._suppress_categories:
            return
        self._errors.append(error)
        
        # Log the error
        logger.error(error.format_message())
        
        # Call registered callbacks
        for callback in self._callbacks:
            try:
                callback(error)
            except Exception as e:
                logger.warning(f"Error callback failed: {e}")
    
    def record_warning(self, message: str, _category: ErrorCategory = None):
        """Record a warning"""
        self._warnings.append(message)
        logger.warning(message)
    
    def add_callback(self, callback: Callable[[VideoComparatorError], None]):
        """Add a callback to be called when errors occur"""
        self._callbacks.append(callback)
    
    def suppress_category(self, category: ErrorCategory):
        """Suppress errors of a specific category"""
        self._suppress_categories.add(category)
    
    def unsuppress_category(self, category: ErrorCategory):
        """Unsuppress errors of a specific category"""
        self._suppress_categories.discard(category)
    
    def get_errors(self, category: ErrorCategory = None) -> List[VideoComparatorError]:
        """Get recorded errors, optionally filtered by category"""
        if category:
            return [e for e in self._errors if e.error_code.category == category]
        return self._errors.copy()
    
    def get_warnings(self) -> List[str]:
        """Get recorded warnings"""
        return self._warnings.copy()
    
    def has_errors(self, category: ErrorCategory = None) -> bool:
        """Check if any errors have been recorded"""
        if category:
            return any(e.error_code.category == category for e in self._errors)
        return len(self._errors) > 0
    
    def has_fatal_errors(self) -> bool:
        """Check if any non-recoverable errors have been recorded"""
        return any(not e.recoverable for e in self._errors)
    
    def clear(self):
        """Clear all recorded errors and warnings"""
        self._errors.clear()
        self._warnings.clear()
        self._suppress_categories.clear()
    
    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of all errors and warnings"""
        errors_by_category = {}
        for error in self._errors:
            cat = error.error_code.category.name
            if cat not in errors_by_category:
                errors_by_category[cat] = []
            errors_by_category[cat].append(error.to_dict())
        
        return {
            'total_errors': len(self._errors),
            'total_warnings': len(self._warnings),
            'has_fatal': self.has_fatal_errors(),
            'errors_by_category': errors_by_category,
            'warnings': self._warnings,
            'all_suggestions': list({
                s for e in self._errors for s in e.suggestions
            }),
        }
    
    def _format_error_lines(self, lines: list) -> None:
        """Append formatted error lines to the report."""
        lines.append(f"ERRORS ({len(self._errors)}):")
        lines.append("-" * 40)
        for i, error in enumerate(self._errors, 1):
            lines.append(f"\n{i}. [{error.error_code.name}] {error.message}")
            if error.context.video_path:
                lines.append(f"   File: {error.context.video_path}")
            if error.suggestions:
                lines.append("   Suggestions:")
                for suggestion in error.suggestions[:3]:
                    lines.append(f"   • {suggestion}")

    def format_report(self) -> str:
        """Format a human-readable error report"""
        if not self._errors and not self._warnings:
            return "No errors or warnings recorded."
        
        lines = ["=" * 60, "ERROR REPORT", "=" * 60, ""]
        
        if self._errors:
            self._format_error_lines(lines)
        
        if self._warnings:
            lines.append(f"\nWARNINGS ({len(self._warnings)}):")
            lines.append("-" * 40)
            for warning in self._warnings:
                lines.append(f"• {warning}")
        
        lines.append("\n" + "=" * 60)
        
        return "\n".join(lines)


# =============================================================================
# DECORATORS
# =============================================================================

def handle_errors(
    default_return: Any = None,
    error_code: ErrorCode = ErrorCode.UNKNOWN_ERROR,
    reraise: bool = False,
    _log_level: int = logging.ERROR
):
    """
    Decorator for handling errors in functions.
    
    Args:
        default_return: Value to return on error
        error_code: Default error code to use
        reraise: Whether to reraise the exception after handling
        _log_level: Log level for the error (reserved for future use)
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except VideoComparatorError:
                # Already a handled error, re-record and optionally reraise
                raise
            except Exception as e:
                # Wrap in VideoComparatorError
                error = VideoComparatorError(
                    error_code=error_code,
                    message=f"{func.__name__} failed: {str(e)}",
                    context=ErrorContext(operation=func.__name__),
                    cause=e
                )
                
                ErrorHandler().record_error(error)
                
                if reraise:
                    raise error from e
                
                return default_return
        
        return wrapper
    return decorator


def retry_on_error(
    max_attempts: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: tuple = (Exception,),
    on_retry: Callable = None
):
    """
    Decorator for retrying functions on error.
    
    Args:
        max_attempts: Maximum number of attempts
        delay: Initial delay between attempts (seconds)
        backoff: Multiplier for delay after each attempt
        exceptions: Tuple of exceptions to catch
        on_retry: Callback function(attempt, exception) on retry
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            import time
            
            current_delay = delay
            last_exception = None
            
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    
                    if attempt < max_attempts:
                        logger.warning(
                            f"{func.__name__} failed (attempt {attempt}/{max_attempts}): {e}"
                        )
                        
                        if on_retry:
                            on_retry(attempt, e)
                        
                        time.sleep(current_delay)
                        current_delay *= backoff
                    else:
                        logger.error(
                            f"{func.__name__} failed after {max_attempts} attempts: {e}"
                        )
            
            raise last_exception
        
        return wrapper
    return decorator


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def safe_execute(
    func: Callable,
    *args,
    error_code: ErrorCode = ErrorCode.UNKNOWN_ERROR,
    default: Any = None,
    context: ErrorContext = None,
    **kwargs
) -> Any:
    """
    Safely execute a function, catching and recording any errors.
    
    Args:
        func: Function to execute
        *args: Positional arguments for func
        error_code: Error code to use if an error occurs
        default: Default value to return on error
        context: Error context information
        **kwargs: Keyword arguments for func
    
    Returns:
        Function result or default value on error
    """
    try:
        return func(*args, **kwargs)
    except VideoComparatorError:
        raise
    except Exception as e:
        error = VideoComparatorError(
            error_code=error_code,
            message=str(e),
            context=context or ErrorContext(operation=func.__name__),
            cause=e
        )
        ErrorHandler().record_error(error)
        return default


def check_file_exists(path: str, must_be_file: bool = True) -> bool:
    """Check if a file exists and raise appropriate error if not"""
    p = Path(path)
    
    if not p.exists():
        raise FileError(ErrorCode.FILE_NOT_FOUND, path, message=f"File not found: {path}")
    
    if must_be_file and not p.is_file():
        raise FileError(ErrorCode.INVALID_PATH, path, message=f"Path is not a file: {path}")
    
    return True


def check_video_readable(path: str) -> bool:
    """Check if a video file can be read"""
    import cv2
    
    check_file_exists(path)
    
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        raise VideoDecodeError(
            ErrorCode.INVALID_VIDEO,
            path,
            message=f"Cannot open video: {path}"
        )
    
    ret, _ = cap.read()
    cap.release()
    
    if not ret:
        raise VideoDecodeError(
            ErrorCode.DECODE_FAILED,
            path,
            message=f"Cannot read frames from video: {path}"
        )
    
    return True


# =============================================================================
# GLOBAL ERROR HANDLER INSTANCE
# =============================================================================

def get_error_handler() -> ErrorHandler:
    """Get the global error handler instance"""
    return ErrorHandler()


def record_error(error: VideoComparatorError):
    """Convenience function to record an error"""
    get_error_handler().record_error(error)


def record_warning(message: str, category: ErrorCategory = None):
    """Convenience function to record a warning"""
    get_error_handler().record_warning(message, category)


# =============================================================================
# TEST
# =============================================================================

if __name__ == '__main__':
    # Setup logging
    logging.basicConfig(level=logging.DEBUG)
    
    # Test error creation
    error = VideoComparatorError(
        ErrorCode.FILE_NOT_FOUND,
        message="Test video not found",
        context=ErrorContext(
            video_path="/path/to/video.mp4",
            operation="test"
        )
    )
    
    print(error.format_message())
    print("\nSuggestions:")
    for s in error.get_recovery_suggestions():
        print(f"  • {s}")
    
    # Test error handler
    handler = get_error_handler()
    handler.record_error(error)
    handler.record_warning("This is a test warning")
    
    print("\n" + handler.format_report())
