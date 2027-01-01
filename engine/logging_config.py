"""
Structured Logging Configuration for Video Comparator
=====================================================
Provides centralized logging with:
- Console output with color coding
- File output with rotation
- Performance timing integration
- Module-specific log levels
"""

import logging
import logging.handlers
import os
import sys
from pathlib import Path
from typing import Optional, Dict, Any
from functools import wraps
import time
import threading
import copy
from datetime import datetime
from contextlib import contextmanager

# =============================================================================
# COLOR CODES FOR CONSOLE OUTPUT
# =============================================================================

class LogColors:
    """ANSI color codes for console output"""
    RESET = '\033[0m'
    BOLD = '\033[1m'
    DIM = '\033[2m'
    
    # Log levels
    DEBUG = '\033[36m'      # Cyan
    INFO = '\033[32m'       # Green
    WARNING = '\033[33m'    # Yellow
    ERROR = '\033[31m'      # Red
    CRITICAL = '\033[35m'   # Magenta
    
    # Special
    TIMING = '\033[34m'     # Blue
    PROGRESS = '\033[96m'   # Light Cyan
    SUCCESS = '\033[92m'    # Light Green

# =============================================================================
# CUSTOM FORMATTERS
# =============================================================================

class ColoredFormatter(logging.Formatter):
    """Formatter that adds colors to console output"""
    
    LEVEL_COLORS = {
        logging.DEBUG: LogColors.DEBUG,
        logging.INFO: LogColors.INFO,
        logging.WARNING: LogColors.WARNING,
        logging.ERROR: LogColors.ERROR,
        logging.CRITICAL: LogColors.CRITICAL,
    }
    
    def __init__(self, fmt: str = None, datefmt: str = None, use_colors: bool = True):
        super().__init__(fmt, datefmt)
        self.use_colors = use_colors and sys.stdout.isatty()
    
    def format(self, record: logging.LogRecord) -> str:
        if self.use_colors:
            # Colour a copy: the same record object is later formatted by the file
            # handler, which must not receive ANSI escape codes.
            record = copy.copy(record)
            color = self.LEVEL_COLORS.get(record.levelno, LogColors.RESET)
            record.levelname = f"{color}{record.levelname}{LogColors.RESET}"
            record.name = f"{LogColors.DIM}{record.name}{LogColors.RESET}"
        return super().format(record)


class PerformanceFormatter(logging.Formatter):
    """Formatter for performance/timing logs"""
    
    def format(self, record: logging.LogRecord) -> str:
        if hasattr(record, 'duration'):
            record.msg = f"⏱️  {record.msg} [{record.duration:.3f}s]"
        return super().format(record)

# =============================================================================
# CUSTOM LOG LEVELS
# =============================================================================

# Add custom TIMING level between DEBUG and INFO
TIMING_LEVEL = 15
logging.addLevelName(TIMING_LEVEL, 'TIMING')

# Add custom PROGRESS level
PROGRESS_LEVEL = 25
logging.addLevelName(PROGRESS_LEVEL, 'PROGRESS')

def timing(self, message, *args, **kwargs):
    """Log timing information"""
    if self.isEnabledFor(TIMING_LEVEL):
        self._log(TIMING_LEVEL, message, args, **kwargs)

def progress(self, message, *args, **kwargs):
    """Log progress information"""
    if self.isEnabledFor(PROGRESS_LEVEL):
        self._log(PROGRESS_LEVEL, message, args, **kwargs)

# Add methods to Logger class
logging.Logger.timing = timing
logging.Logger.progress = progress

# =============================================================================
# TIMING UTILITIES
# =============================================================================

class TimingStats:
    """Thread-safe timing statistics collector"""
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._timings: Dict[str, list] = {}
                    cls._instance._timing_lock = threading.Lock()
        return cls._instance
    
    def record(self, operation: str, duration: float):
        """Record a timing measurement"""
        with self._timing_lock:
            if operation not in self._timings:
                self._timings[operation] = []
            self._timings[operation].append(duration)
    
    @staticmethod
    def _summarize(operation: str, times: list) -> Dict[str, Any]:
        return {
            'operation': operation,
            'count': len(times),
            'total': sum(times),
            'mean': sum(times) / len(times) if times else 0,
            'min': min(times) if times else 0,
            'max': max(times) if times else 0,
        }

    def get_stats(self, operation: str = None) -> Dict[str, Any]:
        """Get timing statistics"""
        # Note: _timing_lock is a plain (non-reentrant) Lock, so never call get_stats()
        # recursively from inside the `with` block - the all-operations branch used to
        # do exactly that and deadlocked forever on its first call.
        with self._timing_lock:
            if operation:
                if operation not in self._timings:
                    return {}
                return self._summarize(operation, self._timings[operation])
            
            # Return all stats
            return {
                op: self._summarize(op, times) for op, times in self._timings.items()
            }
    
    def get_summary(self) -> str:
        """Get formatted summary of all timings"""
        stats = self.get_stats()
        if not stats:
            return "No timing data collected"
        
        lines = ["=" * 60, "PERFORMANCE TIMING SUMMARY", "=" * 60]
        
        # Sort by total time descending
        sorted_ops = sorted(stats.items(), key=lambda x: x[1]['total'], reverse=True)
        
        for op, data in sorted_ops:
            lines.append(f"\n{op}:")
            lines.append(f"  Calls: {data['count']}")
            lines.append(f"  Total: {data['total']:.3f}s")
            lines.append(f"  Mean:  {data['mean']:.3f}s")
            lines.append(f"  Range: {data['min']:.3f}s - {data['max']:.3f}s")
        
        lines.append("\n" + "=" * 60)
        total_time = sum(s['total'] for s in stats.values())
        lines.append(f"TOTAL TIME: {total_time:.3f}s")
        lines.append("=" * 60)
        
        return "\n".join(lines)
    
    def clear(self):
        """Clear all timing data"""
        with self._timing_lock:
            self._timings.clear()


@contextmanager
def timed_operation(operation_name: str, logger: logging.Logger = None):
    """Context manager for timing operations"""
    start = time.perf_counter()
    try:
        yield
    finally:
        duration = time.perf_counter() - start
        TimingStats().record(operation_name, duration)
        if logger:
            logger.timing(f"{operation_name}", extra={'duration': duration})


def timed(operation_name: str = None):
    """Decorator for timing functions"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            name = operation_name or f"{func.__module__}.{func.__name__}"
            start = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                duration = time.perf_counter() - start
                TimingStats().record(name, duration)
        return wrapper
    return decorator

# =============================================================================
# LOGGER SETUP
# =============================================================================

def setup_logging(
    log_dir: str = None,
    console_level: int = logging.INFO,
    file_level: int = logging.DEBUG,
    log_file_name: str = None,
    max_bytes: int = 10 * 1024 * 1024,  # 10MB
    backup_count: int = 5,
    module_levels: Dict[str, int] = None
) -> logging.Logger:
    """
    Setup logging configuration for the application.
    
    Args:
        log_dir: Directory for log files (default: ./logs)
        console_level: Minimum level for console output
        file_level: Minimum level for file output
        log_file_name: Custom log file name
        max_bytes: Maximum size per log file before rotation
        backup_count: Number of backup files to keep
        module_levels: Dict of module name -> log level overrides
    
    Returns:
        Root logger for the video comparator
    """
    # Create log directory
    if log_dir is None:
        log_dir = Path(__file__).parent / 'logs'
    else:
        log_dir = Path(log_dir)
    
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate log file name
    if log_file_name is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file_name = f"video_comparator_{timestamp}.log"
    
    log_file = log_dir / log_file_name
    
    # Create root logger for video comparator
    root_logger = logging.getLogger('video_comparator')
    root_logger.setLevel(logging.DEBUG)  # Capture everything, filter at handlers
    
    # Remove existing handlers
    root_logger.handlers.clear()
    
    # Console handler with colors
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_level)
    console_format = '%(asctime)s │ %(levelname)-8s │ %(name)-25s │ %(message)s'
    console_handler.setFormatter(ColoredFormatter(console_format, datefmt='%H:%M:%S'))
    root_logger.addHandler(console_handler)
    
    # File handler with rotation
    file_handler = logging.handlers.RotatingFileHandler(
        log_file,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding='utf-8'
    )
    file_handler.setLevel(file_level)
    file_format = '%(asctime)s | %(levelname)-8s | %(name)-30s | %(funcName)-20s | %(message)s'
    file_handler.setFormatter(logging.Formatter(file_format, datefmt='%Y-%m-%d %H:%M:%S'))
    root_logger.addHandler(file_handler)
    
    # Apply module-specific levels
    if module_levels:
        for module, level in module_levels.items():
            logging.getLogger(f'video_comparator.{module}').setLevel(level)
    
    root_logger.info(f"Logging initialized. Log file: {log_file}")
    
    return root_logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger for a specific module.
    
    Args:
        name: Module name (will be prefixed with 'video_comparator.')
    
    Returns:
        Logger instance
    """
    if not name.startswith('video_comparator.'):
        name = f'video_comparator.{name}'
    return logging.getLogger(name)


# =============================================================================
# PROGRESS TRACKING
# =============================================================================

class ProgressTracker:
    """
    Track progress of long-running operations with time estimation.
    """
    
    def __init__(self, total: int, operation_name: str = "Operation", logger: logging.Logger = None):
        self.total = total
        self.operation_name = operation_name
        self.logger = logger or get_logger('progress')
        self.current = 0
        self.start_time = time.perf_counter()
        self.last_report_time = self.start_time
        self.report_interval = 2.0  # Report every 2 seconds minimum
        self._lock = threading.Lock()
        self._callbacks = []
    
    def add_callback(self, callback):
        """Add a progress callback function(current, total, eta_seconds, message)"""
        self._callbacks.append(callback)
    
    def update(self, increment: int = 1, message: str = None) -> Optional[Dict[str, Any]]:
        """
        Update progress and optionally report.
        
        Returns progress info if a report was generated, None otherwise.
        """
        with self._lock:
            self.current += increment
            
            current_time = time.perf_counter()
            elapsed = current_time - self.start_time
            
            # Check if we should report
            should_report = (
                current_time - self.last_report_time >= self.report_interval or
                self.current == self.total or
                self.current == 1
            )
            
            if not should_report:
                return None
            
            self.last_report_time = current_time
            
            # Calculate progress
            progress_pct = (self.current / self.total) * 100 if self.total > 0 else 0
            
            # Estimate time remaining
            if self.current > 0 and elapsed > 0:
                rate = self.current / elapsed
                remaining = (self.total - self.current) / rate if rate > 0 else 0
            else:
                remaining = 0
            
            # Format message
            if message is None:
                message = f"{self.operation_name}: {self.current}/{self.total}"
            
            progress_info = {
                'current': self.current,
                'total': self.total,
                'percent': progress_pct,
                'elapsed': elapsed,
                'eta_seconds': remaining,
                'rate': self.current / elapsed if elapsed > 0 else 0,
                'message': message
            }
            
            # Log progress
            eta_str = self._format_time(remaining) if remaining > 0 else "completing..."
            self.logger.progress(
                f"{message} ({progress_pct:.1f}%) - ETA: {eta_str}"
            )
            
            # Call callbacks
            for callback in self._callbacks:
                try:
                    callback(self.current, self.total, remaining, message)
                except Exception as e:
                    self.logger.error(f"Progress callback error: {e}")
            
            return progress_info
    
    def _format_time(self, seconds: float) -> str:
        """Format seconds into human-readable string"""
        if seconds < 60:
            return f"{seconds:.0f}s"
        elif seconds < 3600:
            minutes = seconds // 60
            secs = seconds % 60
            return f"{minutes:.0f}m {secs:.0f}s"
        else:
            hours = seconds // 3600
            minutes = (seconds % 3600) // 60
            return f"{hours:.0f}h {minutes:.0f}m"
    
    def finish(self) -> Dict[str, Any]:
        """Mark operation as complete and return final stats"""
        with self._lock:
            elapsed = time.perf_counter() - self.start_time
            
            stats = {
                'total_items': self.total,
                'elapsed_seconds': elapsed,
                'rate': self.total / elapsed if elapsed > 0 else 0
            }
            
            self.logger.info(
                f"{self.operation_name} completed: {self.total} items in {self._format_time(elapsed)}"
            )
            
            return stats


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def log_exception(logger: logging.Logger, exc: Exception, context: str = None):
    """Log an exception with full traceback"""
    import traceback
    
    msg = f"Exception in {context}: " if context else "Exception: "
    msg += f"{type(exc).__name__}: {exc}"
    
    logger.error(msg)
    logger.debug(f"Traceback:\n{traceback.format_exc()}")


def log_video_info(logger: logging.Logger, video_path: str, info: Dict[str, Any]):
    """Log video information in a structured way"""
    logger.info(f"Video: {Path(video_path).name}")
    logger.info(f"  Resolution: {info.get('width', '?')}x{info.get('height', '?')}")
    logger.info(f"  Duration: {info.get('duration', '?')}s")
    logger.info(f"  Codec: {info.get('codec', '?')}")
    logger.info(f"  HDR: {info.get('hdr_format', 'SDR')}")


# =============================================================================
# MODULE INITIALIZATION
# =============================================================================

# Initialize default logging when module is imported
_default_logger = None

def init_default_logging():
    """Initialize default logging configuration"""
    global _default_logger
    if _default_logger is None:
        _default_logger = setup_logging(console_level=logging.INFO)
    return _default_logger


if __name__ == '__main__':
    # Test logging setup
    logger = setup_logging(console_level=logging.DEBUG)
    
    logger.debug("This is a debug message")
    logger.info("This is an info message")
    logger.warning("This is a warning message")
    logger.error("This is an error message")
    logger.timing("Frame extraction", extra={'duration': 1.234})
    logger.progress("Processing frames: 50/100 (50%)")
    
    # Test timing
    with timed_operation("test_operation", logger):
        time.sleep(0.1)
    
    # Test progress tracker
    tracker = ProgressTracker(100, "Test Operation", logger)
    for i in range(100):
        tracker.update(1)
        time.sleep(0.01)
    tracker.finish()
    
    # Print timing summary
    print(TimingStats().get_summary())
