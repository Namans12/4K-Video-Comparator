#!/usr/bin/env python3
"""
4K Movie Video Comparator - Modern GUI Version
Comprehensive interface with Dark/Light mode, all analysis options, and live progress

Features:
- Dark/Light theme toggle
- All analysis modes (Ultra Fast, Fast, Balanced, Accurate, Same Source)
- Live animated progress bar with stage indicators
- GPU acceleration toggle
- Neural IQA tiebreaker option
- Same-source mode for HDR vs SDR comparisons
- Smart sampling and adaptive sampling options
- Video thumbnails preview
- Comprehensive results display
- HTML report generation and viewing
"""

# =============================================================================
# SUPPRESS OPENCV C++ LOGGING (must be done BEFORE importing cv2)
# =============================================================================
import runtime_bootstrap  # noqa: F401  (MUST be first: loads torch before numpy/cv2/scipy)
import os
import sys

# Set environment variables (backup approach)
os.environ['OPENCV_FFMPEG_LOGLEVEL'] = '-8'  # Quiet FFmpeg
os.environ['OPENCV_LOG_LEVEL'] = 'ERROR'     # Only show errors
os.environ['OPENCV_OPENCL_LOGGING'] = '0'    # Suppress OpenCL initialization messages
os.environ['OPENCV_OPENCL_DEBUG'] = '0'      # Suppress OpenCL debug messages
os.environ['OPENCV_VIDEOIO_DEBUG'] = '0'     # Suppress video I/O debug messages
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')  # Avoid OpenMP runtime clashes (NumPy/Torch)

# OS-level stderr redirection for C++ messages
# This redirects file descriptor 2 to a filtering pipe that drops OpenCV INFO messages
import threading

class StderrFilterThread:
    """
    Redirects stderr at the OS level and filters out OpenCV INFO messages.
    This catches C++ level output that Python-level filtering misses.
    """
    def __init__(self):
        self.filter_patterns = [
            rb'\[ INFO:',
            rb'cv::ocl::',
            rb'OpenCL:',
            rb'videoio_registry',
            rb'backend_plugin', 
            rb'plugin_loader',
            rb'registry_parallel',
            rb'VIDEOIO:',
            rb'ParallelBackendRegistry',
            rb'PluginBackend',
            rb'getPluginCandidates',
            rb'initCaptureAPI',
            rb'initWriterAPI',
            rb'checkCompatibility',
            rb'haveOpenCL',
            rb'getInitializedExecutionContext',
        ]
        self.original_stderr_fd = None
        self.write_fd = None
        self.read_fd = None
        self.filter_thread = None
        self.running = False
    
    def start(self):
        """Start filtering stderr."""
        try:
            # Disable OS-level stderr redirection on Windows (can raise OSError 22)
            if os.name == "nt":
                return
            # Avoid pipe/dup on environments without a real stderr (common on Windows GUI)
            if os.name == "nt":
                if sys.stderr is None or not hasattr(sys.stderr, "fileno"):
                    return
                try:
                    sys.stderr.fileno()
                except Exception:
                    return

            # Save original stderr fd
            self.original_stderr_fd = os.dup(2)
            
            # Create a pipe
            self.read_fd, self.write_fd = os.pipe()
            
            # Redirect stderr to write end of pipe
            os.dup2(self.write_fd, 2)
            
            # Start thread to read from pipe and filter
            self.running = True
            self.filter_thread = threading.Thread(target=self._filter_loop, daemon=True)
            self.filter_thread.start()
        except Exception:
            # If anything fails, don't break the program
            pass
    
    def _should_filter(self, line):
        """Check if line matches any filter pattern."""
        return any(pattern in line for pattern in self.filter_patterns)
    
    def _filter_loop(self):
        """Read from pipe and write filtered output to original stderr."""
        try:
            while self.running:
                try:
                    data = os.read(self.read_fd, 4096)
                    if not data:
                        break
                    
                    # Process line by line
                    for line in data.split(b'\n'):
                        if line and not self._should_filter(line):
                            os.write(self.original_stderr_fd, line + b'\n')
                except Exception:
                    break
        except Exception:
            pass

# Start stderr filtering before any cv2 import
_stderr_filter = StderrFilterThread()
_stderr_filter.start()


import tkinter as tk
from tkinter import filedialog, ttk, scrolledtext, messagebox
import threading
import time
import queue
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from PIL import Image, ImageOps, ImageTk
import io
import base64
import webbrowser

# torch is preloaded by runtime_bootstrap (first import above).

# Suppress OpenCV verbose logging
import cv2
try:
    if hasattr(cv2, "setLogLevel"):
        cv2.setLogLevel(0)  # 0 = SILENT (most aggressive suppression)
except Exception:
    pass

from nway_runtime import (
    canonical_video_id,
    canonical_pair_key,
    files_signature,
    pair_cache_key,
    config_fingerprint,
    run_seed_from_inputs,
    pair_seed,
    get_pair_cache,
    get_session_manager,
)
from preflight import run_preflight
from html_report_generator import audio_text


def _audio_label(source: Any) -> str:
    """One file's audio in words, from its metadata object or its exported dict; unknown channels are left out."""
    read = source.get if isinstance(source, dict) else lambda key: getattr(source, key, None)
    return audio_text(*(read(key) for key in ('audio_codec', 'audio_channels', 'audio_bitrate_kbps')))

# Import from refactored modules
try:
    from video_comparator import (
        MovieVideoComparator, ComparisonCancelled, build_enhanced_comparator_kwargs
    )
    from config import (
        VideoAnalysisConfig, 
        DEFAULT_CONFIG,
        get_fast_config,
        get_accurate_config,
        get_ultra_fast_config,
        get_same_source_config
    )
    from exceptions import (
        VideoValidationError,
        CorruptedVideoError,
        MediaInfoNotFoundError
    )
    from frame_extractor import FrameExtractor
    from utils import validate_video_file, format_time
except ImportError as e:
    root = tk.Tk()
    root.withdraw()
    error_msg = (
        "❌ Missing Dependencies!\n\n"
        f"Error: {str(e)}\n\n"
        "Please install required packages:\n\n"
        "pip install opencv-contrib-python pymediainfo numpy scikit-image scipy pillow\n\n"
        "Or run:\n"
        "pip install -r requirements.txt"
    )
    messagebox.showerror("Dependency Error", error_msg)
    sys.exit(1)


# ==================== THEME DEFINITIONS ====================

class ThemeManager:
    """Manages dark/light theme switching"""
    
    DARK_THEME = {
        'name': 'dark',
        'bg': '#0f0f0f',           # Deeper black
        'bg_secondary': '#1a1a2e',  # Dark blue tint
        'bg_tertiary': '#16213e',   # Slightly lighter
        'fg': '#eaeaea',            # Soft white
        'fg_secondary': '#a0a0a0',
        'fg_muted': '#666666',
        'accent': '#00d4ff',        # Cyan accent
        'accent_hover': '#00a8cc',
        'success': '#00e676',       # Vibrant green
        'warning': '#ffab00',       # Amber
        'error': '#ff5252',         # Bright red
        'border': '#2a2a4a',        # Subtle border
        'input_bg': '#1a1a2e',
        'input_fg': '#eaeaea',
        'button_bg': '#6c5ce7',     # Purple gradient start
        'button_fg': '#ffffff',
        'button_hover': '#a29bfe',  # Lighter purple
        'progress_bg': '#1a1a2e',
        'progress_fg': '#00d4ff',   # Cyan progress
        'scrollbar': '#3a3a5a',
        'highlight': '#00d4ff22',
        'card_bg': '#1a1a2e',       # Card background
        'thumbnail_bg': '#16213e',
        'title_fg': '#00d4ff',      # Cyan title
        'subtitle_fg': '#a0a0a0',
    }
    
    LIGHT_THEME = {
        'name': 'light',
        'bg': '#f8f9fa',            # Clean white
        'bg_secondary': '#ffffff',
        'bg_tertiary': '#e9ecef',
        'fg': '#212529',            # Dark text
        'fg_secondary': '#495057',
        'fg_muted': '#6c757d',
        'accent': '#0d6efd',        # Bootstrap blue
        'accent_hover': '#0b5ed7',
        'success': '#198754',       # Green
        'warning': '#ffc107',       # Yellow
        'error': '#dc3545',         # Red
        'border': '#dee2e6',
        'input_bg': '#ffffff',
        'input_fg': '#212529',
        'button_bg': '#6c5ce7',     # Purple
        'button_fg': '#ffffff',
        'button_hover': '#a29bfe',
        'progress_bg': '#e9ecef',
        'progress_fg': '#0d6efd',
        'scrollbar': '#adb5bd',
        'highlight': '#0d6efd22',
        'card_bg': '#ffffff',
        'thumbnail_bg': '#e9ecef',
        'title_fg': '#0d6efd',      # Blue title
        'subtitle_fg': '#6c757d',
    }
    
    def __init__(self):
        self.current_theme = self.DARK_THEME
        self.is_dark = True
    
    def toggle(self):
        """Toggle between dark and light theme"""
        self.is_dark = not self.is_dark
        self.current_theme = self.DARK_THEME if self.is_dark else self.LIGHT_THEME
        return self.current_theme
    
    def get(self, key: str) -> str:
        """Get current theme color"""
        return self.current_theme.get(key, '#ffffff')


# String constants (avoid duplication)
_FONT_FAMILY = "Segoe UI"
_STOP_TEXT = "⏹ Stop"
_VIDEO_FILES_LABEL = "Video files"
_ALL_FILES_LABEL = "All files"
_TIE_RESULT_TEXT = "⚖️ RESULT: It's a Tie!\n\n"


def _score_value(value) -> Optional[float]:
    """A score as a finite float, or None when it was not measured (None, NaN, not a number)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if v == v and v not in (float('inf'), float('-inf')) else None


def _score_text(value) -> str:
    """A score for display: one decimal, or 'not measured' (never a crash, never a made-up 0)."""
    v = _score_value(value)
    return "not measured" if v is None else f"{v:.1f}"


def _safe_after(widget, ms: int, func) -> None:
    """
    Schedule ``func`` on the Tk main loop from ANY thread.

    Worker threads must never touch widgets directly; they go through ``after``. But a
    worker can outlive its window (user closes the dialog mid-run), and ``after`` on a
    destroyed widget raises TclError / "main thread is not in main loop" inside the
    worker - including from its ``finally`` block, which then masks the real outcome.
    """
    try:
        widget.after(ms, func)
    except (tk.TclError, RuntimeError):
        pass


def _center_toplevel(win: tk.Toplevel, parent: Optional[tk.Misc] = None) -> None:
    """Center a toplevel window on screen (or relative to parent if provided)."""
    win.update_idletasks()
    width = max(1, win.winfo_width())
    height = max(1, win.winfo_height())
    if parent is not None and parent.winfo_exists():
        try:
            px = parent.winfo_rootx()
            py = parent.winfo_rooty()
            pw = parent.winfo_width()
            ph = parent.winfo_height()
            x = px + (pw - width) // 2
            y = py + (ph - height) // 2
        except Exception:
            x = (win.winfo_screenwidth() - width) // 2
            y = (win.winfo_screenheight() - height) // 2
    else:
        x = (win.winfo_screenwidth() - width) // 2
        y = (win.winfo_screenheight() - height) // 2
    win.geometry(f"{width}x{height}+{max(0, x)}+{max(0, y)}")


# ==================== CUSTOM WIDGETS ====================

class ModernButton(tk.Canvas):
    """Modern styled button with hover effects"""
    
    def __init__(self, parent, text, command=None, width=150, height=40, 
                 bg_color=None, fg_color=None, hover_color=None, 
                 font=(_FONT_FAMILY, 11, "bold"), corner_radius=8,
                 border_color=None, border_width=2, **kwargs):
        super().__init__(parent, width=width, height=height, 
                        highlightthickness=0, **kwargs)
        
        self.command = command
        self.text = text
        self.width = width
        self.height = height
        self.corner_radius = corner_radius
        self.font = font
        
        self.bg_color = bg_color or "#007acc"
        self.fg_color = fg_color or "#ffffff"
        self.hover_color = hover_color or "#1e90ff"
        self.current_bg = self.bg_color
        self.enabled = True
        self.border_color = border_color
        self.border_width = max(0, int(border_width))
        
        self.draw()
        
        self.bind("<Enter>", self.on_enter)
        self.bind("<Leave>", self.on_leave)
        self.bind("<Button-1>", self.on_click)
    
    def draw(self):
        """Draw the button"""
        self.delete("all")
        
        # Draw rounded rectangle
        inset = max(1, self.border_width)
        outline = self.border_color or ""
        self.create_rounded_rect(
            inset, inset, self.width - inset, self.height - inset,
            self.corner_radius,
            fill=self.current_bg,
            outline=outline,
            width=self.border_width if outline else 0
        )
        
        # Draw text
        self.create_text(self.width/2, self.height/2, text=self.text,
                        fill=self.fg_color, font=self.font)
    
    def create_rounded_rect(self, x1, y1, x2, y2, radius, **kwargs):
        """Draw a rounded rectangle"""
        points = [
            x1+radius, y1,
            x2-radius, y1,
            x2, y1,
            x2, y1+radius,
            x2, y2-radius,
            x2, y2,
            x2-radius, y2,
            x1+radius, y2,
            x1, y2,
            x1, y2-radius,
            x1, y1+radius,
            x1, y1,
        ]
        return self.create_polygon(points, smooth=True, **kwargs)
    
    def on_enter(self, event):
        if self.enabled:
            self.current_bg = self.hover_color
            self.draw()
    
    def on_leave(self, event):
        if self.enabled:
            self.current_bg = self.bg_color
            self.draw()
    
    def on_click(self, event):
        if self.enabled and self.command:
            self.command()
    
    def set_enabled(self, enabled: bool):
        """Enable or disable button"""
        self.enabled = enabled
        if not enabled:
            self.current_bg = "#666666"
        else:
            self.current_bg = self.bg_color
        self.draw()
    
    def update_colors(self, bg_color, fg_color, hover_color):
        """Update button colors"""
        self.bg_color = bg_color
        self.fg_color = fg_color
        self.hover_color = hover_color
        self.current_bg = bg_color
        self.draw()


class LiveProgressBar(tk.Canvas):
    """Animated progress bar with percentage and stage display"""
    
    def __init__(self, parent, width=600, height=30, **kwargs):
        super().__init__(parent, width=width, height=height, 
                        highlightthickness=0, **kwargs)
        
        self.width = width
        self.height = height
        self.progress = 0
        self.stage = ""
        self.animation_id = None
        self.target_progress = 0
        
        self.bg_color = "#3c3c3c"
        self.fg_color = "#007acc"
        self.text_color = "#ffffff"
        
        self.draw()
    
    def draw(self):
        """Draw the progress bar"""
        self.delete("all")
        
        # Background
        self.create_rounded_rect(0, 0, self.width, self.height, 10, 
                                fill=self.bg_color, outline="")
        
        # Progress fill
        if self.progress > 0:
            fill_width = max(20, (self.progress / 100) * self.width)
            self.create_rounded_rect(0, 0, fill_width, self.height, 10,
                                    fill=self.fg_color, outline="")
        
        # Text - larger and bolder
        text = f"{self.progress:.0f}%"
        if self.stage:
            text = f"{self.stage} — {self.progress:.0f}%"
        self.create_text(self.width/2, self.height/2, text=text,
                        fill=self.text_color, font=(_FONT_FAMILY, 12, "bold"))
    
    def create_rounded_rect(self, x1, y1, x2, y2, radius, **kwargs):
        points = [x1+radius, y1, x2-radius, y1, x2, y1, x2, y1+radius,
                  x2, y2-radius, x2, y2, x2-radius, y2, x1+radius, y2,
                  x1, y2, x1, y2-radius, x1, y1+radius, x1, y1]
        return self.create_polygon(points, smooth=True, **kwargs)
    
    def set_progress(self, value: float, stage: str = ""):
        """Set progress value with animation"""
        self.target_progress = min(100, max(0, value))
        self.stage = stage
        self._animate()
    
    def _animate(self):
        """Animate progress bar"""
        if self.animation_id:
            self.after_cancel(self.animation_id)
        
        diff = self.target_progress - self.progress
        if abs(diff) > 0.5:
            self.progress += diff * 0.2
            self.draw()
            self.animation_id = self.after(16, self._animate)
        else:
            self.progress = self.target_progress
            self.draw()
    
    def reset(self):
        """Reset progress bar"""
        self.progress = 0
        self.target_progress = 0
        self.stage = ""
        self.draw()
    
    def update_colors(self, bg_color, fg_color, text_color):
        """Update colors"""
        self.bg_color = bg_color
        self.fg_color = fg_color
        self.text_color = text_color
        self.draw()


# ==================== VMAF COMPARISON DIALOG ====================

class VMAFComparisonDialog(tk.Toplevel):
    """
    Dialog for VMAF comparison - compare multiple videos against a reference.
    
    Uses Netflix's VMAF (Video Multimethod Assessment Fusion) metric which is
    the industry standard for perceptual video quality assessment.
    
    Requires ffmpeg with libvmaf support.
    """
    
    def __init__(self, parent, theme, config, num_samples: int = 30):
        super().__init__(parent)
        
        self.theme = theme
        self.config = config
        self.num_samples = num_samples
        self.reference_path = tk.StringVar()
        self.comparison_videos = []  # List of video paths
        self.results = []  # Store VMAF results
        self.is_running = False
        self.stop_event = threading.Event()
        self.vmaf_available = False
        
        self.title("📊 VMAF Video Quality Comparison")
        self.geometry("950x800")
        self.minsize(850, 700)
        
        # Make modal
        self.transient(parent)
        self.grab_set()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._check_vmaf()
        self._create_widgets()
        self._apply_theme()
        self.after(0, lambda: _center_toplevel(self, parent))
    
    def _check_vmaf(self):
        """Check if VMAF is available"""
        try:
            from vmaf_calculator import VMAFCalculator
            calc = VMAFCalculator()
            self.vmaf_available = calc.check_vmaf_available()
        except Exception:
            self.vmaf_available = False
    
    def _create_widgets(self):
        """Create VMAF comparison widgets"""
        # Main container with scrollable content
        main_frame = tk.Frame(self, padx=20, pady=15)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Content frame (scrollable area)
        content_frame = tk.Frame(main_frame)
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # Title
        title = tk.Label(
            content_frame,
            text="📊 VMAF Video Quality Comparison",
            font=(_FONT_FAMILY, 16, "bold")
        )
        title.pack(pady=(0, 8))
        
        # VMAF Status
        status_color = "#00c853" if self.vmaf_available else "#ff5252"
        status_text = "✅ VMAF Ready" if self.vmaf_available else "❌ VMAF Not Available (install ffmpeg with libvmaf)"
        
        self.vmaf_status = tk.Label(
            content_frame,
            text=status_text,
            font=(_FONT_FAMILY, 10, "bold"),
            fg=status_color
        )
        self.vmaf_status.pack(pady=(0, 5))
        
        # Description
        desc = tk.Label(
            content_frame,
            text="Compare encodes against reference using VMAF (0-100, higher=better, 95+=lossless).",
            font=(_FONT_FAMILY, 10),
            justify=tk.CENTER
        )
        desc.pack(pady=(0, 10))
        
        # Reference video section
        ref_frame = tk.LabelFrame(content_frame, text=" 📌 Reference Video (Original/Source) ", 
                                   font=(_FONT_FAMILY, 11, "bold"), padx=10, pady=8)
        ref_frame.pack(fill=tk.X, pady=5)
        
        ref_row = tk.Frame(ref_frame)
        ref_row.pack(fill=tk.X)
        
        self.ref_entry = tk.Entry(ref_row, textvariable=self.reference_path, font=(_FONT_FAMILY, 11))
        self.ref_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        
        ref_browse = tk.Button(ref_row, text="📂 Browse", command=self._browse_reference, 
                               font=(_FONT_FAMILY, 10), padx=15)
        ref_browse.pack(side=tk.LEFT)
        
        ref_hint = tk.Label(ref_frame, text="💡 Select highest quality source (original, remux, or lossless)", 
                           font=(_FONT_FAMILY, 9, "italic"))
        ref_hint.pack(anchor=tk.W, pady=(3, 0))
        
        # Distorted/Encoded videos section
        comp_frame = tk.LabelFrame(content_frame, text=" 🎬 Encoded Videos (to measure quality) ", 
                                    font=(_FONT_FAMILY, 11, "bold"), padx=10, pady=8)
        comp_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        # Buttons row
        btn_row = tk.Frame(comp_frame)
        btn_row.pack(fill=tk.X, pady=(0, 10))
        
        add_btn = tk.Button(btn_row, text="➕ Add Videos", command=self._add_videos,
                           font=(_FONT_FAMILY, 10), padx=15)
        add_btn.pack(side=tk.LEFT, padx=5)
        
        remove_btn = tk.Button(btn_row, text="➖ Remove Selected", command=self._remove_selected,
                              font=(_FONT_FAMILY, 10), padx=15)
        remove_btn.pack(side=tk.LEFT, padx=5)
        
        clear_btn = tk.Button(btn_row, text="🗑️ Clear All", command=self._clear_all,
                             font=(_FONT_FAMILY, 10), padx=15)
        clear_btn.pack(side=tk.LEFT, padx=5)
        
        # Video count
        self.count_label = tk.Label(btn_row, text="0 videos", font=(_FONT_FAMILY, 10))
        self.count_label.pack(side=tk.RIGHT, padx=10)
        
        # Video list with scrollbar
        list_frame = tk.Frame(comp_frame)
        list_frame.pack(fill=tk.BOTH, expand=True)
        
        scrollbar = tk.Scrollbar(list_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.video_listbox = tk.Listbox(
            list_frame, 
            font=("Consolas", 10),
            selectmode=tk.EXTENDED,
            yscrollcommand=scrollbar.set,
            height=6
        )
        self.video_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.video_listbox.yview)
        
        # Options frame
        options_frame = tk.LabelFrame(content_frame, text=" ⚙️ Options ", 
                                       font=(_FONT_FAMILY, 10, "bold"), padx=10, pady=5)
        options_frame.pack(fill=tk.X, pady=5)
        
        # Subsample option
        subsample_row = tk.Frame(options_frame)
        subsample_row.pack(fill=tk.X)
        
        tk.Label(subsample_row, text="Frame Sampling:", font=(_FONT_FAMILY, 10)).pack(side=tk.LEFT)
        
        self.subsample_var = tk.IntVar(value=4)
        subsample_options = [
            ("Every frame (slow)", 1),
            ("Every 2nd frame", 2),
            ("Every 4th frame (recommended)", 4),
            ("Every 8th frame (fast)", 8),
        ]
        for text, val in subsample_options:
            tk.Radiobutton(subsample_row, text=text, variable=self.subsample_var, value=val,
                          font=(_FONT_FAMILY, 9)).pack(side=tk.LEFT, padx=10)
        
        # Status and progress
        status_frame = tk.Frame(content_frame)
        status_frame.pack(fill=tk.X, pady=5)
        
        self.status_label = tk.Label(status_frame, text="Ready", font=(_FONT_FAMILY, 10))
        self.status_label.pack()
        
        self.progress_var = tk.DoubleVar(value=0)
        self.progress_bar = ttk.Progressbar(
            status_frame, 
            variable=self.progress_var,
            maximum=100,
            length=400
        )
        self.progress_bar.pack(pady=5)
        
        self.detail_label = tk.Label(status_frame, text="", font=(_FONT_FAMILY, 9))
        self.detail_label.pack()
        
        # Action buttons - ALWAYS visible at bottom
        action_frame = tk.Frame(main_frame)
        action_frame.pack(fill=tk.X, pady=(10, 5), side=tk.BOTTOM)
        
        self.start_btn = tk.Button(
            action_frame,
            text="▶ Calculate VMAF",
            command=self._start_vmaf,
            font=(_FONT_FAMILY, 11, "bold"),
            bg="#00c853",
            fg="white",
            padx=25,
            pady=8,
            state=tk.NORMAL if self.vmaf_available else tk.DISABLED
        )
        self.start_btn.pack(side=tk.LEFT, padx=10)
        
        self.stop_btn = tk.Button(
            action_frame,
            text=_STOP_TEXT,
            command=self._stop_vmaf,
            font=(_FONT_FAMILY, 11, "bold"),
            bg="#ff5252",
            fg="white",
            padx=15,
            pady=8,
            state=tk.DISABLED
        )
        self.stop_btn.pack(side=tk.LEFT, padx=10)
        
        close_btn = tk.Button(
            action_frame,
            text="✖ Close",
            command=self._on_close,
            font=(_FONT_FAMILY, 11),
            padx=15,
            pady=8
        )
        close_btn.pack(side=tk.RIGHT, padx=10)
        
        # Results frame (hidden initially) - goes in content_frame
        self.results_frame = tk.LabelFrame(
            content_frame, 
            text=" 📊 VMAF Results ", 
            font=(_FONT_FAMILY, 11, "bold"),
            padx=10, 
            pady=8
        )
        
        self.results_text = scrolledtext.ScrolledText(
            self.results_frame,
            font=("Consolas", 10),
            height=8,
            wrap=tk.WORD
        )
        self.results_text.pack(fill=tk.BOTH, expand=True)
    
    def _apply_theme(self):
        """Apply current theme colors"""
        t = self.theme.current_theme
        self.configure(bg=t['bg'])
        for widget in self.winfo_children():
            self._apply_theme_to_widget(widget, t)
    
    def _apply_theme_to_widget(self, widget, t):
        """Recursively apply theme to widget"""
        try:
            if isinstance(widget, (tk.Frame, tk.LabelFrame)):
                widget.configure(bg=t['bg'])
            elif isinstance(widget, tk.Label):
                # Preserve VMAF status color
                if widget != self.vmaf_status:
                    widget.configure(bg=t['bg'], fg=t['fg'])
                else:
                    widget.configure(bg=t['bg'])
            elif isinstance(widget, tk.Entry):
                widget.configure(bg=t['input_bg'], fg=t['input_fg'])
            elif isinstance(widget, tk.Listbox):
                widget.configure(bg=t['input_bg'], fg=t['input_fg'])
            elif isinstance(widget, tk.Radiobutton):
                widget.configure(bg=t['bg'], fg=t['fg'], selectcolor=t['bg'])
        except tk.TclError:
            pass
        
        for child in widget.winfo_children():
            self._apply_theme_to_widget(child, t)
    
    def _browse_reference(self):
        """Browse for reference video"""
        path = filedialog.askopenfilename(
            title="Select Reference Video (Original/Source)",
            filetypes=[
                (_VIDEO_FILES_LABEL, "*.mp4 *.mkv *.avi *.mov *.webm *.m4v *.ts *.mxf"),
                (_ALL_FILES_LABEL, "*.*")
            ]
        )
        if path:
            self.reference_path.set(path)
    
    def _add_videos(self):
        """Add encoded videos to compare"""
        paths = filedialog.askopenfilenames(
            title="Select Encoded Videos to Measure",
            filetypes=[
                (_VIDEO_FILES_LABEL, "*.mp4 *.mkv *.avi *.mov *.webm *.m4v"),
                (_ALL_FILES_LABEL, "*.*")
            ]
        )
        for path in paths:
            if path not in self.comparison_videos:
                self.comparison_videos.append(path)
                self.video_listbox.insert(tk.END, Path(path).name)
        self._update_count()
    
    def _remove_selected(self):
        """Remove selected videos from list"""
        selected = list(self.video_listbox.curselection())
        selected.reverse()
        for idx in selected:
            self.video_listbox.delete(idx)
            del self.comparison_videos[idx]
        self._update_count()
    
    def _clear_all(self):
        """Clear all comparison videos"""
        self.video_listbox.delete(0, tk.END)
        self.comparison_videos.clear()
        self._update_count()
    
    def _update_count(self):
        """Update video count label"""
        n = len(self.comparison_videos)
        self.count_label.config(text=f"{n} video{'s' if n != 1 else ''}")
    
    def _start_vmaf(self):
        """Start VMAF calculation"""
        if not self.reference_path.get():
            messagebox.showerror("Error", "Please select a reference video.")
            return
        
        if not self.comparison_videos:
            messagebox.showerror("Error", "Please add at least one video to compare.")
            return
        
        if not self.vmaf_available:
            messagebox.showerror("Error", "VMAF is not available. Please install ffmpeg with libvmaf support.")
            return
        
        self.is_running = True
        self.stop_event.clear()
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.results.clear()
        
        # Show results frame
        self.results_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(tk.END, "🚀 Starting VMAF calculation...\n")
        self.results_text.insert(tk.END, f"📌 Reference: {Path(self.reference_path.get()).name}\n")
        self.results_text.insert(tk.END, f"📊 Sampling: Every {self.subsample_var.get()} frame(s)\n\n")
        
        # Run in thread. Tk variables are read HERE, on the main thread, and handed to the
        # worker as plain values - Tk variable access from a worker thread is not safe.
        thread = threading.Thread(
            target=self._run_vmaf_calculations,
            args=(Path(self.reference_path.get()), int(self.subsample_var.get()),
                  list(self.comparison_videos)),
        )
        thread.daemon = True
        thread.start()

    def _stop_vmaf(self):
        """Stop VMAF calculation"""
        self.stop_event.set()
        self.status_label.config(text="Stopping...")

    def _on_close(self):
        """Close the dialog; also tell a running worker to stop after its current video."""
        self.stop_event.set()
        self.destroy()

    def _run_vmaf_calculations(self, ref_path=None, subsample=None, videos=None):
        """Run VMAF calculations (in background thread)"""
        try:
            from vmaf_calculator import VMAFCalculator

            calc = VMAFCalculator()
            # Fallbacks keep direct callers (and older tests) working; the GUI passes
            # main-thread snapshots so no Tk variable is touched from this thread.
            if videos is None:
                videos = list(self.comparison_videos)
            if ref_path is None:
                ref_path = Path(self.reference_path.get())
            if subsample is None:
                subsample = self.subsample_var.get()
            total = len(videos)

            for i, video_path in enumerate(videos):
                if self.stop_event.is_set():
                    self._update_ui(f"Stopped at video {i+1}/{total}")
                    break
                
                video_name = Path(video_path).name
                self._update_ui(
                    f"Calculating VMAF {i+1}/{total}: {video_name}",
                    progress=(i / total) * 100
                )
                
                try:
                    self._append_result(f"⏳ Processing: {video_name}...\n")
                    
                    # Use fast sampled VMAF (5 samples of 60s each = ~5 min of video)
                    # Much faster than full video analysis
                    result = calc.calculate_vmaf_fast(
                        distorted_video=Path(video_path),
                        reference_video=ref_path,
                        sample_duration=60,  # 60 seconds per sample
                        num_samples=5,  # 5 samples from different parts
                        subsample=subsample
                    )
                    
                    if result:
                        # Store result
                        self.results.append({
                            'video': video_name,
                            'path': video_path,
                            'vmaf_mean': result['mean'],
                            'vmaf_min': result['min'],
                            'vmaf_max': result['max'],
                            'vmaf_harmonic': result.get('harmonic_mean', result['mean']),
                            'interpretation': result['interpretation'],
                            'frame_count': result['frame_count'],
                            'method': result.get('method', 'full')
                        })
                        
                        # Update results text
                        method_note = " (sampled)" if result.get('method') == 'sampled' else ""
                        self._append_result(
                            f"✅ {video_name}\n"
                            f"   VMAF Score: {result['mean']:.2f} ({result['interpretation']}){method_note}\n"
                            f"   Range: {result['min']:.1f} - {result['max']:.1f}\n"
                            f"   Frames analyzed: {result['frame_count']}\n\n"
                        )
                    else:
                        self._append_result(f"❌ {video_name}: VMAF calculation failed\n\n")
                        self.results.append({
                            'video': video_name,
                            'error': 'VMAF calculation failed'
                        })
                    
                except Exception as e:
                    self._append_result(f"❌ {video_name}: Error - {str(e)}\n\n")
                    self.results.append({
                        'video': video_name,
                        'error': str(e)
                    })
            
            # Generate summary
            self._generate_vmaf_summary()
            
        except Exception as e:
            self._update_ui(f"Error: {str(e)}")
            self._append_result(f"\n❌ Fatal error: {str(e)}\n")
        finally:
            self.is_running = False
            _safe_after(self, 0, lambda: self.start_btn.config(state=tk.NORMAL))
            _safe_after(self, 0, lambda: self.stop_btn.config(state=tk.DISABLED))

    def _update_ui(self, status: str, progress: float = None, detail: str = ""):
        """Update UI from background thread"""
        def update():
            self.status_label.config(text=status)
            if progress is not None:
                self.progress_var.set(progress)
            if detail:
                self.detail_label.config(text=detail)
        _safe_after(self, 0, update)

    def _append_result(self, text: str):
        """Append text to results"""
        def append():
            self.results_text.insert(tk.END, text)
            self.results_text.see(tk.END)
        _safe_after(self, 0, append)
    
    def _generate_vmaf_summary(self):
        """Generate and display VMAF summary with rankings"""
        if not self.results:
            return
        
        summary = "\n" + "=" * 60 + "\n"
        summary += "🏆 VMAF QUALITY RANKING\n"
        summary += "=" * 60 + "\n\n"
        
        # Filter valid results
        valid_results = [r for r in self.results if 'error' not in r]
        errors = len(self.results) - len(valid_results)
        
        if valid_results:
            # Sort by VMAF score (highest first)
            sorted_results = sorted(valid_results, key=lambda x: x['vmaf_mean'], reverse=True)
            
            summary += "RANK | VMAF SCORE | QUALITY          | VIDEO\n"
            summary += "-" * 60 + "\n"
            
            _MEDALS = {1: "🥇", 2: "🥈", 3: "🥉"}
            for rank, r in enumerate(sorted_results, 1):
                medal = _MEDALS.get(rank, f"{rank}.")
                score = r['vmaf_mean']
                interp = r['interpretation'][:16]
                name = r['video'][:25]
                summary += f" {medal}  |   {score:5.2f}   | {interp:<16} | {name}\n"
            
            summary += "\n" + "-" * 60 + "\n"
            
            # Best encode recommendation
            best = sorted_results[0]
            summary += f"\n🏆 BEST QUALITY: {best['video']}\n"
            summary += f"   VMAF Score: {best['vmaf_mean']:.2f}\n"
            summary += f"   Quality: {best['interpretation']}\n"
            
            # Quality interpretation guide
            summary += "\n📖 VMAF SCORE GUIDE:\n"
            summary += "   95+ = Excellent (visually lossless)\n"
            summary += "   80-95 = Good (minor differences)\n"
            summary += "   60-80 = Fair (noticeable differences)\n"
            summary += "   40-60 = Poor (significant quality loss)\n"
            summary += "   <40 = Very Poor (severe quality loss)\n"
        
        if errors > 0:
            summary += f"\n⚠️ {errors} video(s) failed to process\n"
        
        self._append_result(summary)
        self._update_ui("VMAF calculation complete!", progress=100)


# ==================== ROUND-ROBIN COMPARISON DIALOG ====================

class RoundRobinComparisonDialog(tk.Toplevel):
    """
    Dialog for round-robin comparison - compare every video against every other.
    
    For N videos, performs N*(N-1)/2 comparisons:
    - 3 videos: A vs B, A vs C, B vs C (3 comparisons)
    - 4 videos: 6 comparisons
    - 5 videos: 10 comparisons
    
    Tracks wins/losses/ties for each video and determines the overall best.
    """

    CACHE_SCHEMA_VERSION = "rr_v6_timewarp_significance_hdrmode"
    
    def __init__(self, parent, theme, config, num_samples: int = 30):
        super().__init__(parent)
        
        self.theme = theme
        self.config = config
        self.num_samples = num_samples
        self.videos = []  # List of video paths
        self.results = []  # Store comparison results
        self.video_stats = {}  # Track wins/losses/ties per video
        self.is_running = False
        self.stop_event = threading.Event()
        self.pair_cache = get_pair_cache()
        self.session_manager = get_session_manager()
        self.current_session_key = ""
        self.run_seed = 0
        self.cache_hits = 0
        self.failed_pairs = 0
        self.start_ts = 0.0
        self._pair_lookup = {}
        self._video_ids = []
        self._video_names = {}
        
        self.title("🏆 Round-Robin Video Comparison")
        self.geometry("1000x800")
        self.minsize(900, 700)
        
        # Make modal
        self.transient(parent)
        self.grab_set()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._create_widgets()
        self._apply_theme()
        self.after(0, lambda: _center_toplevel(self, parent))

    def _create_widgets(self):
        """Create round-robin comparison widgets"""
        # Main container
        main_frame = tk.Frame(self, padx=20, pady=20)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Title
        title = tk.Label(
            main_frame,
            text="🏆 Round-Robin Video Comparison",
            font=(_FONT_FAMILY, 18, "bold")
        )
        title.pack(pady=(0, 10))
        
        # Description
        desc = tk.Label(
            main_frame,
            text="Compare every video against every other video.\n"
                 "Add 2 or more videos - each will be compared to all others.\n"
                 "The system will determine the overall best video based on wins.",
            font=(_FONT_FAMILY, 11),
            justify=tk.CENTER
        )
        desc.pack(pady=(0, 15))
        
        # Videos section
        videos_frame = tk.LabelFrame(main_frame, text=" 🎬 Videos to Compare ", 
                                      font=(_FONT_FAMILY, 12, "bold"), padx=15, pady=10)
        videos_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Buttons row
        btn_row = tk.Frame(videos_frame)
        btn_row.pack(fill=tk.X, pady=(0, 10))
        
        add_btn = tk.Button(btn_row, text="➕ Add Videos", command=self._add_videos,
                           font=(_FONT_FAMILY, 10), padx=15)
        add_btn.pack(side=tk.LEFT, padx=5)
        
        remove_btn = tk.Button(btn_row, text="➖ Remove Selected", command=self._remove_selected,
                              font=(_FONT_FAMILY, 10), padx=15)
        remove_btn.pack(side=tk.LEFT, padx=5)
        
        clear_btn = tk.Button(btn_row, text="🗑️ Clear All", command=self._clear_all,
                             font=(_FONT_FAMILY, 10), padx=15)
        clear_btn.pack(side=tk.LEFT, padx=5)
        
        # Video count label
        self.count_label = tk.Label(btn_row, text="0 videos | 0 comparisons", 
                                    font=(_FONT_FAMILY, 10, "italic"))
        self.count_label.pack(side=tk.RIGHT, padx=10)
        
        # Video list with scrollbar
        list_frame = tk.Frame(videos_frame)
        list_frame.pack(fill=tk.BOTH, expand=True)
        
        scrollbar = tk.Scrollbar(list_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.video_listbox = tk.Listbox(
            list_frame, 
            font=("Consolas", 10),
            selectmode=tk.EXTENDED,
            yscrollcommand=scrollbar.set,
            height=8
        )
        self.video_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.video_listbox.yview)
        
        # Status and progress
        status_frame = tk.Frame(main_frame)
        status_frame.pack(fill=tk.X, pady=10)
        
        self.status_label = tk.Label(status_frame, text="Ready - Add at least 2 videos", 
                                     font=(_FONT_FAMILY, 11))
        self.status_label.pack()
        
        self.progress_var = tk.DoubleVar(value=0)
        self.progress_bar = ttk.Progressbar(
            status_frame, 
            variable=self.progress_var,
            maximum=100,
            length=500
        )
        self.progress_bar.pack(pady=10)
        
        self.detail_label = tk.Label(status_frame, text="", font=(_FONT_FAMILY, 10))
        self.detail_label.pack()
        
        # Action buttons
        action_frame = tk.Frame(main_frame)
        action_frame.pack(fill=tk.X, pady=10)

        self.preflight_btn = tk.Button(
            action_frame,
            text="🩺 Preflight",
            command=lambda: self._run_preflight(show_success=True),
            font=(_FONT_FAMILY, 11, "bold"),
            padx=16,
            pady=10
        )
        self.preflight_btn.pack(side=tk.LEFT, padx=10)
        
        self.start_btn = tk.Button(
            action_frame,
            text="▶ Start Round-Robin",
            command=self._start_roundrobin,
            font=(_FONT_FAMILY, 12, "bold"),
            bg="#00c853",
            fg="white",
            padx=30,
            pady=10
        )
        self.start_btn.pack(side=tk.LEFT, padx=10)
        
        self.stop_btn = tk.Button(
            action_frame,
            text=_STOP_TEXT,
            command=self._stop_roundrobin,
            font=(_FONT_FAMILY, 12, "bold"),
            bg="#ff5252",
            fg="white",
            padx=20,
            pady=10,
            state=tk.DISABLED
        )
        self.stop_btn.pack(side=tk.LEFT, padx=10)
        
        close_btn = tk.Button(
            action_frame,
            text="✖ Close",
            command=self._on_close,
            font=(_FONT_FAMILY, 12),
            padx=20,
            pady=10
        )
        close_btn.pack(side=tk.RIGHT, padx=10)
        
        # Results frame (hidden initially)
        self.results_frame = tk.LabelFrame(
            main_frame, 
            text=" 📊 Round-Robin Results ", 
            font=(_FONT_FAMILY, 12, "bold"),
            padx=15, 
            pady=10
        )
        
        self.results_text = scrolledtext.ScrolledText(
            self.results_frame,
            font=("Consolas", 10),
            height=12,
            wrap=tk.WORD
        )
        self.results_text.pack(fill=tk.BOTH, expand=True)
    
    def _apply_theme(self):
        """Apply current theme colors"""
        t = self.theme.current_theme
        self.configure(bg=t['bg'])
        for widget in self.winfo_children():
            self._apply_theme_to_widget(widget, t)
    
    def _apply_theme_to_widget(self, widget, t):
        """Recursively apply theme to widget"""
        try:
            if isinstance(widget, (tk.Frame, tk.LabelFrame)):
                widget.configure(bg=t['bg'])
            elif isinstance(widget, tk.Label):
                widget.configure(bg=t['bg'], fg=t['fg'])
            elif isinstance(widget, tk.Entry):
                widget.configure(bg=t['input_bg'], fg=t['input_fg'])
            elif isinstance(widget, tk.Listbox):
                widget.configure(bg=t['input_bg'], fg=t['input_fg'])
        except tk.TclError:
            pass
        
        for child in widget.winfo_children():
            self._apply_theme_to_widget(child, t)
    
    def _add_videos(self):
        """Add videos to compare"""
        paths = filedialog.askopenfilenames(
            title="Select Videos for Round-Robin Comparison",
            filetypes=[
                (_VIDEO_FILES_LABEL, "*.mp4 *.mkv *.avi *.mov *.webm *.m4v"),
                (_ALL_FILES_LABEL, "*.*")
            ]
        )
        for path in paths:
            if path not in self.videos:
                self.videos.append(path)
                self.video_listbox.insert(tk.END, Path(path).name)
        self._update_count()
    
    def _remove_selected(self):
        """Remove selected videos from list"""
        selected = list(self.video_listbox.curselection())
        selected.reverse()
        for idx in selected:
            self.video_listbox.delete(idx)
            del self.videos[idx]
        self._update_count()
    
    def _clear_all(self):
        """Clear all videos"""
        self.video_listbox.delete(0, tk.END)
        self.videos.clear()
        self._update_count()
    
    def _update_count(self):
        """Update video and comparison count"""
        n = len(self.videos)
        comparisons = n * (n - 1) // 2 if n >= 2 else 0
        self.count_label.config(text=f"{n} videos | {comparisons} comparisons")
        
        if n < 2:
            self.status_label.config(text="Add at least 2 videos to start")
        else:
            self.status_label.config(text=f"Ready - {comparisons} comparisons will be performed")

    def _run_preflight(self, show_success: bool = False) -> bool:
        """Run environment preflight checks."""
        report = run_preflight(self.config)
        if report.errors:
            msg = "Preflight failed:\n\n" + "\n".join(f"• {e}" for e in report.errors[:8])
            if report.warnings:
                msg += "\n\nWarnings:\n" + "\n".join(f"• {w}" for w in report.warnings[:5])
            messagebox.showerror("Preflight Failed", msg)
            return False
        if report.warnings:
            msg = "Preflight warnings:\n\n" + "\n".join(f"• {w}" for w in report.warnings[:8])
            messagebox.showwarning("Preflight Warnings", msg)
        elif show_success:
            messagebox.showinfo("Preflight", "All checks passed.")
        return True

    def _run_fingerprint(self) -> str:
        """Config fingerprint + a digest of the input files' size/mtime (resume/cache identity)."""
        return f"{config_fingerprint(self.config)}.{files_signature(self.videos)}"

    def _prepare_video_identity(self) -> None:
        """Prepare stable ids and display names for selected videos."""
        self._video_ids = [canonical_video_id(v) for v in self.videos]
        self._video_names = {vid: Path(src).name for vid, src in zip(self._video_ids, self.videos)}

    def _init_video_stats(self) -> None:
        """Initialize aggregate stats for each selected video."""
        self.video_stats.clear()
        for vid in self._video_ids:
            self.video_stats[vid] = {
                'name': self._video_names[vid],
                'wins': 0,
                'losses': 0,
                'ties': 0,
                'equivalences': 0,
                'decisive_wins': 0,
                'points': 0.0,
                'total_confidence': 0.0,
                'avg_score': 0.0,
                'scores': []
            }

    def _apply_result_to_stats(self, row: Dict[str, Any]) -> None:
        """Apply one pair result row into aggregate stats."""
        if 'video1_id' not in row or 'video2_id' not in row:
            return
        v1 = row['video1_id']
        v2 = row['video2_id']
        winner = row.get('winner', 'tie')
        classification = row.get('classification', 'tie')
        # Keep cached/resumed rows consistent with current round-robin semantics.
        if winner != 'tie' and classification in ('tie', 'equivalence'):
            classification = 'soft_preference'
            row['classification'] = classification
        conf = float(row.get('confidence', 0.0))
        # A score that was not measured (None) is left out of the averages, never counted as 0.
        for vid, key in ((v1, 'v1_score'), (v2, 'v2_score')):
            score = _score_value(row.get(key))
            if score is not None:
                self.video_stats[vid]['scores'].append(score)

        tie_like = (winner == 'tie') or (classification == 'equivalence')
        if tie_like:
            self.video_stats[v1]['ties'] += 1
            self.video_stats[v2]['ties'] += 1
            if classification == 'equivalence':
                self.video_stats[v1]['equivalences'] += 1
                self.video_stats[v2]['equivalences'] += 1
            self.video_stats[v1]['points'] += 0.5
            self.video_stats[v2]['points'] += 0.5
            return

        if winner == 'video1':
            self.video_stats[v1]['wins'] += 1
            self.video_stats[v2]['losses'] += 1
            self.video_stats[v1]['points'] += 1.0
            self.video_stats[v1]['total_confidence'] += conf
            if classification == 'hard_win':
                self.video_stats[v1]['decisive_wins'] += 1
        elif winner == 'video2':
            self.video_stats[v2]['wins'] += 1
            self.video_stats[v1]['losses'] += 1
            self.video_stats[v2]['points'] += 1.0
            self.video_stats[v2]['total_confidence'] += conf
            if classification == 'hard_win':
                self.video_stats[v2]['decisive_wins'] += 1

    @staticmethod
    def _normalize_roundrobin_classification(result: Any, winner: str) -> str:
        """Normalize result classification so it is consistent with final winner semantics."""
        classification = str(getattr(result, 'classification', 'tie') or 'tie')
        decision_stage = str(getattr(result, 'decision_stage', '') or '')

        if winner != 'tie' and decision_stage == 'hard_rules':
            return 'hard_win'
        if winner != 'tie' and decision_stage == 'tie_break':
            return 'soft_preference'

        if winner == 'tie':
            return 'equivalence' if classification == 'equivalence' else 'tie'
        # A non-tie winner cannot remain classified as tie/equivalence in round-robin summaries.
        if classification in ('tie', 'equivalence'):
            return 'soft_preference'
        return classification

    @staticmethod
    def _decision_words(row: Dict[str, Any]) -> str:
        """What decided the pair: the stage and its rule, or that nothing did (a tie has no decider)."""
        if row.get('winner') == 'tie':
            return "none, nothing decided between the files"
        rule = row.get('hard_rule_applied')
        return f"{row.get('decision_stage', 'unknown')}{' | Rule: ' + rule if rule else ''}"

    def _rebuild_from_results(self) -> None:
        """Recompute aggregate stats from current result rows."""
        self._init_video_stats()
        for row in self.results:
            if 'error' not in row:
                self._apply_result_to_stats(row)

    def _estimate_eta(self, completed_pairs: int, total_pairs: int) -> str:
        if completed_pairs <= 0:
            return "ETA: --"
        elapsed = max(0.0, time.time() - self.start_ts)
        avg = elapsed / completed_pairs
        remain = max(0, total_pairs - completed_pairs)
        eta_s = int(avg * remain)
        return f"ETA: {format_time(eta_s)}"
    
    def _start_roundrobin(self):
        """Start round-robin comparison"""
        if len(self.videos) < 2:
            messagebox.showerror("Error", "Please add at least 2 videos.")
            return

        if not self._run_preflight(show_success=False):
            return

        self._prepare_video_identity()
        cfg_fp = self._run_fingerprint()
        total_comparisons = len(self._video_ids) * (len(self._video_ids) - 1) // 2
        self.current_session_key = self.session_manager.make_session_key(self._video_ids, cfg_fp)
        self.run_seed = run_seed_from_inputs(self._video_ids, cfg_fp)

        existing = self.session_manager.get(self.current_session_key)
        resume = False
        if existing and not existing.completed and existing.pair_results:
            choice = messagebox.askyesnocancel(
                "Resume Previous Run",
                f"Found unfinished run with {len(existing.pair_results)}/{existing.total_pairs} completed pairs.\n\n"
                "Yes = Resume\nNo = Restart\nCancel = Abort"
            )
            if choice is None:
                return
            resume = bool(choice)
            if not resume:
                self.session_manager.clear(self.current_session_key)
                existing = None

        if existing is None:
            existing = self.session_manager.start(
                session_key=self.current_session_key,
                videos=self._video_ids,
                total_pairs=total_comparisons,
                cfg_fingerprint=cfg_fp,
                deterministic_seed=self.run_seed
            )

        self.is_running = True
        self.stop_event.clear()
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.cache_hits = 0
        self.failed_pairs = 0
        self.start_ts = time.time()

        # Show results frame
        self.results_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        self.results_text.delete(1.0, tk.END)

        if resume:
            # Pairs that FAILED last time are retried. They used to be carried over as
            # "done" (their pair_key counted as completed), so a resumed run could never
            # recover them and the final ranking silently lacked those matches.
            self.results = [dict(r) for r in existing.pair_results if 'error' not in r]
            existing.pair_results = [dict(r) for r in self.results]
            self._append_result(
                f"♻️ Resuming run: {len(self.results)}/{total_comparisons} pairs already completed\n\n"
            )
        else:
            self.results = []
            existing.pair_results = []

        self._rebuild_from_results()

        n = len(self.videos)
        self.results_text.insert(tk.END, "🚀 Starting round-robin comparison...\n")
        self.results_text.insert(tk.END, f"📊 {n} videos → {total_comparisons} comparisons\n")
        self.results_text.insert(tk.END, "🎯 Deterministic N-way mode: ON\n\n")

        # Run in thread
        thread = threading.Thread(target=self._run_roundrobin_comparisons, args=(len(self.results),))
        thread.daemon = True
        thread.start()
    
    def _stop_roundrobin(self):
        """Stop round-robin comparison"""
        self.stop_event.set()
        self.status_label.config(text="Stopping...")
    
    def _run_roundrobin_comparisons(self, already_done: int = 0):
        """Run all pair comparisons (in background thread)."""
        try:
            from enhanced_comparator import EnhancedVideoComparator
            from itertools import combinations

            id_to_src = {canonical_video_id(src): src for src in self.videos}
            cfg_fp = self._run_fingerprint()
            pairs = list(combinations(self._video_ids, 2))
            total = len(pairs)

            done_keys = {r.get('pair_key') for r in self.results if r.get('pair_key')}
            self._pair_lookup = {
                r['pair_key']: r for r in self.results
                if 'error' not in r and r.get('pair_key')
            }
            pairs = [(v1, v2) for (v1, v2) in pairs if canonical_pair_key(v1, v2) not in done_keys]
            done = already_done

            for pair_idx, (video1_id, video2_id) in enumerate(pairs):
                if self.stop_event.is_set():
                    self._update_ui(
                        f"Stopped at comparison {done}/{total}",
                        progress=(done / max(1, total)) * 100,
                        detail=f"Cache hits: {self.cache_hits} | Failed: {self.failed_pairs} | {self._estimate_eta(done, total)}"
                    )
                    break

                video1_path = id_to_src[video1_id]
                video2_path = id_to_src[video2_id]
                video1_name = self._video_names[video1_id]
                video2_name = self._video_names[video2_id]
                pair_key = canonical_pair_key(video1_id, video2_id)
                # Keyed on file size+mtime as well as path: re-encoding a file in place
                # must not be answered from a stale cached verdict.
                cache_key = pair_cache_key(self.CACHE_SCHEMA_VERSION, video1_path, video2_path, cfg_fp)

                detail = (
                    f"Done: {done}/{total} | Cache hits: {self.cache_hits} | "
                    f"Failed: {self.failed_pairs} | {self._estimate_eta(done, total)}"
                )
                self._update_ui(
                    f"Comparing {done+1}/{total}: {video1_name} vs {video2_name}",
                    progress=(done / max(1, total)) * 100,
                    detail=detail
                )

                row: Dict[str, Any]
                try:
                    cached = self.pair_cache.get(cache_key)
                    if cached is not None:
                        row = dict(cached)
                        row['from_cache'] = True
                        row['cache_key'] = cache_key
                        self.cache_hits += 1
                    else:
                        pair_start = time.time()
                        last_error: Optional[str] = None
                        row = {}

                        for attempt in (1, 2):
                            try:
                                def progress_cb(
                                    pct,
                                    msg,
                                    _done=done,
                                    _total=total,
                                    _v1=video1_name,
                                    _v2=video2_name
                                ):
                                    overall_pct = ((_done + pct / 100.0) / max(1, _total)) * 100
                                    detail_msg = (
                                        f"Done: {_done}/{_total} | Cache hits: {self.cache_hits} | "
                                        f"Failed: {self.failed_pairs} | {self._estimate_eta(_done, _total)}"
                                    )
                                    self._update_ui(f"{_v1} vs {_v2}: {msg}", progress=overall_pct, detail=detail_msg)

                                # Same verdict-affecting arguments as a single pairwise run
                                # (video_comparator.build_enhanced_comparator_kwargs). Round-
                                # robin used to hard-code require_alignment_for_hard_rules=False,
                                # force precision_mode and use its own seed/sampler margins, so
                                # a low-alignment pair could get a different verdict here.
                                comparator = EnhancedVideoComparator(
                                    video1_path,
                                    video2_path,
                                    **build_enhanced_comparator_kwargs(
                                        self.config, num_samples=self.num_samples),
                                    progress_callback=progress_cb,
                                    # Stop must abort the pair that is running, not just
                                    # prevent the next one from starting.
                                    cancel_event=self.stop_event,
                                )

                                result = comparator.compare()
                                winner_name = (
                                    video1_name if result.winner == 'video1'
                                    else video2_name if result.winner == 'video2'
                                    else "TIE"
                                )
                                row = {
                                    'pair_key': pair_key,
                                    'video1_id': video1_id,
                                    'video2_id': video2_id,
                                    'video1': video1_name,
                                    'video2': video2_name,
                                    'winner': result.winner,
                                    'winner_name': winner_name,
                                    'classification': self._normalize_roundrobin_classification(result, result.winner),
                                    'confidence': float(result.confidence),
                                    'analytical_confidence': float(getattr(result, 'analytical_confidence', float(result.confidence))),
                                    'v1_score': _score_value(result.video1_score),
                                    'v2_score': _score_value(result.video2_score),
                                    'decision_stage': getattr(result, 'decision_stage', ''),
                                    'hard_rule_applied': getattr(result, 'hard_rule_applied', ''),
                                    'decision_confidence_reason': getattr(result, 'decision_confidence_reason', ''),
                                    'alignment_confidence': float(getattr(result, 'alignment_confidence', 1.0)),
                                    'hdr_analysis_mode': getattr(result, 'hdr_analysis_mode', 'standard'),
                                    'audio1': (
                                        _audio_label(result.video1_metadata)
                                    ),
                                    'audio2': (
                                        _audio_label(result.video2_metadata)
                                    ),
                                    'from_cache': False,
                                    'cache_key': cache_key,
                                    'mode': 'GPU' if getattr(comparator, 'use_gpu', False) else 'CPU',
                                    'attempt': attempt,
                                    'duration_s': time.time() - pair_start,
                                }
                                break
                            except ComparisonCancelled:
                                raise  # user pressed Stop: never retry, never record as an error
                            except Exception as exc:
                                last_error = str(exc)
                                if attempt == 1:
                                    self._append_result(
                                        f"⚠️ {video1_name} vs {video2_name}: transient error, retrying once...\n"
                                    )
                                    continue
                                raise RuntimeError(last_error)

                        if 'error' not in row:
                            self.pair_cache.set(cache_key, row)

                    self.results.append(row)
                    self.session_manager.append_result(self.current_session_key, row)
                    if 'error' not in row:
                        self._apply_result_to_stats(row)
                        self._pair_lookup[pair_key] = row

                    self._append_result(
                        f"[{done+1}/{total}] {video1_name} vs {video2_name}\n"
                        f"   🏆 Winner: {row.get('winner_name', 'N/A')} "
                        f"({row.get('confidence', 0.0):.1f}% confidence)\n"
                        f"   📊 Scores: {video1_name}={_score_text(row.get('v1_score'))}, "
                        f"{video2_name}={_score_text(row.get('v2_score'))}\n"
                        f"   🧭 Classification: {row.get('classification', 'tie')}\n"
                        f"   🧠 Decision: {self._decision_words(row)}\n"
                        f"   🔊 Audio: {video1_name}={row.get('audio1', 'Unknown')} | "
                        f"{video2_name}={row.get('audio2', 'Unknown')}\n"
                        f"   ⚙️ Mode: {row.get('mode', 'CPU')} | Cache: {'hit' if row.get('from_cache') else 'miss'}\n\n"
                    )

                except ComparisonCancelled:
                    # Stop pressed mid-pair: drop the partial pair (it is neither a result
                    # nor a failure) and fall through to the normal "stopped" summary.
                    self._update_ui(
                        f"Stopped during comparison {done+1}/{total}",
                        progress=(done / max(1, total)) * 100,
                        detail=f"Cache hits: {self.cache_hits} | Failed: {self.failed_pairs}"
                    )
                    break
                except Exception as e:
                    self.failed_pairs += 1
                    self._append_result(f"❌ {video1_name} vs {video2_name}: Error - {str(e)}\n\n")
                    row = {
                        'pair_key': pair_key,
                        'video1_id': video1_id,
                        'video2_id': video2_id,
                        'video1': video1_name,
                        'video2': video2_name,
                        'winner': 'tie',
                        'classification': 'error',
                        'error': str(e)
                    }
                    self.results.append(row)
                    self.session_manager.append_result(self.current_session_key, row)

                done += 1

            # Generate final summary
            self._generate_roundrobin_summary()
            if done >= total and not self.stop_event.is_set():
                self.session_manager.mark_completed(self.current_session_key)

        except Exception as e:
            self._update_ui(f"Error: {str(e)}")
        finally:
            self.is_running = False
            _safe_after(self, 0, lambda: self.start_btn.config(state=tk.NORMAL))
            _safe_after(self, 0, lambda: self.stop_btn.config(state=tk.DISABLED))

    def _update_ui(self, status: str, progress: float = None, detail: str = None):
        """Update UI from background thread"""
        def update():
            self.status_label.config(text=status)
            if progress is not None:
                self.progress_var.set(progress)
            if detail is not None:
                self.detail_label.config(text=detail)
        _safe_after(self, 0, update)

    def _append_result(self, text: str):
        """Append text to results"""
        def append():
            self.results_text.insert(tk.END, text)
            self.results_text.see(tk.END)
        _safe_after(self, 0, append)

    def _on_close(self):
        """Close the dialog and tell a running worker to abort its current pair."""
        self.stop_event.set()
        self.destroy()
    
    def _format_ranking_table(self, ranked) -> str:
        """Format the ranking table rows."""
        alias_map = {video_id: f"V{i+1}" for i, video_id in enumerate(self._video_ids)}
        lines = "RANK | ID | VIDEO | PTS | WINS | LOSSES | TIES | DECISIVE | AVG SCORE\n"
        lines += "-" * 136 + "\n"
        _MEDALS = {1: "🥇", 2: "🥈", 3: "🥉"}
        for rank, (video_id, stats) in enumerate(ranked, 1):
            medal = _MEDALS.get(rank, f"{rank}.")
            alias = alias_map.get(video_id, "--")
            name = stats['name']
            lines += (
                f" {medal}  | {alias:^2} | {name[:56]:<56} | {stats['points']:^3.1f} | {stats['wins']:^4} | "
                f"{stats['losses']:^6} | {stats['ties']:^4} | {stats['decisive_wins']:^8} | {stats['avg_score']:.1f}\n"
            )
        return lines

    def _format_overall_winner(self, ranked) -> str:
        """Format overall winner announcement text."""
        if not ranked:
            return ""
        _, winner_stats = ranked[0]
        winner_name = winner_stats['name']
        total = winner_stats['wins'] + winner_stats['losses'] + winner_stats['ties']
        win_rate = (winner_stats['wins'] / total * 100) if total > 0 else 0

        text = f"\n🏆 OVERALL BEST: {winner_name}\n"
        text += f"   Points: {winner_stats['points']:.1f}\n"
        text += f"   Win Rate: {win_rate:.1f}% ({winner_stats['wins']} wins, {winner_stats['losses']} losses, {winner_stats['ties']} ties)\n"
        text += f"   Average Score: {winner_stats['avg_score']:.1f}\n"

        if len(ranked) > 1:
            _, second_stats = ranked[1]
            second_name = second_stats['name']
            if abs(winner_stats['points'] - second_stats['points']) < 1e-9:
                text += f"\n⚠️ NOTE: Tied for first place with {second_name}\n"
            elif winner_stats['points'] - second_stats['points'] <= 0.5:
                text += f"\n📊 Close race! Only {winner_stats['points'] - second_stats['points']:.1f} point ahead of {second_name}\n"
        return text

    def _format_head_to_head_matrix(self) -> str:
        """Format the head-to-head match matrix."""
        if len(self.videos) > 6:
            return ""
        ids = self._video_ids
        aliases = [f"V{i+1}" for i in range(len(ids))]
        text = "\n\n📋 HEAD-TO-HEAD MATRIX:\n"
        text += "-" * 60 + "\n"
        text += " " * 10 + " | ".join([f"{a:^4}" for a in aliases]) + "\n"
        text += "-" * 60 + "\n"

        for i, alias_i in enumerate(aliases):
            row = f"{alias_i:<8} |"
            for j, _ in enumerate(aliases):
                row += self._head_to_head_cell(ids[i], ids[j])
            text += row + "\n"
        text += "\nLegend:\n"
        for idx, video_id in enumerate(ids, 1):
            text += f"  V{idx}: {self._video_names[video_id]}\n"
        return text

    def _head_to_head_cell(self, video_id_i: str, video_id_j: str) -> str:
        """Return a single cell string for the head-to-head matrix."""
        if video_id_i == video_id_j:
            return "   -   |"
        pair_key = canonical_pair_key(video_id_i, video_id_j)
        row = self._pair_lookup.get(pair_key)
        if row is None or 'error' in row:
            return "   ?   |"
        winner = row.get('winner', 'tie')
        if winner == 'tie' or row.get('classification') == 'equivalence':
            return " T  |"
        if row.get('video1_id') == video_id_i:
            return " W  |" if winner == 'video1' else " L  |"
        return " W  |" if winner == 'video2' else " L  |"

    def _format_equivalence_notes(self, ranked) -> str:
        """Show when top candidates are practically equal."""
        if len(ranked) < 2:
            return ""
        top_id, top = ranked[0]
        second_id, second = ranked[1]
        if abs(top['points'] - second['points']) > 0.5:
            return ""
        pair_key = canonical_pair_key(top_id, second_id)
        row = self._pair_lookup.get(pair_key, {})
        if row.get('classification') in ('equivalence', 'tie', 'soft_preference'):
            return (
                f"\n🤝 Practically equal top candidates: {top['name']} and {second['name']} "
                f"({row.get('classification', 'tie')}).\n"
            )
        return ""

    def _generate_roundrobin_summary(self):
        """Generate and display round-robin summary with rankings"""
        if not self.video_stats:
            return

        # Calculate average scores
        for _, stats in self.video_stats.items():
            if stats['scores']:
                stats['avg_score'] = sum(stats['scores']) / len(stats['scores'])

        summary = "\n" + "=" * 60 + "\n"
        summary += "🏆 ROUND-ROBIN FINAL RANKINGS\n"
        summary += "=" * 60 + "\n\n"

        summary += "📌 VIDEO IDS:\n"
        for i, video_id in enumerate(self._video_ids, 1):
            summary += f"  V{i}: {self._video_names[video_id]}\n"
        summary += "\n"

        ranked = sorted(
            self.video_stats.items(),
            key=lambda x: (x[1]['points'], x[1]['wins'], x[1]['avg_score']),
            reverse=True
        )

        summary += self._format_ranking_table(ranked)
        summary += "\n" + "-" * 60 + "\n"
        summary += self._format_overall_winner(ranked)
        summary += self._format_equivalence_notes(ranked)
        summary += self._format_head_to_head_matrix()
        class_counts = {'hard_win': 0, 'soft_preference': 0, 'equivalence': 0, 'tie': 0}
        for row in self.results:
            if 'error' in row:
                continue
            cls = row.get('classification', 'tie')
            if cls in class_counts:
                class_counts[cls] += 1
            else:
                class_counts['tie'] += 1
        summary += (
            "\n\n🧾 Outcome mix: "
            f"hard_win={class_counts['hard_win']}, "
            f"soft_preference={class_counts['soft_preference']}, "
            f"equivalence={class_counts['equivalence']}, "
            f"tie={class_counts['tie']}"
        )
        summary += (
            f"\n\n📌 Run stats: pairs={len(self.results)}, cache_hits={self.cache_hits}, "
            f"failed={self.failed_pairs}, elapsed={format_time(int(time.time() - self.start_ts))}\n"
        )

        self._append_result(summary)
        self._update_ui(
            "Round-robin complete!",
            progress=100,
            detail=f"Cache hits: {self.cache_hits} | Failed: {self.failed_pairs} | ETA: 0s"
        )


class MagnetCompareDialog(tk.Toplevel):
    """Popup dialog for magnet-link comparison."""

    def __init__(self, app: 'VideoComparatorGUI'):
        super().__init__(app.root)
        self.app = app
        self.theme = app.theme
        self.title("🧲 Magnet Link Compare")
        self.geometry("720x420")
        self.minsize(640, 380)
        self.transient(app.root)
        self.grab_set()

        self._create_widgets()
        self._apply_theme()
        self.after(0, lambda: _center_toplevel(self, app.root))

    def _create_widgets(self):
        main = tk.Frame(self, padx=18, pady=16)
        main.pack(fill=tk.BOTH, expand=True)

        tk.Label(
            main,
            text="🧲 Magnet Link Compare",
            font=(_FONT_FAMILY, 16, "bold")
        ).pack(anchor=tk.W, pady=(0, 12))

        tk.Label(main, text="API URL:", font=(_FONT_FAMILY, 10)).pack(anchor=tk.W)
        tk.Entry(main, textvariable=self.app.api_url_var, font=(_FONT_FAMILY, 10)).pack(fill=tk.X, pady=(0, 8))

        tk.Label(main, text="API Key:", font=(_FONT_FAMILY, 10)).pack(anchor=tk.W)
        tk.Entry(main, textvariable=self.app.api_key_var, font=(_FONT_FAMILY, 10), show="*").pack(fill=tk.X, pady=(0, 8))

        tk.Label(main, text="Magnet 1:", font=(_FONT_FAMILY, 10)).pack(anchor=tk.W)
        tk.Entry(main, textvariable=self.app.magnet1_var, font=(_FONT_FAMILY, 10)).pack(fill=tk.X, pady=(0, 8))

        tk.Label(main, text="Magnet 2:", font=(_FONT_FAMILY, 10)).pack(anchor=tk.W)
        tk.Entry(main, textvariable=self.app.magnet2_var, font=(_FONT_FAMILY, 10)).pack(fill=tk.X, pady=(0, 14))

        row = tk.Frame(main)
        row.pack(fill=tk.X)
        tk.Button(
            row,
            text="▶ Compare",
            font=(_FONT_FAMILY, 11, "bold"),
            padx=18,
            command=self._run_compare
        ).pack(side=tk.LEFT)
        tk.Button(
            row,
            text="✖ Close",
            font=(_FONT_FAMILY, 11),
            padx=14,
            command=self.destroy
        ).pack(side=tk.RIGHT)

    def _run_compare(self):
        self.app.start_magnet_compare()
        self.destroy()

    def _apply_theme(self):
        t = self.theme.current_theme
        self.configure(bg=t['bg'])

        def apply(widget):
            try:
                if isinstance(widget, tk.Frame):
                    widget.configure(bg=t['bg'])
                elif isinstance(widget, tk.Label):
                    widget.configure(bg=t['bg'], fg=t['fg'])
                elif isinstance(widget, tk.Entry):
                    widget.configure(bg=t['input_bg'], fg=t['input_fg'], insertbackground=t['fg'])
                elif isinstance(widget, tk.Button):
                    widget.configure(bg=t['button_bg'], fg=t['button_fg'], activebackground=t['button_hover'])
            except tk.TclError:
                pass
            for ch in widget.winfo_children():
                apply(ch)
        apply(self)


# ==================== MAIN GUI CLASS ====================

class VideoComparatorGUI:
    """Modern GUI for video comparison with all features"""
    
    def __init__(self, root: tk.Tk):
        """Initialize GUI"""
        self.root = root
        self.root.title("Video Comparizer")
        try:   # window / taskbar icon (Windows .ico); harmless if the file or platform does not support it
            _ico = Path(__file__).resolve().parent / "assets" / "app.ico"
            if _ico.exists():
                self.root.iconbitmap(default=str(_ico))
        except Exception:
            pass
        
        # Get screen size for fullscreen optimization
        screen_width = root.winfo_screenwidth()
        screen_height = root.winfo_screenheight()
        self.root.minsize(1200, 800)
        # Start maximized by default; fallback to a large window if unsupported.
        try:
            self.root.state('zoomed')  # Windows maximize
        except Exception:
            self.root.geometry(f"{min(screen_width - 50, 1600)}x{min(screen_height - 50, 1000)}")
        
        # Theme manager
        self.theme = ThemeManager()
        
        # Thread control
        self.stop_event = threading.Event()
        self.comparison_thread: Optional[threading.Thread] = None
        self._running_lock = threading.Lock()  # Thread-safe lock for is_running
        
        # Progress tracking
        self.progress_queue = queue.Queue()
        self.message_queue = queue.Queue()
        self._last_canvas_width = None
        
        # Variables
        self.video1_path = tk.StringVar()
        self.video2_path = tk.StringVar()
        self.is_running = False
        self.last_results = None
        
        # Thumbnail storage
        self.video1_thumbnails = []
        self.video2_thumbnails = []
        self.thumbnail_labels_v1 = []
        self.thumbnail_labels_v2 = []
        self.thumbnail_cells = {1: [], 2: []}
        self.thumbnail_rows = {}
        self.thumbnail_raw_images = {1: [], 2: []}
        self.thumbnail_size = {1: (448, 252), 2: (448, 252)}
        self._thumbnail_paths = {1: None, 2: None}
        self._thumbnail_loading = {1: False, 2: False}
        self._thumb_resample = getattr(Image, "Resampling", Image).LANCZOS
        
        # Frame extractor
        self.frame_extractor = FrameExtractor()
        
        # Configuration variables
        self.mode_var = tk.StringVar(value="default")
        self.smart_sampling_var = tk.BooleanVar(value=True)
        self.video_alignment_var = tk.BooleanVar(value=True)
        self.neural_iqa_var = tk.BooleanVar(value=True)
        self.gpu_enabled_var = tk.BooleanVar(value=True)
        self.cache_enabled_var = tk.BooleanVar(value=True)
        self.same_source_var = tk.BooleanVar(value=False)
        self.generate_html_var = tk.BooleanVar(value=True)
        self.adaptive_sampling_var = tk.BooleanVar(value=True)
        self.precision_mode_var = tk.BooleanVar(value=True)
        self._install_override_tracking()
        self.api_url_var = tk.StringVar(value="http://localhost:8000")
        self.api_key_var = tk.StringVar(value=os.environ.get("VIDEO_COMPARE_API_KEY", ""))
        self.magnet1_var = tk.StringVar()
        self.magnet2_var = tk.StringVar()
        
        # Create UI
        self.create_widgets()
        self.apply_theme()
        
        # Start queue processor
        self.process_queues()

        # Surface degraded-runtime warnings (CPU-only OpenCV, torch failed to load, ...)
        # in the results panel, not just on a console nobody sees in the GUI.
        self._report_runtime_warnings()

        # Handle window close
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

    def _report_runtime_warnings(self) -> None:
        """Call runtime_bootstrap.warn_if_degraded once and show its messages in the GUI.

        Messages go through ``message_queue``, which process_queues() drains on the Tk
        main loop - the same thread-safe path any worker thread would use.
        """
        import logging as _logging
        try:
            messages = runtime_bootstrap.warn_if_degraded(_logging.getLogger('VideoComparator'))
        except Exception:
            return
        for message in messages or []:
            self.message_queue.put(f"⚠ {message}")
        if messages:
            try:
                self.status_label.config(
                    text=f"⚠ {len(messages)} runtime warning(s) - see the log panel",
                    fg=self.theme.get('warning'))
            except Exception:
                pass

    def create_widgets(self):
        """Create all GUI widgets"""
        # Main container with scrollbar
        self.main_canvas = tk.Canvas(self.root, highlightthickness=0)
        self.scrollbar = ttk.Scrollbar(self.root, orient="vertical", command=self.main_canvas.yview)
        self.scrollable_frame = tk.Frame(self.main_canvas)
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.main_canvas.configure(scrollregion=self.main_canvas.bbox("all"))
        )
        
        # Create window with tag for repositioning
        self.canvas_window = self.main_canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.main_canvas.configure(yscrollcommand=self.scrollbar.set)
        
        # Pack scrollbar and canvas
        self.scrollbar.pack(side="right", fill="y")
        self.main_canvas.pack(side="left", fill="both", expand=True)
        
        # Bind resize to center content and mousewheel for scrolling
        self.main_canvas.bind("<Configure>", self._on_canvas_configure)
        self.main_canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        
        # ==================== CONTENT WRAPPER (for max-width constraint) ====================
        # This wrapper ensures content doesn't stretch too wide on large screens
        self.content_wrapper = tk.Frame(self.scrollable_frame)
        self.content_wrapper.pack(anchor="n", padx=10, pady=(0, 10))
        self.content_wrapper.configure(width=1400)  # Max width for content
        
        # ==================== HEADER ====================
        self.header_frame = tk.Frame(self.content_wrapper)
        self.header_frame.pack(fill=tk.X, padx=20, pady=(2, 2))
        
        # Theme toggle button (icon only) - positioned on the right
        self.theme_btn = tk.Button(
            self.header_frame,
            text="\u263d",
            command=self.toggle_theme,
            font=(_FONT_FAMILY, 18),
            relief=tk.FLAT,
            bd=0,
            highlightthickness=0,
            padx=10,
            pady=4,
            cursor="hand2"
        )
        self.theme_btn.pack(side=tk.RIGHT, padx=10)
        
        # Info button on left (shows feature info on click)
        self.info_btn = tk.Button(
            self.header_frame,
            text="ℹ️",
            command=self.show_info_popup,
            font=(_FONT_FAMILY, 16),
            relief=tk.FLAT,
            bd=0,
            highlightthickness=0,
            padx=10,
            pady=4,
            cursor="hand2"
        )
        self.info_btn.pack(side=tk.LEFT, padx=10)
        
        # Title - centered
        # Logo image (transparent cyan mark); falls back to plain text if the file is missing.
        self._title_logo = None
        try:
            _logo = Path(__file__).resolve().parent / "assets" / "exchange-play-simple-48.png"
            if _logo.exists():
                self._title_logo = tk.PhotoImage(file=str(_logo))
        except Exception:
            self._title_logo = None
        _title_kwargs = {}
        if self._title_logo is not None:
            _title_kwargs = {"image": self._title_logo, "compound": "left"}
        self.title_label = tk.Label(
            self.header_frame,
            text=" Video Comparizer" if self._title_logo is not None else "🎬 Video Comparizer",
            font=(_FONT_FAMILY, 32, "bold"),
            **_title_kwargs
        )
        self.title_label.pack(expand=True, pady=(0, 6))
        
        # ==================== VIDEO SELECTION ====================
        self.videos_frame = tk.LabelFrame(
            self.content_wrapper,
            text="📁 Video Selection",
            font=(_FONT_FAMILY, 13, "bold"),
            padx=20,
            pady=15,
            labelanchor="nw",
            relief=tk.GROOVE,
            bd=2
        )
        self.videos_frame.pack(fill=tk.X, padx=25, pady=12)
        
        # Video 1
        self._create_video_section(self.videos_frame, 1)
        
        # Separator
        ttk.Separator(self.videos_frame, orient='horizontal').pack(fill=tk.X, pady=15)
        
        # Video 2
        self._create_video_section(self.videos_frame, 2)
        
        # Keep mode_cards as empty list for theme compatibility
        self.mode_cards = []
        
        # ==================== OPTIONS (Simplified) ====================
        self.options_frame = tk.LabelFrame(
            self.content_wrapper,
            text="⚙️ Options",
            font=(_FONT_FAMILY, 13, "bold"),
            padx=20,
            pady=15,
            labelanchor="nw",
            relief=tk.GROOVE,
            bd=2
        )
        self.options_frame.pack(fill=tk.X, padx=25, pady=12)

        # Analysis-mode presets (one card each; the radio buttons share self.mode_var)
        tk.Label(self.options_frame, text="Analysis mode", font=(_FONT_FAMILY, 11, "bold")).pack(anchor=tk.W)
        presets_row = tk.Frame(self.options_frame)
        presets_row.pack(fill=tk.X, pady=(4, 14))
        self.mode_cards = []
        for col, (value, title, speed, desc) in enumerate(self._MODE_PRESETS):
            card = self._create_mode_card(presets_row, value, title, speed, desc)
            card.grid(row=0, column=col, padx=5, sticky="nsew")
            presets_row.grid_columnconfigure(col, weight=1, uniform="mode_cards")
            self.mode_cards.append(card)
        self._highlight_mode_cards()

        # Simple horizontal options
        options_row = tk.Frame(self.options_frame)
        options_row.pack(fill=tk.X)
        
        # GPU Option
        self.gpu_cb = tk.Checkbutton(
            options_row, text="🚀 GPU Acceleration",
            variable=self.gpu_enabled_var, font=(_FONT_FAMILY, 12)
        )
        self.gpu_cb.pack(side=tk.LEFT, padx=25)
        
        # HTML Report Option
        self.html_cb = tk.Checkbutton(
            options_row, text="📄 Generate HTML Report",
            variable=self.generate_html_var, font=(_FONT_FAMILY, 12)
        )
        self.html_cb.pack(side=tk.LEFT, padx=25)

        # Precision Mode Option
        self.precision_cb = tk.Checkbutton(
            options_row, text="🎯 Precision Mode",
            variable=self.precision_mode_var, font=(_FONT_FAMILY, 12)
        )
        self.precision_cb.pack(side=tk.LEFT, padx=25)
        
        # Frame pairs slider
        pairs_frame = tk.Frame(self.options_frame)
        pairs_frame.pack(fill=tk.X, pady=(12, 0))
        
        tk.Label(pairs_frame, text="🎯 Frame Samples:", font=(_FONT_FAMILY, 11)).pack(side=tk.LEFT)
        self.pairs_var = tk.IntVar(value=30)
        self.pairs_scale = tk.Scale(
            pairs_frame, from_=15, to=60, orient=tk.HORIZONTAL,
            variable=self.pairs_var, length=220, font=(_FONT_FAMILY, 10)
        )
        self.pairs_scale.pack(side=tk.LEFT, padx=12)
        tk.Label(pairs_frame, text="(more = slower but more accurate, analyzed at FULL resolution)", 
                 font=(_FONT_FAMILY, 10)).pack(side=tk.LEFT)
        
        # ==================== ACTION BUTTONS ====================
        self.buttons_frame = tk.Frame(self.content_wrapper)
        self.buttons_frame.pack(pady=20)
        
        # Compare button - vibrant emerald green
        self.compare_btn = ModernButton(
            self.buttons_frame,
            text="▶ Compare",
            command=self.start_comparison,
            width=140,
            height=50,
            bg_color="#00c853",      # Vibrant green
            hover_color="#00e676",   # Lighter on hover
            font=(_FONT_FAMILY, 13, "bold"),
            border_color="#ffffff",
            border_width=2
        )
        self.compare_btn.pack(side=tk.LEFT, padx=8)
        
        # Stop button - coral red
        self.stop_btn = ModernButton(
            self.buttons_frame,
            text=_STOP_TEXT,
            command=self.stop_comparison,
            width=100,
            height=50,
            bg_color="#ff5252",      # Coral red
            hover_color="#ff8a80",   # Lighter on hover
            font=(_FONT_FAMILY, 13, "bold"),
            border_color="#ffffff",
            border_width=2
        )
        self.stop_btn.pack(side=tk.LEFT, padx=8)
        self.stop_btn.set_enabled(False)
        
        # View Report button - purple/violet
        self.report_btn = ModernButton(
            self.buttons_frame,
            text="📊 Report",
            command=self.open_html_report,
            width=120,
            height=50,
            bg_color="#6c5ce7",      # Purple
            hover_color="#a29bfe",   # Lighter purple
            font=(_FONT_FAMILY, 13, "bold"),
            border_color="#ffffff",
            border_width=2
        )
        self.report_btn.pack(side=tk.LEFT, padx=8)
        self.report_btn.set_enabled(False)
        
        # Side-by-side Viewer button - cyan
        self.viewer_btn = ModernButton(
            self.buttons_frame,
            text="🎥 Viewer",
            command=self.launch_viewer,
            width=120,
            height=50,
            bg_color="#00bcd4",      # Cyan
            hover_color="#00e5ff",   # Lighter cyan
            font=(_FONT_FAMILY, 13, "bold"),
            border_color="#ffffff",
            border_width=2
        )
        self.viewer_btn.pack(side=tk.LEFT, padx=8)
        
        # VMAF Comparison button - orange
        self.vmaf_btn = ModernButton(
            self.buttons_frame,
            text="📊 VMAF",
            command=self.open_vmaf_dialog,
            width=110,
            height=50,
            bg_color="#ff9800",      # Orange
            hover_color="#ffb74d",   # Lighter orange
            font=(_FONT_FAMILY, 13, "bold"),
            border_color="#ffffff",
            border_width=2
        )
        self.vmaf_btn.pack(side=tk.LEFT, padx=8)
        
        # Round-Robin Comparison button - purple
        self.roundrobin_btn = ModernButton(
            self.buttons_frame,
            text="🏆 N-Way",
            command=self.open_roundrobin_dialog,
            width=110,
            height=50,
            bg_color="#9c27b0",      # Purple
            hover_color="#ba68c8",   # Lighter purple
            font=(_FONT_FAMILY, 13, "bold"),
            border_color="#ffffff",
            border_width=2
        )
        self.roundrobin_btn.pack(side=tk.LEFT, padx=8)

        # Magnet popup button
        self.magnet_popup_btn = ModernButton(
            self.buttons_frame,
            text="🧲 Magnet",
            command=self.open_magnet_dialog,
            width=120,
            height=50,
            bg_color="#ffb300",
            hover_color="#ffd54f",
            font=(_FONT_FAMILY, 13, "bold"),
            border_color="#ffffff",
            border_width=2
        )
        self.magnet_popup_btn.pack(side=tk.LEFT, padx=8)

        # ==================== STATUS & PROGRESS ====================
        self.status_frame = tk.Frame(self.content_wrapper)
        self.status_frame.pack(fill=tk.X, padx=20, pady=10)
        
        # Status label
        self.status_label = tk.Label(
            self.status_frame,
            text="✓ Ready to compare",
            font=(_FONT_FAMILY, 14, "bold")
        )
        self.status_label.pack(pady=8)
        
        # Progress bar container that will be resized
        self.progress_container = tk.Frame(self.status_frame)
        self.progress_container.pack(fill=tk.X, pady=10, padx=20)
        
        # Progress bar - will be recreated on resize - taller for visibility
        self.progress_bar = LiveProgressBar(self.progress_container, width=1180, height=42)
        self.progress_bar.pack(anchor="center")
        
        # Cache statistics
        self.cache_stats_label = tk.Label(
            self.status_frame,
            text="",
            font=("Consolas", 9)
        )
        self.cache_stats_label.pack(pady=5)
        
        # ==================== RESULTS AREA ====================
        self.results_frame = tk.LabelFrame(
            self.content_wrapper,
            text="📋 Results",
            font=(_FONT_FAMILY, 13, "bold"),
            padx=20,
            pady=15,
            labelanchor="nw",
            relief=tk.GROOVE,
            bd=2
        )
        self.results_frame.pack(fill=tk.BOTH, expand=True, padx=25, pady=12)
        
        # Results text with custom styling
        self.results_text = scrolledtext.ScrolledText(
            self.results_frame,
            font=("Consolas", 11),
            wrap=tk.WORD,
            height=15
        )
        self.results_text.pack(fill=tk.BOTH, expand=True)
        
        # Configure text tags for colored output
        self.results_text.tag_configure("header", font=("Consolas", 13, "bold"))
        self.results_text.tag_configure("winner", font=("Consolas", 12, "bold"), foreground="#4CAF50")
        self.results_text.tag_configure("error", foreground="#f44336")
        self.results_text.tag_configure("info", foreground="#2196F3")
        self.results_text.tag_configure("muted", foreground="#808080")
    
    def _create_video_section(self, parent, video_num: int):
        """Create video selection section with large thumbnails"""
        # Main container
        section = tk.Frame(parent)
        section.pack(fill=tk.X, pady=10)
        
        # Header with label and browse
        header = tk.Frame(section)
        header.pack(fill=tk.X, pady=(0, 10))
        
        label = tk.Label(
            header,
            text=f"🎬 Video {video_num}:",
            font=(_FONT_FAMILY, 13, "bold"),
            width=12,
            anchor=tk.W
        )
        label.pack(side=tk.LEFT, padx=(0, 12))
        
        # Entry
        var = self.video1_path if video_num == 1 else self.video2_path
        entry = tk.Entry(header, textvariable=var, font=(_FONT_FAMILY, 12))
        entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 12))
        
        if video_num == 1:
            self.video1_entry = entry
        else:
            self.video2_entry = entry
        
        # Browse button
        browse_btn = tk.Button(
            header,
            text="📂 Browse",
            command=lambda: self.browse_file(video_num),
            font=(_FONT_FAMILY, 11),
            padx=22,
            pady=6
        )
        browse_btn.pack(side=tk.LEFT)
        
        if video_num == 1:
            self.browse_btn1 = browse_btn
        else:
            self.browse_btn2 = browse_btn
        # Thumbnail frame - horizontal row of 3 thumbnails
        thumb_frame = tk.Frame(section)
        thumb_frame.pack(fill=tk.X, pady=(8, 12))
        self.thumbnail_rows[video_num] = thumb_frame
        
        thumb_labels = self.thumbnail_labels_v1 if video_num == 1 else self.thumbnail_labels_v2
        thumb_cells = self.thumbnail_cells[video_num]
        
        # 3 equal columns that fill available width.
        for col in range(3):
            thumb_frame.grid_columnconfigure(col, weight=1, uniform=f"thumb_row_{video_num}")
        
        # 3 thumbnail cards in a row (fixed large size).
        card_w, card_h = self.thumbnail_size[video_num]
        for i in range(3):
            container = tk.Frame(thumb_frame, width=card_w, height=card_h, relief=tk.FLAT, bd=1, highlightthickness=1)
            container.grid(row=0, column=i, padx=8, pady=5, sticky="nsew")
            container.grid_propagate(False)
            thumb_cells.append(container)
            
            label = tk.Label(
                container,
                text="🎬",
                font=(_FONT_FAMILY, 36),
                anchor=tk.CENTER
            )
            label.pack(fill=tk.BOTH, expand=True)
            thumb_labels.append(label)
        
        # Keep thumbnail cards fixed size for consistent visual comparison.
    
    # (mode_var value, title, relative speed, what it does) - the values are the ones get_config() understands
    _MODE_PRESETS = (
        ("ultra_fast", "Ultra Fast", "quickest",
         "Plain frame comparison without scene detection or alignment. A first look only."),
        ("fast", "Fast", "fast",
         "Full analysis with scene-aware sampling but no alignment search. Good for 4K files cut identically."),
        ("default", "Balanced", "standard",
         "Everything on, using the options below. The recommended setting."),
        ("accurate", "Accurate", "slowest",
         "More frame samples and every check. For close calls and final decisions."),
        ("same_source", "Same Source", "fast",
         "Two encodes of the exact same cut (same length, same frames): skips the alignment search."),
    )

    def _create_mode_card(self, parent, value, title, time_est, description):
        """Create a mode selection card"""
        card = tk.Frame(parent, relief=tk.RAISED, bd=1, padx=10, pady=8)
        
        # Radio button
        rb = tk.Radiobutton(
            card,
            text=title,
            variable=self.mode_var,
            value=value,
            font=(_FONT_FAMILY, 10, "bold"),
            command=self._on_mode_change
        )
        rb.pack(anchor=tk.W)
        
        # Time estimate
        time_label = tk.Label(
            card,
            text=f"⏱ {time_est}",
            font=(_FONT_FAMILY, 9)
        )
        time_label.pack(anchor=tk.W)
        
        # Description
        desc_label = tk.Label(
            card,
            text=description,
            font=(_FONT_FAMILY, 8),
            wraplength=130
        )
        desc_label.pack(anchor=tk.W)
        
        card.rb = rb
        card.time_label = time_label
        card.desc_label = desc_label
        
        return card
    
    def _on_mode_change(self):
        """Handle mode selection change"""
        mode = self.mode_var.get()

        # Choosing a preset resets earlier explicit checkbox choices: the preset's own
        # values apply until the user changes a checkbox again.
        self._user_overrides = set()
        self._tracking_paused = True
        try:
            # Auto-enable same source mode if selected
            if mode == "same_source":
                self.same_source_var.set(True)
                self.video_alignment_var.set(False)
            else:
                self.same_source_var.set(False)
        finally:
            self._tracking_paused = False

        # The sample slider shows what the preset intends (Accurate = more frames); the user can
        # still move it afterwards, and the slider value is what get_config() applies.
        try:
            preset = self._preset_config(mode)
            wanted = preset.same_source_samples if getattr(preset, 'same_source_mode', False) else preset.sample_count
            self.pairs_var.set(int(min(60, max(15, wanted))))
        except Exception:
            pass
        
        # Update card highlighting
        self.apply_theme()
        self._highlight_mode_cards()

    def _highlight_mode_cards(self) -> None:
        """Frame the selected preset card in the accent colour (the others get the plain border)."""
        try:
            t = self.theme.current_theme
            selected = self.mode_var.get()
            for card, preset in zip(getattr(self, 'mode_cards', []), self._MODE_PRESETS):
                is_sel = preset[0] == selected
                card.configure(highlightthickness=2,
                               highlightbackground=t['accent'] if is_sel else t['border'],
                               highlightcolor=t['accent'])
        except Exception:
            pass   # cosmetic only

    def _on_mousewheel(self, event):
        """Handle mousewheel scrolling"""
        self.main_canvas.yview_scroll(int(-1*(event.delta/120)), "units")
    
    def _on_canvas_configure(self, event):
        """Handle canvas resize to center content"""
        canvas_width = event.width
        if self._last_canvas_width == canvas_width:
            return
        self._last_canvas_width = canvas_width

        # Make scrollable frame match visible canvas width, then center wrapper inside it.
        self.main_canvas.itemconfigure(self.canvas_window, width=canvas_width)
        self.main_canvas.coords(self.canvas_window, 0, 0)

        # Keep layout fixed-width to prevent distortion during rapid scrolling.
        wrapper_w = 1400
        if hasattr(self, 'content_wrapper'):
            self.content_wrapper.configure(width=wrapper_w)
        
        # Update progress bar width based on available space
        if hasattr(self, 'progress_container'):
            # Keep a simple fixed long progress bar width.
            new_width = 1180
            self.progress_bar.configure(width=new_width)
            self.progress_bar.width = new_width
            self.progress_bar.draw()
    
    def toggle_theme(self):
        """Toggle between dark and light theme"""
        self.theme.toggle()
        # Use unicode symbols: sun for light mode toggle, moon for dark mode toggle
        self.theme_btn.config(text="\u2600" if self.theme.is_dark else "\u263d")
        self.apply_theme()
    
    def show_info_popup(self):
        """Show info popup with feature details"""
        info_window = tk.Toplevel(self.root)
        info_window.title("About Video Comparizer")
        info_window.geometry("540x400")
        info_window.resizable(False, False)
        info_window.transient(self.root)
        info_window.grab_set()
        
        # Apply theme
        t = self.theme.current_theme
        info_window.configure(bg=t['bg'])
        
        # Content frame with padding
        content = tk.Frame(info_window, bg=t['bg'], padx=30, pady=25)
        content.pack(fill=tk.BOTH, expand=True)
        
        # Title
        title = tk.Label(
            content,
            text="🏆 Enhanced Industry-Grade Comparison",
            font=(_FONT_FAMILY, 16, "bold"),
            bg=t['bg'],
            fg=t.get('title_fg', t['accent'])
        )
        title.pack(anchor=tk.W, pady=(0, 18))
        
        # Features
        features = [
            ("📐", "FULL RESOLUTION analysis (no quality-degrading downscaling)"),
            ("🎯", "Smart scene-aware sampling with content fingerprinting"),
            ("📊", "17 industry-standard metrics including:"),
            ("", "    • NR-IQA: PIQE, BRISQUE, NIMA"),
            ("", "    • HDR quality & tone mapping analysis"),
            ("", "    • Grain vs noise detection"),
            ("", "    • Halo & ringing artifact detection"),
            ("", "    • Motion integrity & temporal consistency"),
            ("", "    • Color accuracy & stability"),
        ]
        
        for icon, text in features:
            line = tk.Label(
                content,
                text=f"{icon} {text}" if icon else text,
                font=(_FONT_FAMILY, 11),
                bg=t['bg'],
                fg=t['fg'],
                anchor=tk.W,
                justify=tk.LEFT
            )
            line.pack(anchor=tk.W, pady=2)

        # Center exactly relative to parent
        info_window.after(0, lambda: _center_toplevel(info_window, self.root))
    
    def apply_theme(self):
        """Apply current theme to all widgets"""
        t = self.theme.current_theme
        
        # Root and main frames
        self.root.configure(bg=t['bg'])
        self.main_canvas.configure(bg=t['bg'])
        self.scrollable_frame.configure(bg=t['bg'])
        if hasattr(self, 'content_wrapper'):
            self.content_wrapper.configure(bg=t['bg'])
        
        # Header
        self.header_frame.configure(bg=t['bg'])
        self.title_label.configure(bg=t['bg'], fg=t.get('title_fg', t['accent']))
        if hasattr(self, 'subtitle_label'):
            self.subtitle_label.configure(bg=t['bg'], fg=t.get('subtitle_fg', t['fg_secondary']))
        self.theme_btn.configure(bg=t['bg'], fg=t['fg'], 
                                activebackground=t['bg'],
                                highlightthickness=0)
        if hasattr(self, 'info_btn'):
            self.info_btn.configure(bg=t['bg'], fg=t['fg'],
                                   activebackground=t['bg'],
                                   highlightthickness=0)
        
        # Videos frame
        self.videos_frame.configure(
            bg=t['card_bg'], fg=t['fg'],
            highlightbackground=t['border'], highlightcolor=t['border'], highlightthickness=1
        )
        self._apply_theme_to_children(self.videos_frame, t)
        
        # Info button
        if hasattr(self, 'info_btn'):
            self.info_btn.configure(bg=t['bg'], fg=t['fg'],
                                   activebackground=t['bg'],
                                   highlightthickness=0)
        
        # Options frame
        self.options_frame.configure(
            bg=t['card_bg'], fg=t['fg'],
            highlightbackground=t['border'], highlightcolor=t['border'], highlightthickness=1
        )
        self._apply_theme_to_children(self.options_frame, t)
        self._highlight_mode_cards()

        # Buttons frame
        self.buttons_frame.configure(bg=t['bg'])
        self.compare_btn.configure(bg=t['bg'])
        self.stop_btn.configure(bg=t['bg'])
        self.report_btn.configure(bg=t['bg'])
        
        # Status frame
        self.status_frame.configure(bg=t['bg'])
        self.status_label.configure(bg=t['bg'], fg=t['success'])
        self.cache_stats_label.configure(bg=t['bg'], fg=t['accent'])
        if hasattr(self, 'progress_container'):
            self.progress_container.configure(bg=t['bg'])
        self.progress_bar.configure(bg=t['bg'])
        self.progress_bar.update_colors(t['progress_bg'], t['progress_fg'], t['fg'])
        
        # Results frame
        self.results_frame.configure(
            bg=t['card_bg'], fg=t['fg'],
            highlightbackground=t['border'], highlightcolor=t['border'], highlightthickness=1
        )
        self.results_text.configure(bg=t['input_bg'], fg=t['fg'],
                                   insertbackground=t['fg'])
        
        # Update text tags for theme
        self.results_text.tag_configure("winner", foreground=t['success'])
        self.results_text.tag_configure("error", foreground=t['error'])
        self.results_text.tag_configure("info", foreground=t['accent'])
        self.results_text.tag_configure("muted", foreground=t['fg_muted'])
        
        # Thumbnail labels
        for label in self.thumbnail_labels_v1 + self.thumbnail_labels_v2:
            label.configure(bg=t['thumbnail_bg'])
        for video_num, row in self.thumbnail_rows.items():
            row.configure(bg=t['card_bg'])
            for cell in self.thumbnail_cells[video_num]:
                cell.configure(
                    bg=t['thumbnail_bg'],
                    highlightbackground=t['border'],
                    highlightcolor=t['border']
                )
        
        # Entry fields
        if hasattr(self, 'video1_entry'):
            self.video1_entry.configure(bg=t['input_bg'], fg=t['input_fg'],
                                       insertbackground=t['fg'])
            self.video2_entry.configure(bg=t['input_bg'], fg=t['input_fg'],
                                       insertbackground=t['fg'])
        
        # Browse buttons
        if hasattr(self, 'browse_btn1'):
            self.browse_btn1.configure(bg=t['button_bg'], fg=t['button_fg'],
                                      activebackground=t['button_hover'])
            self.browse_btn2.configure(bg=t['button_bg'], fg=t['button_fg'],
                                      activebackground=t['button_hover'])
    
    def _apply_theme_to_children(self, parent, t):
        """Recursively apply theme to child widgets"""
        for child in parent.winfo_children():
            widget_class = child.winfo_class()
            
            if widget_class == 'Frame':
                child.configure(bg=t['card_bg'])
                self._apply_theme_to_children(child, t)
            elif widget_class == 'Labelframe':
                child.configure(
                    bg=t['card_bg'], fg=t['fg'],
                    highlightbackground=t['border'], highlightcolor=t['border'], highlightthickness=1
                )
                self._apply_theme_to_children(child, t)
            elif widget_class == 'Label':
                child.configure(bg=t['card_bg'], fg=t['fg'])
            elif widget_class in ('Checkbutton', 'Radiobutton'):
                child.configure(bg=t['card_bg'], fg=t['fg'],
                              selectcolor=t['bg_tertiary'],
                              activebackground=t['card_bg'], activeforeground=t['fg'])
            elif widget_class == 'Entry':
                child.configure(bg=t['input_bg'], fg=t['input_fg'],
                              insertbackground=t['fg'])
            elif widget_class == 'Button':
                child.configure(bg=t['button_bg'], fg=t['button_fg'],
                              activebackground=t['button_hover'])
    
    def browse_file(self, video_num: int):
        """Browse for video file"""
        filename = filedialog.askopenfilename(
            title=f"Select Video {video_num}",
            filetypes=[
                (_VIDEO_FILES_LABEL, "*.mkv *.mp4 *.avi *.mov *.m2ts *.ts *.webm *.wmv *.flv"),
                ("MKV files", "*.mkv"),
                ("MP4 files", "*.mp4"),
                (_ALL_FILES_LABEL, "*.*")
            ]
        )
        if filename:
            if video_num == 1:
                self.video1_path.set(filename)
                self.load_thumbnails(filename, 1)
            else:
                self.video2_path.set(filename)
                self.load_thumbnails(filename, 2)
    
    def validate_inputs(self) -> bool:
        """Validate input files"""
        video1 = self.video1_path.get()
        video2 = self.video2_path.get()
        
        if not video1 or not video2:
            messagebox.showwarning(
                "Missing Files",
                "Please select both video files!"
            )
            return False
        
        try:
            validate_video_file(Path(video1), check_readable=False)
            validate_video_file(Path(video2), check_readable=False)
        except VideoValidationError as e:
            messagebox.showerror("Validation Error", str(e))
            return False
        except Exception as e:
            messagebox.showerror("Error", f"Unexpected error: {e}")
            return False
        
        return True
    
    def _install_override_tracking(self) -> None:
        """Remember which option checkboxes the user changed by hand.

        get_config() uses this so a preset's values are not silently overwritten by
        checkbox defaults the user never touched.
        """
        self._user_overrides = set()
        self._tracking_paused = False
        for key, var in (
            ('smart_sampling', self.smart_sampling_var),
            ('video_alignment', self.video_alignment_var),
            ('neural_iqa', self.neural_iqa_var),
            ('gpu', self.gpu_enabled_var),
            ('cache', self.cache_enabled_var),
            ('same_source', self.same_source_var),
            ('html_report', self.generate_html_var),
            ('adaptive_sampling', self.adaptive_sampling_var),
            ('precision_mode', self.precision_mode_var),
        ):
            var.trace_add('write', lambda *_a, _k=key: self._mark_user_override(_k))

    def _mark_user_override(self, key: str) -> None:
        """Record an explicit user change to an option (ignored for programmatic sets)."""
        if getattr(self, '_tracking_paused', False):
            return
        if not hasattr(self, '_user_overrides'):
            self._user_overrides = set()
        self._user_overrides.add(key)

    @staticmethod
    def _preset_config(mode: str) -> VideoAnalysisConfig:
        """The configuration a preset stands for."""
        if mode == "ultra_fast":
            return get_ultra_fast_config()
        if mode == "fast":
            return get_fast_config()
        if mode == "accurate":
            return get_accurate_config()
        if mode == "same_source":
            return get_same_source_config()
        return VideoAnalysisConfig()  # default / Balanced

    def get_config(self) -> VideoAnalysisConfig:
        """Get configuration based on selected options"""
        mode = self.mode_var.get()
        
        # Get base config based on mode
        config = self._preset_config(mode)
        
        # Apply user options. A preset (ultra_fast, fast, ...) owns the options it sets
        # (e.g. ultra_fast => smart sampling OFF, which is what routes the run to the fast
        # comparator); a checkbox only overrides the preset if the user explicitly changed
        # it after choosing that preset. With no preset ("default"), every checkbox applies.
        overrides = getattr(self, '_user_overrides', set())
        for key, attr, var in (
            ('smart_sampling', 'enable_smart_sampling', self.smart_sampling_var),
            ('video_alignment', 'enable_video_alignment', self.video_alignment_var),
            ('neural_iqa', 'enable_neural_iqa_tiebreaker', self.neural_iqa_var),
            ('gpu', 'enable_gpu', self.gpu_enabled_var),
            ('cache', 'cache_enabled', self.cache_enabled_var),
            ('same_source', 'same_source_mode', self.same_source_var),
            ('html_report', 'generate_html_report', self.generate_html_var),
            ('adaptive_sampling', 'enable_adaptive_sampling', self.adaptive_sampling_var),
            ('precision_mode', 'precision_mode', self.precision_mode_var),
        ):
            if mode == "default" or key in overrides:
                setattr(config, attr, var.get())
        
        # Set sample count from slider
        config.sample_count = self.pairs_var.get()
        
        return config
    
    def start_comparison(self):
        """Start comparison"""
        with self._running_lock:
            if self.is_running:
                messagebox.showinfo(
                    "Already Running",
                    "A comparison is already in progress!"
                )
                return
            
            if not self.validate_inputs():
                return
            
            # Clear results
            self.results_text.delete(1.0, tk.END)
            self.progress_bar.reset()
            self.cache_stats_label.config(text="")

            # Snapshot every Tk-variable-backed input HERE, on the main thread. The worker
            # used to call self.get_config() / self.video1_path.get() itself, i.e. it read
            # Tk variables from a non-GUI thread.
            run_config = self.get_config()
            run_video1 = self.video1_path.get()
            run_video2 = self.video2_path.get()

            # Update UI - mark as running while holding the lock
            self.is_running = True
        self.compare_btn.set_enabled(False)
        self.stop_btn.set_enabled(True)
        self.report_btn.set_enabled(False)
        self.status_label.config(text="🔄 Running analysis...", fg=self.theme.get('warning'))
        
        # Reset stop event
        self.stop_event.clear()
        
        # Show start message
        self._append_header("COMPARISON STARTED")
        mode_name = self.mode_var.get().replace("_", " ").title()
        self.append_text(f"Mode: {mode_name}\n", "info")
        self.append_text(f"Video 1: {Path(self.video1_path.get()).name}\n", "muted")
        self.append_text(f"Video 2: {Path(self.video2_path.get()).name}\n\n", "muted")
        
        # Start thread
        self.comparison_thread = threading.Thread(
            target=self.run_comparison,
            args=(run_config, run_video1, run_video2),
            daemon=True
        )
        self.comparison_thread.start()

    def start_magnet_compare(self):
        """Start comparison via magnet links (API)."""
        with self._running_lock:
            if self.is_running:
                messagebox.showinfo(
                    "Already Running",
                    "A comparison is already in progress!"
                )
                return
            if not self.magnet1_var.get().strip() or not self.magnet2_var.get().strip():
                messagebox.showwarning("Missing Magnets", "Please enter both magnet links.")
                return
            self.is_running = True

        self.compare_btn.set_enabled(False)
        self.stop_btn.set_enabled(True)
        self.report_btn.set_enabled(False)
        self.status_label.config(text="🔄 Running magnet comparison...", fg=self.theme.get('warning'))
        self.stop_event.clear()

        self._append_header("MAGNET COMPARISON STARTED")
        self.append_text("Mode: Magnet API\n", "info")
        self.append_text("Streaming torrents for precision comparison...\n\n", "muted")

        # Tk variables are read here on the main thread and passed in as plain values.
        self.comparison_thread = threading.Thread(
            target=self.run_magnet_comparison,
            args=(self.api_url_var.get(), self.api_key_var.get(),
                  self.magnet1_var.get(), self.magnet2_var.get()),
            daemon=True
        )
        self.comparison_thread.start()

    def run_magnet_comparison(self, api_url=None, api_key=None, magnet1=None, magnet2=None):
        self._active_response = None
        try:
            import requests
            import json as _json

            # Fallbacks keep direct callers working; the GUI passes main-thread snapshots.
            api_url = self.api_url_var.get() if api_url is None else api_url
            api_key = self.api_key_var.get() if api_key is None else api_key
            magnet1 = self.magnet1_var.get() if magnet1 is None else magnet1
            magnet2 = self.magnet2_var.get() if magnet2 is None else magnet2

            url = api_url.rstrip("/") + "/compare_stream"
            headers = {}
            if api_key.strip():
                headers["X-API-Key"] = api_key.strip()

            payload = {
                "magnet1": magnet1.strip(),
                "magnet2": magnet2.strip(),
            }

            with requests.post(url, headers=headers, json=payload, stream=True, timeout=(10, None)) as resp:
                # Remember the live response so stop_comparison() can close it from the
                # GUI thread - iter_lines() blocks indefinitely between server events.
                self._active_response = resp
                if resp.status_code != 200:
                    raise RuntimeError(f"API error: {resp.status_code} {resp.text}")
                for line in resp.iter_lines(decode_unicode=True):
                    if self.stop_event.is_set():
                        _safe_after(self.root, 0, lambda: self.finish_comparison(stopped=True))
                        return
                    if not line or not line.startswith("data: "):
                        continue
                    data = line[6:]
                    evt = _json.loads(data)
                    if evt.get("type") == "progress":
                        pct = evt.get("percent", 0)
                        msg = evt.get("message", "")
                        _safe_after(self.root, 0, lambda p=pct, m=msg: self.progress_bar.set_progress(p, m))
                    elif evt.get("type") == "result":
                        result = evt
                        _safe_after(self.root, 0, lambda r=result: self._finish_magnet_result(r))
                        return
                    elif evt.get("type") == "error":
                        raise RuntimeError(evt.get("message", "Unknown error"))
            # The server closed the stream without ever sending a result or an error
            # (crash / proxy timeout). This used to return silently and leave the GUI
            # stuck in the "running" state with the Stop button disabled-looking forever.
            raise RuntimeError("the API closed the connection before sending a result")
        except Exception as e:
            if self.stop_event.is_set():
                # Closing the response to honour Stop surfaces here as a connection error.
                _safe_after(self.root, 0, lambda: self.finish_comparison(stopped=True))
            else:
                msg = f"Magnet API error: {e}"
                _safe_after(self.root, 0, lambda m=msg: self.display_error(m))
        finally:
            self._active_response = None

    def _finish_magnet_result(self, result: dict):
        self.append_text("\n✅ Magnet comparison finished.\n", "info")
        self.append_text(f"Winner: {result.get('winner', 'N/A')}\n", "winner")
        self.append_text(
            f"Reports:\n  {result.get('report_json')}\n  {result.get('report_text')}\n  {result.get('report_html')}\n\n",
            "muted"
        )
        self.status_label.config(text="✅ Complete", fg=self.theme.get('success'))
        self.report_btn.set_enabled(True)
        with self._running_lock:
            self.is_running = False
    
    def run_comparison(self, config=None, video1=None, video2=None):
        """Run comparison in background thread.

        ``config`` / ``video1`` / ``video2`` are snapshots taken on the GUI thread by
        start_comparison(); the fallbacks below only exist for direct callers.
        """
        start_time = time.time()

        try:
            if config is None:
                config = self.get_config()
            if video1 is None:
                video1 = self.video1_path.get()
            if video2 is None:
                video2 = self.video2_path.get()

            # Create comparator with progress callback. cancel_event lets the Stop button
            # abort the analysis at its next checkpoint instead of letting it run on in
            # the background (burning GPU/CPU) until it finishes.
            comparator = MovieVideoComparator(
                video1_path=video1,
                video2_path=video2,
                config=config,
                progress_callback=self._progress_callback,
                cancel_event=self.stop_event
            )

            if self.stop_event.is_set():
                _safe_after(self.root, 0, lambda: self.finish_comparison(stopped=True))
                return

            # Run comparison
            results = comparator.compare_videos()

            if self.stop_event.is_set():
                _safe_after(self.root, 0, lambda: self.finish_comparison(stopped=True))
                return

            # Plan the best-of-breed remux (measures audio, picks video from the
            # winner) before saving, so the plan lands in the JSON/text reports and
            # in the results panel below. print_report=False: the CLI prints to
            # stdout, but here display_results() renders it into the GUI panel.
            try:
                comparator.generate_remux_plan(print_report=False)
            except Exception as exc:
                print(f"⚠ Remux planning failed: {exc}")

            if self.stop_event.is_set():
                _safe_after(self.root, 0, lambda: self.finish_comparison(stopped=True))
                return

            # Save reports
            comparator.save_report()
            comparator.generate_text_report()
            
            # Get cache statistics
            cache_stats = getattr(comparator, '_last_cache_stats', None)
            
            # Store results
            self.last_results = results
            
            # Calculate elapsed time
            elapsed = time.time() - start_time
            
            # Display results in main thread
            _safe_after(self.root, 0, lambda: self.display_results(results, elapsed, cache_stats))

        except ComparisonCancelled:
            _safe_after(self.root, 0, lambda: self.finish_comparison(stopped=True))
        except Exception as e:
            import traceback
            error_msg = f"Error: {str(e)}\n\n{traceback.format_exc()}"
            _safe_after(self.root, 0, lambda: self.display_error(error_msg))
    
    def _progress_callback(self, percentage: float, message: str):
        """Callback for progress updates from comparator"""
        if not self.stop_event.is_set():
            _safe_after(self.root, 0, lambda: self.progress_bar.set_progress(percentage, message))
    
    def stop_comparison(self):
        """Stop comparison"""
        if self.is_running:
            self.stop_event.set()
            self.status_label.config(text="⏹ Stopping...", fg=self.theme.get('warning'))
            self.stop_btn.set_enabled(False)
            self.append_text("\n⏹ Stopping comparison...\n", "error")
            # A magnet comparison blocks on a network read between server events; close
            # the live response so that read returns and the worker can observe Stop.
            response = getattr(self, '_active_response', None)
            if response is not None:
                try:
                    response.close()
                except Exception:
                    pass
    
    def process_queues(self):
        """Process message queues"""
        try:
            while not self.message_queue.empty():
                message = self.message_queue.get_nowait()
                self.append_text(message + "\n")
        except queue.Empty:
            pass
        
        self.root.after(100, self.process_queues)
    
    def _append_header(self, text: str):
        """Append header text"""
        self.results_text.insert(tk.END, "\n" + "═" * 60 + "\n", "header")
        self.results_text.insert(tk.END, f"  {text}\n", "header")
        self.results_text.insert(tk.END, "═" * 60 + "\n\n", "header")
        self.results_text.see(tk.END)
    
    def append_text(self, text: str, tag: str = None):
        """Append text to results area"""
        if tag:
            self.results_text.insert(tk.END, text, tag)
        else:
            self.results_text.insert(tk.END, text)
        self.results_text.see(tk.END)
        self.results_text.update_idletasks()
    
    def _display_winner_announcement(self, results: dict):
        """Display the winner/result classification announcement."""
        winner = results['comparison']['winner']
        classification = results['comparison'].get('classification', 'tie')

        if classification == 'equivalence':
            self.append_text("⚖️ RESULT: Videos are Functionally Equivalent\n\n", "info")
        elif classification == 'soft_preference':
            if winner in ('video1', 'video2'):
                label = "Video 1" if winner == 'video1' else "Video 2"
                self.append_text(f"🔍 SOFT PREFERENCE: {label}\n\n", "info")
            else:
                self.append_text(_TIE_RESULT_TEXT, "info")
        else:
            if winner in ('video1', 'video2'):
                label = "Video 1" if winner == 'video1' else "Video 2"
                self.append_text(f"🏆 WINNER: {label}\n\n", "winner")
            else:
                self.append_text(_TIE_RESULT_TEXT, "info")

    def _display_enhanced_scores(self, results: dict, elapsed_time: float):
        """Display enhanced mode scores and breakdown."""
        comp = results['comparison']
        confidence = comp.get('confidence', 'N/A')
        summary = comp.get('summary', '')
        v1_enh = ((results.get('video1', {}) or {}).get('metadata', {}) or {}).get('enhanced', {}) or {}
        v2_enh = ((results.get('video2', {}) or {}).get('metadata', {}) or {}).get('enhanced', {}) or {}

        axis_results = comp.get('axis_results') or []
        if axis_results:
            # The result's own active-axis average (an axis marked not compared counts nowhere).
            if 'axis_avg_score_v1' in comp:
                v1_avg, v2_avg = comp.get('axis_avg_score_v1'), comp.get('axis_avg_score_v2')
            else:
                rows = [a for a in axis_results if a.get('active', True) is not False]
                v1_avg = sum(a.get('score_v1', 0) for a in rows) / len(rows) if rows else None
                v2_avg = sum(a.get('score_v2', 0) for a in rows) / len(rows) if rows else None
            self.append_text("📊 Axis Avg Scores:\n", "info")
            self.append_text(f"   Video 1: {_score_text(v1_avg)}\n")
            self.append_text(f"   Video 2: {_score_text(v2_avg)}\n\n")
        else:
            self.append_text("📊 Weighted Quality Scores:\n", "info")
            self.append_text(f"   Video 1: {_score_text(comp.get('video1_score'))}\n")
            self.append_text(f"   Video 2: {_score_text(comp.get('video2_score'))}\n\n")

        self.append_text("📈 Metrics Won:\n", "info")
        self.append_text(f"   Video 1: {comp.get('video1_wins', 0)} metrics\n")
        self.append_text(f"   Video 2: {comp.get('video2_wins', 0)} metrics\n")
        self.append_text(f"   Ties: {comp.get('ties', 0)}\n\n")

        self.append_text(f"🎞 Analysis: {comp.get('frames_compared', 30)} frames at FULL RESOLUTION\n")
        conf_value = _score_value(comp.get('confidence_score'))
        conf_text = "not recorded" if conf_value is None else f"{conf_value:.0f}%"
        self.append_text(f"🎯 Confidence: {conf_text} ({confidence})\n")
        self.append_text(f"⏱ Time: {format_time(elapsed_time)}\n\n")

        if v1_enh or v2_enh:
            self.append_text("🔊 Audio Metadata:\n", "info")
            self.append_text(
                f"   Video 1: {_audio_label(v1_enh)}\n",
                "muted",
            )
            self.append_text(
                f"   Video 2: {_audio_label(v2_enh)}\n\n",
                "muted",
            )

        alignment_conf = comp.get('alignment_confidence')
        sample_adequacy = comp.get('sample_adequacy', {})
        notes = comp.get('confidence_notes', [])
        if alignment_conf is not None or sample_adequacy or notes:
            self.append_text("🎯 Precision Context:\n", "info")
            if alignment_conf is not None:
                self.append_text(f"   Alignment confidence: {alignment_conf:.0%}\n", "muted")
            if sample_adequacy:
                self.append_text(
                    f"   Sampling adequacy: {sample_adequacy.get('adequacy', 'N/A')} "
                    f"(samples/hr: {sample_adequacy.get('samples_per_hour', 'N/A')}, "
                    f"target: {sample_adequacy.get('target_samples_per_hour', 'N/A')})\n",
                    "muted"
                )
            for note in notes:
                self.append_text(f"   - {note}\n", "muted")
            self.append_text("\n")

        self._display_axis_results(comp)

        if summary:
            self.append_text(f"{summary}\n\n", "winner")
        elif 'summary' in comp:
            self.append_text(f"{comp['summary']}\n\n", "winner")

    def _display_axis_results(self, comp: dict):
        """Display AXIS-based scoring results if available."""
        axis_results = comp.get('axis_results')
        if not axis_results:
            return
        self.append_text("📋 Axis-Based Scoring Results:\n", "info")
        for axis in axis_results:
            name = axis.get('display_name', axis.get('name', 'Unknown'))
            w = axis.get('winner', 'tie')
            icon = {"video1": "V1 🏆", "video2": "V2 🏆"}.get(w, "TIE =")
            self.append_text(f"   {name}: V1={axis.get('score_v1', 0):.1f}, V2={axis.get('score_v2', 0):.1f} → {icon}\n", "muted")
        self.append_text("\n")

    def _display_fast_mode_scores(self, results: dict, elapsed_time: float):
        """Display fast mode wins breakdown."""
        comp = results['comparison']
        self.append_text("📊 Metrics Won:\n", "info")
        self.append_text(f"   Video 1: {comp.get('video1_wins', 0)}/12 metrics\n")
        self.append_text(f"   Video 2: {comp.get('video2_wins', 0)}/12 metrics\n")
        self.append_text(f"   Ties: {comp.get('ties', 0)}\n\n")
        self.append_text(f"🎞 Frames Compared: {comp.get('frames_compared', 25)}\n")
        self.append_text(f"🎯 Confidence: {comp.get('confidence', 'N/A')}\n")
        self.append_text(f"⏱ Time: {format_time(elapsed_time)}\n\n")

    def _display_legacy_scores(self, results: dict, elapsed_time: float):
        """Display legacy mode scores."""
        self.append_text("📊 Scores:\n", "info")
        self.append_text(f"   Video 1: {results.get('video1', {}).get('total_score', 0):.1f}/100\n")
        self.append_text(f"   Video 2: {results.get('video2', {}).get('total_score', 0):.1f}/100\n\n")
        self.append_text(f"🎯 Confidence: {results['comparison'].get('confidence', 'N/A')}\n")
        self.append_text(f"⏱ Time: {format_time(elapsed_time)}\n\n")

    def _display_per_metric_breakdown(self, results: dict):
        """Display per-metric category winners."""
        category_winners = results['comparison'].get('category_winners')
        if not category_winners:
            return
        self.append_text("📋 Per-Metric Results:\n", "info")
        for category, winner_info in category_winners.items():
            cat_name = category.replace('_', ' ').title()
            if isinstance(winner_info, dict):
                cat_winner = winner_info.get('winner', 'tie')
                margin = winner_info.get('margin_percent', 0)
                indicator = {"video1": "✓ V1", "video2": "✓ V2"}.get(cat_winner, "  =")
                self.append_text(f"   {indicator} {cat_name}", "muted")
                self.append_text(f" (+{margin:.1f}%)\n" if margin > 0 else "\n", "muted")
            else:
                self.append_text(f"   {cat_name}: {str(winner_info).title()}\n", "muted")
        self.append_text("\n")

    def _display_audio_comparison(self, results: dict):
        """Per-track audio comparison measured from the decoded signal."""
        try:
            from audio_analyzer import audio_comparison_lines
            lines = audio_comparison_lines(results.get('audio_comparison'))
        except Exception:
            lines = []
        if not lines:
            return
        self._append_header("AUDIO COMPARISON")
        for line in lines:
            tag = "winner" if line.startswith("Audio verdict") else ("error" if "defects:" in line and "none found" not in line else "muted")
            self.append_text(f"  {line}\n", tag)
        self.append_text("\n", "muted")

    def _display_remux_plan(self, results: dict):
        """
        Display the best-of-breed remux plan, if one was computed.

        The plan picks video from whichever file won the comparison and audio from
        whichever file measures best per language - so when they differ, this is the
        exact command to combine them losslessly instead of settling for one file's
        weaker track.
        """
        plan = results.get('remux_plan')
        if not plan:
            return

        self._append_header("BEST-OF-BREED REMUX PLAN")

        if not plan.get('needed'):
            self.append_text(f"ℹ {plan.get('skip_reason', 'No remux needed.')}\n\n", "info")
            return

        for line in plan.get('explanation') or []:
            self.append_text(f"  {line}\n", "muted")

        safe = plan.get('safe')
        # Only 'header', 'winner', 'error', 'info', 'muted' are configured on this
        # Text widget (see tag_configure calls) - 'success'/'warning' don't exist and
        # would silently render unstyled, defeating the point of flagging UNSAFE.
        status_tag = "winner" if safe else "error"
        status_text = "SAFE - verified frame-compatible" if safe else "UNSAFE - do not run"
        self.append_text(f"\n  Status: {status_text}\n", status_tag)

        for warning in plan.get('warnings') or []:
            self.append_text(f"  ! {warning}\n", "error")

        if safe and plan.get('ffmpeg_command'):
            self.append_text("\n  Command (lossless stream copy) - PowerShell:\n", "info")
            self.append_text(f"    {plan['ffmpeg_command']}\n", "muted")
            cmd_form = plan.get('ffmpeg_command_cmd')
            if cmd_form and cmd_form != plan['ffmpeg_command']:
                self.append_text("\n  Same command for cmd.exe:\n", "info")
                self.append_text(f"    {cmd_form}\n", "muted")
            if plan.get('command_note'):
                self.append_text(f"    ({plan['command_note']})\n", "muted")
            self.append_text("\n  Verify afterwards:\n", "info")
            self.append_text(f"    {plan.get('verify_command', '')}\n", "muted")
        self.append_text("\n", "muted")

    def _display_cache_stats(self, cache_stats):
        """Display cache statistics."""
        if not cache_stats:
            return
        speedup = max(1, cache_stats.cache_hits) / max(1, cache_stats.frames_cached) if cache_stats.frames_cached > 0 else 1
        memory_mb = cache_stats.frames_cached * 3
        stats_text = (
            f"💾 Frame Cache: {cache_stats.cache_hits} hits | "
            f"Time saved: ~{cache_stats.read_time_seconds * (speedup - 1):.1f}s | "
            f"Memory: {memory_mb} MB"
        )
        self.cache_stats_label.config(text=stats_text)
        self.append_text(f"{stats_text}\n\n", "muted")

    def display_results(self, results: dict, elapsed_time: float, cache_stats=None):
        """Display comparison results"""
        self._append_header("COMPARISON COMPLETE")

        self._display_winner_announcement(results)

        is_enhanced = results.get('enhanced_comparison', False)
        is_fast_mode = results.get('fast_comparison', False)

        if is_enhanced:
            self._display_enhanced_scores(results, elapsed_time)
        elif is_fast_mode:
            self._display_fast_mode_scores(results, elapsed_time)
        else:
            self._display_legacy_scores(results, elapsed_time)

        self._display_per_metric_breakdown(results)
        self._display_cache_stats(cache_stats)
        self._display_audio_comparison(results)
        self._display_remux_plan(results)

        # Reports
        self.append_text("📁 Reports saved:\n", "info")
        self.append_text("   • comparison_report.json\n", "muted")
        self.append_text("   • comparison_report.txt\n", "muted")
        if self.generate_html_var.get():
            self.append_text("   • comparison_report.html\n", "muted")
        
        self.finish_comparison(stopped=False, elapsed=elapsed_time)
    
    def display_error(self, error_msg: str):
        """Display error message"""
        self._append_header("ERROR")
        self.append_text(f"{error_msg}\n", "error")
        self.finish_comparison(stopped=False, error=True)
    
    def finish_comparison(self, stopped: bool = False, error: bool = False, elapsed: float = 0):
        """Finish comparison and reset UI"""
        with self._running_lock:
            self.is_running = False
        self.compare_btn.set_enabled(True)
        self.stop_btn.set_enabled(False)
        self.report_btn.set_enabled(not error and not stopped and self.generate_html_var.get())
        
        if stopped:
            self.status_label.config(text="⏹ Stopped by user", fg=self.theme.get('warning'))
            self.progress_bar.set_progress(0, "Stopped")
        elif error:
            self.status_label.config(text="❌ Error occurred", fg=self.theme.get('error'))
            self.progress_bar.set_progress(0, "Error")
        else:
            self.status_label.config(
                text=f"✅ Complete in {format_time(elapsed)}",
                fg=self.theme.get('success')
            )
            self.progress_bar.set_progress(100, "Complete")
    
    def load_thumbnails(self, video_path: str, video_num: int):
        """Load thumbnails in background thread"""
        normalized_path = str(Path(video_path).resolve())
        current_path = self._thumbnail_paths.get(video_num)
        if current_path == normalized_path and not self._thumbnail_loading.get(video_num) and (
            (video_num == 1 and self.video1_thumbnails) or (video_num == 2 and self.video2_thumbnails)
        ):
            return
        if self._thumbnail_loading.get(video_num) and current_path == normalized_path:
            return
        self._thumbnail_paths[video_num] = normalized_path
        self._thumbnail_loading[video_num] = True
        thread = threading.Thread(
            target=self._load_thumbnails_worker,
            args=(video_path, video_num),
            daemon=True
        )
        thread.start()
    
    def _load_thumbnails_worker(self, video_path: str, video_num: int):
        """Worker thread for loading thumbnails - LARGER for new GUI"""
        normalized_path = str(Path(video_path).resolve())
        try:
            # Show loading state
            _safe_after(self.root, 0, lambda: self._show_thumbnail_loading(video_num))
            
            # Extract with FFmpeg (fast) or OpenCV fallback
            # Larger thumbnails for better visibility
            thumbnails_b64 = self.frame_extractor.extract_thumbnails(
                Path(video_path),
                num_thumbnails=3,
                size=(480, 270),  # Larger 16:9 thumbnails
                timeout=10.0
            )
            
            # Check if we got any thumbnails
            if thumbnails_b64:
                if self._thumbnail_paths.get(video_num) == normalized_path:
                    _safe_after(self.root, 0, lambda: self._display_thumbnails(thumbnails_b64, video_num))
            else:
                print(f"No thumbnails extracted for Video {video_num}")
                if self._thumbnail_paths.get(video_num) == normalized_path:
                    _safe_after(self.root, 0, lambda: self._show_thumbnail_error(video_num))
                
        except Exception as e:
            print(f"Error loading thumbnails: {e}")
            import traceback
            traceback.print_exc()
            if self._thumbnail_paths.get(video_num) == normalized_path:
                _safe_after(self.root, 0, lambda: self._show_thumbnail_error(video_num))
        finally:
            if self._thumbnail_paths.get(video_num) == normalized_path:
                self._thumbnail_loading[video_num] = False
    
    def _show_thumbnail_loading(self, video_num: int):
        """Show loading state in thumbnail labels"""
        labels = self.thumbnail_labels_v1 if video_num == 1 else self.thumbnail_labels_v2
        for label in labels:
            label.config(text="⏳", font=(_FONT_FAMILY, 20), image="")
        self.thumbnail_raw_images[video_num] = []
    
    def _display_thumbnails(self, thumbnails_b64: list, video_num: int):
        """Display thumbnails in GUI"""
        try:
            raw_images = []
            for i, thumb_b64 in enumerate(thumbnails_b64):
                if i >= 3:
                    break
                if ',' in thumb_b64:
                    img_data = base64.b64decode(thumb_b64.split(',')[1])
                else:
                    img_data = base64.b64decode(thumb_b64)
                img = Image.open(io.BytesIO(img_data)).convert("RGB")
                img.load()
                raw_images.append(img)
            self.thumbnail_raw_images[video_num] = raw_images
            self._render_thumbnails(video_num)
        except Exception as e:
            print(f"Error displaying thumbnails: {e}")
            self._show_thumbnail_error(video_num)
    
    def _show_thumbnail_error(self, video_num: int):
        """Show error in thumbnail labels"""
        labels = self.thumbnail_labels_v1 if video_num == 1 else self.thumbnail_labels_v2
        for label in labels:
            label.config(text="⚠️", font=(_FONT_FAMILY, 20), image="")
        self.thumbnail_raw_images[video_num] = []

    def _on_thumbnail_row_resize(self, video_num: int, row_width: int):
        """Resize thumbnail cards to evenly fill the row while preserving 16:9."""
        if row_width <= 0:
            return
        # 3 cells with padx=8 on each side -> 48 px reserved for horizontal padding.
        target_w = max(300, min(430, int((row_width - 48) / 3)))
        target_h = int(target_w * 9 / 16)
        old_w, old_h = self.thumbnail_size[video_num]
        if abs(target_w - old_w) < 2 and abs(target_h - old_h) < 2:
            return
        self.thumbnail_size[video_num] = (target_w, target_h)
        for cell in self.thumbnail_cells[video_num]:
            cell.configure(width=target_w, height=target_h)
        self._render_thumbnails(video_num)

    def _render_thumbnails(self, video_num: int):
        """Render raw thumbnail images into UI cards with stable size/aspect."""
        labels = self.thumbnail_labels_v1 if video_num == 1 else self.thumbnail_labels_v2
        storage = self.video1_thumbnails if video_num == 1 else self.video2_thumbnails
        raw_images = self.thumbnail_raw_images.get(video_num, [])
        thumb_w, thumb_h = self.thumbnail_size[video_num]
        storage.clear()

        for i, label in enumerate(labels):
            if i < len(raw_images):
                fitted = ImageOps.pad(
                    raw_images[i],
                    (thumb_w, thumb_h),
                    method=self._thumb_resample,
                    color=(0, 0, 0)
                )
                photo = ImageTk.PhotoImage(fitted)
                storage.append(photo)
                label.config(image=photo, text="")
            else:
                label.config(image="", text="🎬", font=(_FONT_FAMILY, 36))
    
    def open_html_report(self):
        """Open HTML report in browser"""
        config = self.get_config()
        html_path = Path(config.output_html)
        
        if html_path.exists():
            import shutil
            import tempfile
            
            # Copy to temp with timestamp to avoid browser caching
            timestamp = int(time.time())
            temp_dir = tempfile.gettempdir()
            temp_path = Path(temp_dir) / f"comparison_report_{timestamp}.html"
            
            try:
                shutil.copy2(html_path, temp_path)
                webbrowser.open(temp_path.absolute().as_uri())
            except Exception as e:
                print(f"Error opening report: {e}")
                webbrowser.open(html_path.absolute().as_uri())
        else:
            messagebox.showwarning(
                "Report Not Found",
                "HTML report not found. Please run a comparison first."
            )
    
    def launch_viewer(self):
        """Launch the synchronized side-by-side video viewer"""
        try:
            from sync_viewer import SynchronizedViewer
            
            v1 = self.video1_path.get() if self.video1_path.get() else None
            v2 = self.video2_path.get() if self.video2_path.get() else None
            
            viewer = SynchronizedViewer(self.root, v1, v2)
            viewer.focus_set()
            
        except ImportError as e:
            messagebox.showerror(
                "Module Error",
                f"Could not load sync_viewer module: {e}"
            )
        except Exception as e:
            messagebox.showerror(
                "Error",
                f"Failed to launch viewer: {e}"
            )
    
    def open_vmaf_dialog(self):
        """Open VMAF comparison dialog for reference-based quality measurement"""
        VMAFComparisonDialog(self.root, self.theme, self.get_config(), self.pairs_var.get())

    def open_magnet_dialog(self):
        """Open popup dialog for magnet-link comparison."""
        MagnetCompareDialog(self)
    
    def open_roundrobin_dialog(self):
        """Open round-robin comparison dialog for N-way video comparison"""
        RoundRobinComparisonDialog(self.root, self.theme, self.get_config(), self.pairs_var.get())
    
    def on_closing(self):
        """Handle window close"""
        if self.is_running:
            if messagebox.askokcancel(
                "Quit",
                "A comparison is in progress. Stop and quit?"
            ):
                self.stop_event.set()
                self.root.after(500, self.root.destroy)
        else:
            self.root.destroy()


# ==================== MAIN ENTRY POINT ====================

def launch_gui():
    """Launch the GUI application"""
    root = tk.Tk()
    
    # Create app
    _app = VideoComparatorGUI(root)
    
    # Start main loop
    root.mainloop()


if __name__ == '__main__':
    print("🎬 Launching 4K Video Comparator Pro...")
    launch_gui()
