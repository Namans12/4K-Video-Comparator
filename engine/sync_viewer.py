"""
Synchronized Video Playback Viewer
==================================
Side-by-side video comparison with synchronized playback:
- Dual video display
- Synchronized scrubbing
- Frame-by-frame navigation
- Zoom and pan
- Quality difference overlay
"""

import runtime_bootstrap  # noqa: F401  (MUST be first: loads torch before numpy/cv2/scipy)
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# Suppress OpenCV/FFmpeg chatter in viewer path
os.environ.setdefault('OPENCV_FFMPEG_LOGLEVEL', '-8')
os.environ.setdefault('OPENCV_LOG_LEVEL', 'ERROR')

import cv2
import numpy as np
from PIL import Image, ImageTk
import threading
import time
from dataclasses import dataclass
from typing import Optional, Callable
from pathlib import Path
from collections import OrderedDict

try:
    if hasattr(cv2, "setLogLevel"):
        cv2.setLogLevel(0)
except Exception:
    pass

# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class VideoState:
    """State of a video player"""
    path: str = ""
    cap: Optional[cv2.VideoCapture] = None
    total_frames: int = 0
    fps: float = 24.0
    frame_time: float = 1.0 / 24.0
    current_frame: int = 0
    current_time_s: float = 0.0
    width: int = 0
    height: int = 0
    duration: float = 0.0
    is_loaded: bool = False
    last_decode_ok: bool = False


@dataclass
class SyncFrameMatch:
    """Match result for mapping a target timestamp to nearest frame."""
    target_time_s: float = 0.0
    frame_idx: int = 0
    frame_time_s: float = 0.0
    time_error_ms: float = 0.0
    ok: bool = False


@dataclass
class ViewerConfig:
    """Configuration for the viewer"""
    window_width: int = 1600
    window_height: int = 900
    video_width: int = 720
    video_height: int = 405
    playback_speed: float = 1.0
    show_frame_diff: bool = False
    zoom_level: float = 1.0
    sync_enabled: bool = True


# =============================================================================
# DUAL VIDEO CANVAS
# =============================================================================

class DualVideoCanvas(ttk.Frame):
    """Canvas for displaying two videos side by side"""
    
    def __init__(self, parent, config: ViewerConfig):
        super().__init__(parent)
        self.viewer_config = config  # Renamed to avoid shadowing Tkinter's config method
        self.geometry_mode = "pixel_exact"  # pixel_exact | letterbox_fit
        
        self._setup_ui()
        self._photo1: Optional[ImageTk.PhotoImage] = None
        self._photo2: Optional[ImageTk.PhotoImage] = None
        self._diff_photo: Optional[ImageTk.PhotoImage] = None
    
    def _setup_ui(self):
        """Setup the canvas UI"""
        # Main container with video row and difference row
        self.main_container = ttk.Frame(self)
        self.main_container.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Top row: Side-by-side videos
        self.video_row = ttk.Frame(self.main_container)
        self.video_row.pack(fill=tk.BOTH, expand=True)
        
        # Video 1 frame
        self.frame1 = ttk.LabelFrame(self.video_row, text="Video 1")
        self.frame1.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2)
        
        self.canvas1 = tk.Canvas(
            self.frame1,
            width=self.viewer_config.video_width,
            height=self.viewer_config.video_height,
            bg='black'
        )
        self.canvas1.pack(fill=tk.BOTH, expand=True)
        
        # Video 2 frame
        self.frame2 = ttk.LabelFrame(self.video_row, text="Video 2")
        self.frame2.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2)
        
        self.canvas2 = tk.Canvas(
            self.frame2,
            width=self.viewer_config.video_width,
            height=self.viewer_config.video_height,
            bg='black'
        )
        self.canvas2.pack(fill=tk.BOTH, expand=True)
        
        # Bottom row: Enhanced difference view (hidden by default)
        self.diff_container = ttk.Frame(self.main_container)
        
        # Difference controls
        self.diff_controls = ttk.Frame(self.diff_container)
        self.diff_controls.pack(fill=tk.X, pady=2)
        
        ttk.Label(self.diff_controls, text="Diff Mode:").pack(side=tk.LEFT, padx=5)
        
        self.diff_mode_var = tk.StringVar(value="slider")
        modes = [("Heatmap", "heatmap"), ("Side-by-Side", "sidebyside"),
                 ("Overlay", "overlay"), ("Slider", "slider"),
                 ("Edges", "edges")]
        for text, mode in modes:
            ttk.Radiobutton(
                self.diff_controls, text=text, value=mode,
                variable=self.diff_mode_var, command=self._on_diff_mode_change
            ).pack(side=tk.LEFT, padx=5)
        
        self.slider_pos_var = tk.IntVar(value=50)
        self.slider_group = ttk.Frame(self.diff_controls)
        ttk.Label(self.slider_group, text="Slider: drag in canvas").pack(side=tk.LEFT, padx=3)
        self.slider_label = ttk.Label(self.slider_group, text="50%")
        self.slider_label.pack(side=tk.LEFT, padx=2)
        self.snap25_btn = ttk.Button(self.slider_group, text="25%", width=4, command=lambda: self._snap_slider(25))
        self.snap25_btn.pack(side=tk.LEFT, padx=1)
        self.snap50_btn = ttk.Button(self.slider_group, text="50%", width=4, command=lambda: self._snap_slider(50))
        self.snap50_btn.pack(side=tk.LEFT, padx=1)
        self.snap75_btn = ttk.Button(self.slider_group, text="75%", width=4, command=lambda: self._snap_slider(75))
        self.snap75_btn.pack(side=tk.LEFT, padx=1)
        self.slider_group.pack(side=tk.LEFT, padx=5)
        
        # Separator
        self.ctrl_separator = ttk.Separator(self.diff_controls, orient=tk.VERTICAL)
        self.ctrl_separator.pack(side=tk.LEFT, fill=tk.Y, padx=10)
        
        # Amplification slider
        self.amplify_group = ttk.Frame(self.diff_controls)
        ttk.Label(self.amplify_group, text="Amplify:").pack(side=tk.LEFT, padx=5)
        self.amplify_var = tk.IntVar(value=3)
        self.amplify_scale = ttk.Scale(
            self.amplify_group, from_=1, to=10, orient=tk.HORIZONTAL,
            variable=self.amplify_var, length=100, command=self._on_amplify_change
        )
        self.amplify_scale.pack(side=tk.LEFT, padx=5)
        self.amplify_label = ttk.Label(self.amplify_group, text="3x")
        self.amplify_label.pack(side=tk.LEFT)
        self.amplify_group.pack(side=tk.LEFT, padx=2)

        self.sensitivity_group = ttk.Frame(self.diff_controls)
        ttk.Label(self.sensitivity_group, text="  Sensitivity:").pack(side=tk.LEFT, padx=5)
        self.sensitivity_var = tk.IntVar(value=10)
        self.sensitivity_scale = ttk.Scale(
            self.sensitivity_group, from_=1, to=60, orient=tk.HORIZONTAL,
            variable=self.sensitivity_var, length=110, command=self._on_sensitivity_change
        )
        self.sensitivity_scale.pack(side=tk.LEFT, padx=5)
        self.sensitivity_label = ttk.Label(self.sensitivity_group, text="10")
        self.sensitivity_label.pack(side=tk.LEFT)
        self.sensitivity_group.pack(side=tk.LEFT, padx=2)

        self.channel_group = ttk.Frame(self.diff_controls)
        ttk.Label(self.channel_group, text="  Channel:").pack(side=tk.LEFT, padx=5)
        self.channel_var = tk.StringVar(value="all")
        self.channel_combo = ttk.Combobox(
            self.channel_group,
            textvariable=self.channel_var,
            values=["all", "luma", "chroma"],
            width=7,
            state='readonly'
        )
        self.channel_combo.pack(side=tk.LEFT, padx=3)
        self.channel_combo.bind('<<ComboboxSelected>>', lambda _e: self._on_diff_mode_change())
        self.channel_group.pack(side=tk.LEFT, padx=2)
        
        # Difference canvas frame - now full width
        self.diff_frame = ttk.LabelFrame(self.diff_container, text="Difference Analysis")
        self.diff_frame.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)
        
        # Larger difference canvas
        self.canvas_diff = tk.Canvas(
            self.diff_frame,
            width=self.viewer_config.video_width * 2,  # Full width
            height=self.viewer_config.video_height,    # Same height as videos
            bg='black'
        )
        self.canvas_diff.pack(fill=tk.BOTH, expand=True)
        self.canvas_diff.bind("<Button-1>", self._on_diff_canvas_drag)
        self.canvas_diff.bind("<B1-Motion>", self._on_diff_canvas_drag)
        
        # Stats label
        self.diff_stats = ttk.Label(self.diff_frame, text="", font=('Consolas', 9))
        self.diff_stats.pack(fill=tk.X, pady=2)
        
        # Store current frames for re-rendering
        self._current_frame1 = None
        self._current_frame2 = None
        self._update_diff_control_visibility()
    
    def _on_diff_mode_change(self):
        """Handle diff mode change"""
        self._update_diff_control_visibility()
        if self._current_frame1 is not None and self._current_frame2 is not None:
            self.update_difference(self._current_frame1, self._current_frame2)
    
    def _on_amplify_change(self, value):
        """Handle amplification change"""
        self.amplify_label.config(text=f"{int(float(value))}x")
        if self._current_frame1 is not None and self._current_frame2 is not None:
            self.update_difference(self._current_frame1, self._current_frame2)
    
    def _on_slider_change(self, value):
        """Handle comparison slider change"""
        self.slider_label.config(text=f"{int(float(value))}%")
        if self._current_frame1 is not None and self._current_frame2 is not None:
            self.update_difference(self._current_frame1, self._current_frame2)

    def _snap_slider(self, value: int):
        """Snap slider to a preset percent."""
        self.slider_pos_var.set(int(value))
        self._on_slider_change(str(value))

    def _on_diff_canvas_drag(self, event):
        """Drag slider divider directly on diff canvas in slider mode."""
        if self.diff_mode_var.get() != "slider":
            return
        if self._current_frame1 is None or self._current_frame2 is None:
            return
        w = max(1, self.canvas_diff.winfo_width())
        pos = int(max(0, min(100, (event.x / w) * 100)))
        self.slider_pos_var.set(pos)
        self._on_slider_change(str(pos))

    def _set_group_visible(self, widget, visible: bool):
        """Show/hide a control group cleanly."""
        mapped = widget.winfo_manager() != ""
        if visible and not mapped:
            widget.pack(side=tk.LEFT, padx=2)
        elif not visible and mapped:
            widget.pack_forget()

    def _update_diff_control_visibility(self):
        """Show only controls relevant to selected diff mode."""
        mode = self.diff_mode_var.get()
        show_slider = mode == "slider"
        show_amplify = mode in ("heatmap", "sidebyside")
        show_sensitivity = mode in ("heatmap", "sidebyside", "overlay", "edges")
        show_channel = mode in ("heatmap", "sidebyside", "overlay")

        self._set_group_visible(self.slider_group, show_slider)
        self._set_group_visible(self.amplify_group, show_amplify)
        self._set_group_visible(self.sensitivity_group, show_sensitivity)
        self._set_group_visible(self.channel_group, show_channel)

        any_secondary = show_amplify or show_sensitivity or show_channel
        self._set_group_visible(self.ctrl_separator, show_slider and any_secondary)

    def _on_sensitivity_change(self, value):
        """Handle sensitivity change"""
        self.sensitivity_label.config(text=f"{int(float(value))}")
        if self._current_frame1 is not None and self._current_frame2 is not None:
            self.update_difference(self._current_frame1, self._current_frame2)
    
    def show_difference(self, show: bool):
        """Show or hide the difference view"""
        if show:
            self.diff_container.pack(fill=tk.BOTH, expand=True, pady=5)
        else:
            self.diff_container.pack_forget()

    def set_geometry_mode(self, mode: str):
        """Set frame geometry normalization mode."""
        if mode not in ("pixel_exact", "letterbox_fit"):
            mode = "pixel_exact"
        self.geometry_mode = mode
        if self._current_frame1 is not None and self._current_frame2 is not None:
            self.update_difference(self._current_frame1, self._current_frame2)
    
    def update_frame(self, canvas_num: int, frame: np.ndarray, label: str = None):
        """Update a canvas with a new frame"""
        if frame is None:
            return
        
        # Resize frame to fit canvas
        canvas = self.canvas1 if canvas_num == 1 else self.canvas2
        canvas_width = canvas.winfo_width() or self.viewer_config.video_width
        canvas_height = canvas.winfo_height() or self.viewer_config.video_height
        
        # Ensure valid dimensions
        canvas_width = max(1, canvas_width)
        canvas_height = max(1, canvas_height)
        
        # Calculate scaling
        h, w = frame.shape[:2]
        scale = min(canvas_width / w, canvas_height / h) * self.viewer_config.zoom_level
        scale = max(0.01, scale)  # Ensure scale is never 0
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))
        
        # Resize and convert
        frame_resized = cv2.resize(frame, (new_w, new_h))
        frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(frame_rgb)
        
        # Create PhotoImage
        photo = ImageTk.PhotoImage(img)
        
        # Update canvas
        canvas.delete("all")
        canvas.create_image(canvas_width // 2, canvas_height // 2, image=photo, anchor=tk.CENTER)
        
        # Keep reference
        if canvas_num == 1:
            self._photo1 = photo
            if label:
                self.frame1.config(text=label)
        else:
            self._photo2 = photo
            if label:
                self.frame2.config(text=label)
    
    def _letterbox_frame(self, frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
        """
        Letterbox a frame to target dimensions while preserving aspect ratio.
        Adds black bars as needed to fill the target canvas.
        """
        h, w = frame.shape[:2]
        
        # If already matches, return as-is
        if w == target_w and h == target_h:
            return frame
        
        # Calculate scale to fit within target while preserving aspect ratio
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # Resize the frame
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Create black canvas of target size
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        
        # Calculate position to center the resized frame
        x_offset = (target_w - new_w) // 2
        y_offset = (target_h - new_h) // 2
        
        # Place the resized frame on the canvas
        canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
        
        return canvas

    @staticmethod
    def _center_crop(frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
        """Center crop to target dimensions without scaling."""
        h, w = frame.shape[:2]
        x0 = max(0, (w - target_w) // 2)
        y0 = max(0, (h - target_h) // 2)
        return frame[y0:y0 + target_h, x0:x0 + target_w]

    @staticmethod
    def _ensure_even_dims(frame: np.ndarray) -> np.ndarray:
        """Ensure even dimensions for precise split/slider compare rendering."""
        h, w = frame.shape[:2]
        h2 = h - (h % 2)
        w2 = w - (w % 2)
        if h2 == h and w2 == w:
            return frame
        return frame[:h2, :w2]
    
    @staticmethod
    def _render_heatmap(frame1, frame2, diff, amplify):
        diff_amplified = cv2.multiply(diff, amplify)
        return cv2.applyColorMap(cv2.cvtColor(diff_amplified, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_JET)

    @staticmethod
    def _render_sidebyside(frame1, frame2, diff, amplify):
        h1 = frame1.shape[0]
        w1 = frame1.shape[1]
        diff_amplified = cv2.multiply(diff, amplify)
        colored_diff = cv2.applyColorMap(cv2.cvtColor(diff_amplified, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_JET)
        small_w = w1 // 3
        f1_small = cv2.resize(frame1, (small_w, h1))
        diff_small = cv2.resize(colored_diff, (small_w, h1))
        f2_small = cv2.resize(frame2, (small_w, h1))
        return np.hstack([f1_small, diff_small, f2_small])

    @staticmethod
    def _render_overlay(frame1, frame2, gray_diff):
        overlay = np.zeros_like(frame1)
        overlay[:, :, 2] = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        overlay[:, :, 0] = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        overlay[:, :, 1] = (overlay[:, :, 0] + overlay[:, :, 2]) // 2
        diff_mask = gray_diff > 15
        overlay[diff_mask, 1] = 255
        return overlay

    @staticmethod
    def _render_edges(frame1, frame2, sensitivity):
        """Edge difference view for artifact-oriented analysis."""
        g1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        e1 = cv2.Canny(g1, sensitivity, sensitivity * 3)
        e2 = cv2.Canny(g2, sensitivity, sensitivity * 3)
        diff = cv2.absdiff(e1, e2)
        return cv2.applyColorMap(diff, cv2.COLORMAP_TURBO)

    def _render_slider(self, frame1, frame2):
        h1, w1 = frame1.shape[:2]
        slider_pos = self.slider_pos_var.get() / 100.0
        split_x = max(0, min(w1, int(w1 * slider_pos)))
        display = frame2.copy()
        if split_x > 0:
            display[:, :split_x] = frame1[:, :split_x]
        line_color = (0, 255, 255)
        if 0 < split_x < w1:
            cv2.line(display, (split_x, 0), (split_x, h1), line_color, 2)
            arrow_size = min(15, split_x, w1 - split_x)
            if arrow_size > 5:
                cv2.fillPoly(display, [np.array([
                    [split_x - arrow_size, 20], [split_x + arrow_size, 20], [split_x, 5]
                ])], line_color)
                cv2.fillPoly(display, [np.array([
                    [split_x - arrow_size, h1 - 20], [split_x + arrow_size, h1 - 20], [split_x, h1 - 5]
                ])], line_color)
        cv2.putText(display, "V1", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(display, "V2", (w1 - 40, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return display

    def _normalize_frames(self, frame1: np.ndarray, frame2: np.ndarray, mode: str):
        """Ensure both frames have the same dimensions for comparison."""
        h1, w1 = frame1.shape[:2]
        h2, w2 = frame2.shape[:2]
        if w1 == 0 or h1 == 0 or w2 == 0 or h2 == 0:
            return frame1, frame2
        if self.geometry_mode == "letterbox_fit":
            target_w, target_h = max(w1, w2), max(h1, h2)
            frame1 = self._letterbox_frame(frame1, target_w, target_h)
            frame2 = self._letterbox_frame(frame2, target_w, target_h)
        else:
            # Pixel-exact mode: no scaling, compare center-cropped common region
            target_w, target_h = min(w1, w2), min(h1, h2)
            frame1 = self._center_crop(frame1, target_w, target_h)
            frame2 = self._center_crop(frame2, target_w, target_h)

        frame1 = self._ensure_even_dims(frame1)
        frame2 = self._ensure_even_dims(frame2)
        return frame1, frame2

    def update_difference(self, frame1: np.ndarray, frame2: np.ndarray):
        """Update the difference view with multiple visualization modes"""
        if frame1 is None or frame2 is None:
            return
        
        self._current_frame1 = frame1.copy()
        self._current_frame2 = frame2.copy()
        
        mode = self.diff_mode_var.get()
        frame1, frame2 = self._normalize_frames(frame1, frame2, mode)
        
        # Get diff mode and amplification
        amplify = self.amplify_var.get()
        
        # Calculate base difference
        channel_mode = self.channel_var.get()
        if channel_mode == "luma":
            y1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2YCrCb)[:, :, 0]
            y2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2YCrCb)[:, :, 0]
            gray_diff = cv2.absdiff(y1, y2)
            diff = cv2.cvtColor(gray_diff, cv2.COLOR_GRAY2BGR)
        elif channel_mode == "chroma":
            c1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2YCrCb)[:, :, 1:]
            c2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2YCrCb)[:, :, 1:]
            diff2 = cv2.absdiff(c1, c2).astype(np.float32)
            gray_diff = np.clip(np.linalg.norm(diff2, axis=2), 0, 255).astype(np.uint8)
            diff = cv2.applyColorMap(gray_diff, cv2.COLORMAP_VIRIDIS)
        else:
            diff = cv2.absdiff(frame1, frame2)
            gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

        # Calculate stats
        mean_diff = np.mean(gray_diff)
        max_diff = np.max(gray_diff)
        sensitivity = max(1, int(self.sensitivity_var.get()))
        pct_changed = (np.sum(gray_diff > sensitivity) / gray_diff.size) * 100
        
        # Generate visualization based on mode
        if mode == "heatmap":
            display = self._render_heatmap(frame1, frame2, diff, amplify)
        elif mode == "sidebyside":
            display = self._render_sidebyside(frame1, frame2, diff, amplify)
        elif mode == "overlay":
            display = self._render_overlay(frame1, frame2, gray_diff)
        elif mode == "slider":
            display = self._render_slider(frame1, frame2)
        elif mode == "edges":
            display = self._render_edges(frame1, frame2, sensitivity)
        else:
            display = diff
        
        # Resize for canvas with bounds checking
        canvas_width = self.canvas_diff.winfo_width() or self.viewer_config.video_width * 2
        canvas_height = self.canvas_diff.winfo_height() or self.viewer_config.video_height
        canvas_width = max(1, canvas_width)
        canvas_height = max(1, canvas_height)
        
        # Maintain aspect ratio
        disp_h, disp_w = display.shape[:2]
        scale = min(canvas_width / disp_w, canvas_height / disp_h)
        new_w = max(1, int(disp_w * scale))
        new_h = max(1, int(disp_h * scale))
        
        display_resized = cv2.resize(display, (new_w, new_h))
        display_rgb = cv2.cvtColor(display_resized, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(display_rgb)
        
        self._diff_photo = ImageTk.PhotoImage(img)
        
        self.canvas_diff.delete("all")
        self.canvas_diff.create_image(
            canvas_width // 2, canvas_height // 2,
            image=self._diff_photo, anchor=tk.CENTER
        )
        
        # Update stats
        self.diff_stats.config(
            text=f"Mean Diff: {mean_diff:.1f} | Max Diff: {max_diff} | "
                 f"Changed Pixels: {pct_changed:.1f}% | Mode: {mode.title()} | "
                 f"Channel: {channel_mode} | Geometry: {self.geometry_mode}"
        )


# =============================================================================
# PLAYBACK CONTROLS
# =============================================================================

class PlaybackControls(ttk.Frame):
    """Playback control panel"""
    
    LABEL_PLAY = "▶ Play"
    LABEL_PAUSE = "⏸ Pause"
    
    def __init__(
        self,
        parent,
        on_play: Callable,
        on_pause: Callable,
        on_seek: Callable,
        on_step: Callable,
        on_speed_change: Callable,
        on_snapshot: Optional[Callable] = None,
        on_exit_snapshot: Optional[Callable] = None,
        pro_mode: bool = True
    ):
        super().__init__(parent)
        
        self.on_play = on_play
        self.on_pause = on_pause
        self.on_seek = on_seek
        self.on_step = on_step
        self.on_speed_change = on_speed_change
        self.on_snapshot = on_snapshot
        self.on_exit_snapshot = on_exit_snapshot
        self.pro_mode = pro_mode
        
        self._is_playing = False
        self._updating = False  # Flag to prevent recursion
        self._setup_ui()
    
    def _setup_ui(self):
        """Setup the control panel UI"""
        # Timeline slider
        self.timeline_frame = ttk.Frame(self)
        self.timeline_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.time_label = ttk.Label(self.timeline_frame, text="00:00:00")
        self.time_label.pack(side=tk.LEFT, padx=5)
        
        self.timeline = ttk.Scale(
            self.timeline_frame,
            from_=0,
            to=100,
            orient=tk.HORIZONTAL,
            command=self._on_timeline_change
        )
        self.timeline.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        
        self.duration_label = ttk.Label(self.timeline_frame, text="00:00:00")
        self.duration_label.pack(side=tk.LEFT, padx=5)
        
        self.frame_label = ttk.Label(self.timeline_frame, text="Frame: 0 / 0")
        self.frame_label.pack(side=tk.LEFT, padx=10)
        
        # Button controls
        self.button_frame = ttk.Frame(self)
        self.button_frame.pack(fill=tk.X, padx=10, pady=5)
        
        # Previous frame
        self.btn_prev = ttk.Button(
            self.button_frame,
            text="⏮ Prev",
            command=lambda: self.on_step(-1)
        )
        self.btn_prev.pack(side=tk.LEFT, padx=2)
        
        # Next frame
        self.btn_next = ttk.Button(
            self.button_frame,
            text="Next ⏭",
            command=lambda: self.on_step(1)
        )
        self.btn_next.pack(side=tk.LEFT, padx=2)

        self.btn_play: Optional[ttk.Button] = None
        self.speed_combo: Optional[ttk.Combobox] = None
        if not self.pro_mode:
            # Play/Pause
            self.btn_play = ttk.Button(
                self.button_frame,
                text=self.LABEL_PLAY,
                command=self._toggle_play
            )
            self.btn_play.pack(side=tk.LEFT, padx=5)

            # Speed control
            ttk.Label(self.button_frame, text="  Speed:").pack(side=tk.LEFT, padx=5)
            self.speed_var = tk.StringVar(value="1.0x")
            self.speed_combo = ttk.Combobox(
                self.button_frame,
                textvariable=self.speed_var,
                values=["0.25x", "0.5x", "1.0x", "1.5x", "2.0x"],
                width=6,
                state='readonly'
            )
            self.speed_combo.pack(side=tk.LEFT, padx=2)
            self.speed_combo.bind('<<ComboboxSelected>>', self._on_speed_change)
        
        # Sync toggle
        self.sync_var = tk.BooleanVar(value=True)
        self.sync_check = ttk.Checkbutton(
            self.button_frame,
            text="Sync Videos",
            variable=self.sync_var
        )
        self.sync_check.pack(side=tk.LEFT, padx=10)
        self.sync_check.state(['disabled'])
        
        # Show diff toggle
        self.diff_var = tk.BooleanVar(value=False)
        self.diff_check = ttk.Checkbutton(
            self.button_frame,
            text="Show Difference",
            variable=self.diff_var
        )
        self.diff_check.pack(side=tk.LEFT, padx=5)

        # Snapshot controls
        self.btn_snapshot = ttk.Button(
            self.button_frame,
            text="📸 Snapshot",
            command=(self.on_snapshot if self.on_snapshot else lambda: None)
        )
        self.btn_snapshot.pack(side=tk.LEFT, padx=8)

        self.btn_exit_snapshot = ttk.Button(
            self.button_frame,
            text="⎋ Exit Snapshot",
            command=(self.on_exit_snapshot if self.on_exit_snapshot else lambda: None)
        )
        self.btn_exit_snapshot.pack(side=tk.LEFT, padx=2)
    
    def _toggle_play(self):
        """Toggle play/pause state"""
        self._is_playing = not self._is_playing
        
        if self._is_playing:
            if self.btn_play is not None:
                self.btn_play.config(text=self.LABEL_PAUSE)
            self.on_play()
        else:
            if self.btn_play is not None:
                self.btn_play.config(text=self.LABEL_PLAY)
            self.on_pause()
    
    def _on_timeline_change(self, value):
        """Handle timeline slider change"""
        if not self._updating:  # Prevent recursion
            self.on_seek(float(value))
    
    def _on_speed_change(self, event):
        """Handle speed change"""
        if self.speed_combo is None:
            return
        speed_str = self.speed_var.get()
        speed = float(speed_str.replace('x', ''))
        self.on_speed_change(speed)
    
    def update_position(self, frame: int, total: int, time_str: str = None):
        """Update the timeline position"""
        self._updating = True  # Prevent recursion
        try:
            if total > 0:
                self.timeline.set((frame / total) * 100)
            self.frame_label.config(text=f"Frame: {frame} / {total}")
            if time_str:
                self.time_label.config(text=time_str)
        finally:
            self._updating = False
    
    def set_duration(self, duration_str: str):
        """Set the duration label"""
        self.duration_label.config(text=duration_str)
    
    def set_playing(self, is_playing: bool):
        """Set the playing state"""
        self._is_playing = is_playing
        if self.btn_play is not None:
            self.btn_play.config(text=self.LABEL_PAUSE if is_playing else self.LABEL_PLAY)


# =============================================================================
# SYNCHRONIZED VIEWER
# =============================================================================

class SynchronizedViewer(tk.Toplevel):
    """
    Main synchronized video viewer window.
    """
    
    def __init__(self, parent=None, video1_path: str = None, video2_path: str = None):
        super().__init__(parent)
        
        self.title("Synchronized Video Viewer")
        self.viewer_config = ViewerConfig()
        try:
            self.state('zoomed')  # Windows maximize
        except Exception:
            self.geometry(f"{self.viewer_config.window_width}x{self.viewer_config.window_height}")
        
        # Video states
        self.video1 = VideoState()
        self.video2 = VideoState()
        
        # Playback state
        self._is_playing = False
        self._playback_speed = 1.0
        self._playback_thread: Optional[threading.Thread] = None
        self._stop_playback = threading.Event()
        self._target_time_s = 0.0
        self._render_ready = threading.Event()
        self._render_ready.set()

        # Snapshot state
        self._snapshot_mode = False
        self._snapshot_time_s = 0.0
        self._last_match1 = SyncFrameMatch()
        self._last_match2 = SyncFrameMatch()

        # Frame buffers
        self._frame1: Optional[np.ndarray] = None
        self._frame2: Optional[np.ndarray] = None
        self._raw_frame1: Optional[np.ndarray] = None
        self._raw_frame2: Optional[np.ndarray] = None
        self._frame_cache: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
        self._cache_limit = 40
        
        # Setup UI
        self._setup_ui()
        self._setup_menu()
        self._setup_keyboard_shortcuts()
        
        # Load videos if provided
        if video1_path:
            self.load_video(1, video1_path)
        if video2_path:
            self.load_video(2, video2_path)
    
    def _setup_ui(self):
        """Setup the main UI"""
        # Main container
        self.main_frame = ttk.Frame(self)
        self.main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Video canvas
        self.video_canvas = DualVideoCanvas(self.main_frame, self.viewer_config)
        self.video_canvas.pack(fill=tk.BOTH, expand=True)
        
        # Info panel
        self.info_frame = ttk.Frame(self.main_frame)
        self.info_frame.pack(fill=tk.X, padx=10, pady=5)
        
        self.info_label1 = ttk.Label(self.info_frame, text="Video 1: Not loaded")
        self.info_label1.pack(side=tk.LEFT, padx=10)
        
        self.info_label2 = ttk.Label(self.info_frame, text="Video 2: Not loaded")
        self.info_label2.pack(side=tk.RIGHT, padx=10)
        
        # Playback controls
        self.controls = PlaybackControls(
            self.main_frame,
            on_play=self._start_playback,
            on_pause=self._stop_playback_fn,
            on_seek=self._seek_to_percent,
            on_step=self._step_frames,
            on_speed_change=self._set_speed,
            on_snapshot=self._capture_snapshot,
            on_exit_snapshot=self._exit_snapshot,
            pro_mode=True
        )
        self.controls.pack(fill=tk.X, padx=10, pady=5)

        self.mode_frame = ttk.Frame(self.main_frame)
        self.mode_frame.pack(fill=tk.X, padx=12, pady=(0, 2))

        self.sync_mode_label = ttk.Label(
            self.mode_frame,
            text="Sync: Timestamp (Nearest Frame)",
            font=('Segoe UI', 9, 'bold')
        )
        self.sync_mode_label.pack(side=tk.LEFT)

        ttk.Label(self.mode_frame, text="  Geometry:").pack(side=tk.LEFT, padx=(12, 3))
        self.geometry_mode_var = tk.StringVar(value="pixel_exact")
        self.geometry_combo = ttk.Combobox(
            self.mode_frame,
            textvariable=self.geometry_mode_var,
            values=["pixel_exact", "letterbox_fit"],
            width=13,
            state='readonly'
        )
        self.geometry_combo.pack(side=tk.LEFT)
        self.geometry_combo.bind('<<ComboboxSelected>>', self._on_geometry_mode_change)

        ttk.Label(self.mode_frame, text="  Color:").pack(side=tk.LEFT, padx=(12, 3))
        self.color_mode_var = tk.StringVar(value="source")
        self.color_combo = ttk.Combobox(
            self.mode_frame,
            textvariable=self.color_mode_var,
            values=["source", "normalized"],
            width=10,
            state='readonly'
        )
        self.color_combo.pack(side=tk.LEFT)
        self.color_combo.bind('<<ComboboxSelected>>', self._on_color_mode_change)

        self.precision_label = ttk.Label(
            self.main_frame,
            text="Precision: V1 err -- ms | V2 err -- ms",
            font=('Consolas', 9)
        )
        self.precision_label.pack(fill=tk.X, padx=12, pady=(0, 4))
        
        # Bind diff toggle
        self.controls.diff_var.trace('w', self._on_diff_toggle)
        self.video_canvas.set_geometry_mode(self.geometry_mode_var.get())
    
    def _setup_menu(self):
        """Setup the menu bar"""
        menubar = tk.Menu(self)
        
        # File menu
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Load Video 1...", command=lambda: self._open_video(1))
        file_menu.add_command(label="Load Video 2...", command=lambda: self._open_video(2))
        file_menu.add_separator()
        file_menu.add_command(label="Close", command=self.destroy)
        menubar.add_cascade(label="File", menu=file_menu)
        
        # View menu
        view_menu = tk.Menu(menubar, tearoff=0)
        view_menu.add_command(label="Zoom In", command=lambda: self._zoom(1.2))
        view_menu.add_command(label="Zoom Out", command=lambda: self._zoom(0.8))
        view_menu.add_command(label="Reset Zoom", command=lambda: self._zoom(1.0, absolute=True))
        view_menu.add_separator()
        view_menu.add_checkbutton(label="Show Difference", variable=self.controls.diff_var)
        menubar.add_cascade(label="View", menu=view_menu)
        
        self.config(menu=menubar)
    
    def _setup_keyboard_shortcuts(self):
        """Setup keyboard shortcuts"""
        self.bind('<Left>', lambda e: self._step_frames(-1))
        self.bind('<Right>', lambda e: self._step_frames(1))
        self.bind('<Home>', lambda e: self._seek_to_time(0.0))
        self.bind('<End>', lambda e: self._seek_to_end())
        self.bind('+', lambda e: self._zoom(1.2))
        self.bind('-', lambda e: self._zoom(0.8))
        self.bind('d', lambda e: self.controls.diff_var.set(not self.controls.diff_var.get()))
        self.bind('s', lambda e: self._capture_snapshot())
        self.bind('<Escape>', lambda e: self._exit_snapshot())

    def _on_geometry_mode_change(self, _event=None):
        """Apply geometry compare mode change."""
        self.video_canvas.set_geometry_mode(self.geometry_mode_var.get())
        if self.controls.diff_var.get() and self._frame1 is not None and self._frame2 is not None:
            self.video_canvas.update_difference(self._frame1, self._frame2)

    def _on_color_mode_change(self, _event=None):
        """Apply color pipeline mode and redraw current frames."""
        self._refresh_display_from_raw()

    def _apply_color_pipeline(self, frame: np.ndarray) -> np.ndarray:
        """Apply selected color pipeline for viewing/diff."""
        mode = self.color_mode_var.get()
        if mode == "source":
            return frame
        # normalized: preserve structure while normalizing luma distribution
        ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        y = ycrcb[:, :, 0]
        y_norm = cv2.equalizeHist(y)
        ycrcb[:, :, 0] = y_norm
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    def _refresh_display_from_raw(self):
        """Re-render current buffers according to selected color pipeline."""
        if self._raw_frame1 is not None:
            self._frame1 = self._apply_color_pipeline(self._raw_frame1)
            self.video_canvas.update_frame(1, self._frame1, f"Video 1: t={self.video1.current_time_s:.3f}s | frame={self.video1.current_frame}")
        if self._raw_frame2 is not None:
            self._frame2 = self._apply_color_pipeline(self._raw_frame2)
            self.video_canvas.update_frame(2, self._frame2, f"Video 2: t={self.video2.current_time_s:.3f}s | frame={self.video2.current_frame}")
        if self.controls.diff_var.get() and self._frame1 is not None and self._frame2 is not None:
            self.video_canvas.update_difference(self._frame1, self._frame2)
    
    def _open_video(self, video_num: int):
        """Open file dialog to load a video"""
        path = filedialog.askopenfilename(
            title=f"Select Video {video_num}",
            filetypes=[
                ("Video files", "*.mp4 *.mkv *.avi *.mov *.webm"),
                ("All files", "*.*")
            ]
        )
        
        if path:
            self.load_video(video_num, path)
    
    def load_video(self, video_num: int, path: str):
        """Load a video file"""
        state = self.video1 if video_num == 1 else self.video2
        
        # Release previous capture
        if state.cap is not None:
            state.cap.release()
        
        # Open new video
        cap = cv2.VideoCapture(path)
        
        if not cap.isOpened():
            messagebox.showerror("Error", f"Cannot open video: {path}")
            return
        
        # Update state
        state.path = path
        state.cap = cap
        state.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps_val = cap.get(cv2.CAP_PROP_FPS) or 24.0
        if fps_val <= 0.1:
            fps_val = 24.0
        state.fps = fps_val
        state.frame_time = 1.0 / state.fps
        state.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        state.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        state.duration = (state.total_frames / state.fps) if state.total_frames > 0 else 0.0
        state.current_frame = 0
        state.current_time_s = 0.0
        state.is_loaded = True
        state.last_decode_ok = False
        # Invalidate cache entries for replaced source
        for key in [k for k in self._frame_cache.keys() if k[0] == video_num]:
            self._frame_cache.pop(key, None)
        
        # Update UI
        name = Path(path).name
        info_text = f"{name} ({state.width}x{state.height}, {state.fps:.2f}fps)"
        
        if video_num == 1:
            self.info_label1.config(text=f"Video 1: {info_text}")
        else:
            self.info_label2.config(text=f"Video 2: {info_text}")
        
        # Update duration label
        if self.video1.is_loaded or self.video2.is_loaded:
            max_duration = max(
                self.video1.duration if self.video1.is_loaded else 0,
                self.video2.duration if self.video2.is_loaded else 0
            )
            self.controls.set_duration(self._format_time(max_duration))
        
        # Show first frame
        self._seek_to_time(self._target_time_s, ignore_snapshot=True)
    
    def _primary_state(self) -> Optional[VideoState]:
        """Return primary video state for frame-step conversions."""
        if self.video1.is_loaded:
            return self.video1
        if self.video2.is_loaded:
            return self.video2
        return None

    def _shared_duration(self) -> float:
        """Shared timeline duration used by scrub/play controls."""
        d1 = self.video1.duration if self.video1.is_loaded else 0.0
        d2 = self.video2.duration if self.video2.is_loaded else 0.0
        if self.video1.is_loaded and self.video2.is_loaded:
            return min(d1, d2)
        return max(d1, d2)

    def _cache_get(self, video_num: int, frame_idx: int) -> Optional[np.ndarray]:
        key = (video_num, frame_idx)
        frame = self._frame_cache.get(key)
        if frame is not None:
            self._frame_cache.move_to_end(key)
            return frame.copy()
        return None

    def _cache_put(self, video_num: int, frame_idx: int, frame: np.ndarray) -> None:
        key = (video_num, frame_idx)
        self._frame_cache[key] = frame.copy()
        self._frame_cache.move_to_end(key)
        while len(self._frame_cache) > self._cache_limit:
            self._frame_cache.popitem(last=False)

    def _read_frame(self, video_num: int, frame_idx: int) -> Optional[np.ndarray]:
        """Read a frame using nearest-index seek with small LRU cache."""
        cached = self._cache_get(video_num, frame_idx)
        if cached is not None:
            return cached

        state = self.video1 if video_num == 1 else self.video2
        if not state.is_loaded or state.cap is None or state.total_frames <= 0:
            return None

        frame_idx = max(0, min(frame_idx, state.total_frames - 1))
        state.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = state.cap.read()
        if not ret or frame is None:
            return None
        self._cache_put(video_num, frame_idx, frame)
        return frame

    def _time_to_nearest_frame(self, state: VideoState, target_time_s: float) -> SyncFrameMatch:
        """Map target time to nearest frame in a loaded video."""
        if not state.is_loaded or state.total_frames <= 0:
            return SyncFrameMatch(target_time_s=target_time_s, ok=False)

        clamped_t = max(0.0, min(target_time_s, state.duration))
        idx = int(round(clamped_t * state.fps))
        idx = max(0, min(idx, state.total_frames - 1))
        frame_time = idx / state.fps
        err_ms = abs(frame_time - clamped_t) * 1000.0
        return SyncFrameMatch(
            target_time_s=clamped_t,
            frame_idx=idx,
            frame_time_s=frame_time,
            time_error_ms=err_ms,
            ok=True,
        )

    def _show_time(self, video_num: int, target_time_s: float) -> SyncFrameMatch:
        """Render nearest frame for a target timestamp on one video panel."""
        state = self.video1 if video_num == 1 else self.video2
        match = self._time_to_nearest_frame(state, target_time_s)
        if not match.ok:
            return match

        frame = self._read_frame(video_num, match.frame_idx)
        if frame is None:
            state.last_decode_ok = False
            return SyncFrameMatch(target_time_s=target_time_s, ok=False)

        state.current_frame = match.frame_idx
        state.current_time_s = match.frame_time_s
        state.last_decode_ok = True

        if video_num == 1:
            self._raw_frame1 = frame
            self._frame1 = self._apply_color_pipeline(frame)
        else:
            self._raw_frame2 = frame
            self._frame2 = self._apply_color_pipeline(frame)

        label = f"Video {video_num}: t={match.frame_time_s:.3f}s | frame={match.frame_idx}"
        self.video_canvas.update_frame(video_num, self._frame1 if video_num == 1 else self._frame2, label)
        return match

    def _seek_to_frame(self, frame_idx: int):
        """Compatibility wrapper: seek by frame index on primary timeline."""
        primary = self._primary_state()
        if primary is None:
            return
        target_time = max(0.0, frame_idx / primary.fps)
        self._seek_to_time(target_time, ignore_snapshot=True)

    def _seek_to_time(self, target_time_s: float, ignore_snapshot: bool = False):
        """Seek to a timestamp and render nearest frames."""
        if self._snapshot_mode and not ignore_snapshot:
            return

        if not self.video1.is_loaded and not self.video2.is_loaded:
            return

        shared_duration = self._shared_duration()
        target_time_s = max(0.0, min(target_time_s, shared_duration))
        self._target_time_s = target_time_s

        self._last_match1 = self._show_time(1, target_time_s)
        self._last_match2 = self._show_time(2, target_time_s)

        if self.controls.diff_var.get() and self._frame1 is not None and self._frame2 is not None:
            self.video_canvas.update_difference(self._frame1, self._frame2)

        self._update_position()
        self._update_precision_status()

    def _seek_to_percent(self, percent: float):
        """Seek to timeline percentage in shared duration space."""
        shared_duration = self._shared_duration()
        if shared_duration <= 0:
            return
        target_time = (float(percent) / 100.0) * shared_duration
        self._seek_to_time(target_time)

    def _seek_to_end(self):
        """Seek to the end of shared timeline."""
        self._seek_to_time(self._shared_duration())

    def _step_frames(self, delta: int):
        """Step by frame count relative to primary video FPS."""
        primary = self._primary_state()
        if primary is None:
            return
        delta_time = float(delta) * primary.frame_time
        self._seek_to_time(self._target_time_s + delta_time, ignore_snapshot=True)
    
    def _toggle_playback(self):
        """Toggle playback"""
        if self._is_playing:
            self._stop_playback_fn()
        else:
            self._start_playback()
    
    def _start_playback(self):
        """Start video playback"""
        if not self.video1.is_loaded and not self.video2.is_loaded:
            return
        if self._is_playing:
            return

        if self._snapshot_mode:
            self._exit_snapshot()

        self._is_playing = True
        self._stop_playback.clear()
        self._render_ready.set()
        self.controls.set_playing(True)

        # Start playback thread
        self._playback_thread = threading.Thread(target=self._playback_loop, daemon=True)
        self._playback_thread.start()
    
    def _stop_playback_fn(self):
        """Stop video playback"""
        self._is_playing = False
        self._stop_playback.set()
        self._render_ready.set()
        self.controls.set_playing(False)

    def _playback_seek_tick(self, target_time: float):
        """UI-thread playback tick with backpressure release."""
        try:
            if not self._stop_playback.is_set():
                self._seek_to_time(target_time, ignore_snapshot=True)
        finally:
            self._render_ready.set()
    
    def _playback_loop(self):
        """Playback loop running in separate thread (timestamp-driven)."""
        start_target_time = self._target_time_s
        start_wall = time.perf_counter()

        min_frame_time = min(
            self.video1.frame_time if self.video1.is_loaded else 1 / 24.0,
            self.video2.frame_time if self.video2.is_loaded else 1 / 24.0
        )
        tick = max(0.005, min(0.05, min_frame_time * 0.9))

        while not self._stop_playback.is_set():
            elapsed = time.perf_counter() - start_wall
            target_time = start_target_time + elapsed * self._playback_speed

            if target_time >= self._shared_duration():
                self.after(0, self._stop_playback_fn)
                break

            # Backpressure: only queue next UI seek after previous one finishes.
            if not self._render_ready.is_set():
                time.sleep(tick)
                continue
            self._render_ready.clear()
            self.after(0, lambda t=target_time: self._playback_seek_tick(t))
            time.sleep(tick)
    
    def _set_speed(self, speed: float):
        """Set playback speed"""
        self._playback_speed = speed

    def _capture_snapshot(self):
        """Lock both videos at current target timestamp for precise inspection."""
        if not (self.video1.is_loaded or self.video2.is_loaded):
            return
        self._stop_playback_fn()
        self._snapshot_mode = True
        self._snapshot_time_s = self._target_time_s
        self._seek_to_time(self._snapshot_time_s, ignore_snapshot=True)
        self.precision_label.config(
            text=(
                f"SNAPSHOT LOCKED @ {self._snapshot_time_s:.3f}s | "
                f"V1 f={self._last_match1.frame_idx}, err={self._last_match1.time_error_ms:.1f} ms | "
                f"V2 f={self._last_match2.frame_idx}, err={self._last_match2.time_error_ms:.1f} ms"
            )
        )

    def _exit_snapshot(self):
        """Exit snapshot lock mode."""
        if not self._snapshot_mode:
            return
        self._snapshot_mode = False
        self._update_precision_status()
    
    def _zoom(self, factor: float, absolute: bool = False):
        """Zoom in or out"""
        if absolute:
            self.viewer_config.zoom_level = factor
        else:
            self.viewer_config.zoom_level *= factor
        
        # Clamp zoom level
        self.viewer_config.zoom_level = max(0.25, min(4.0, self.viewer_config.zoom_level))
        
        # Redraw current frames
        if self._frame1 is not None:
            self.video_canvas.update_frame(1, self._frame1)
        if self._frame2 is not None:
            self.video_canvas.update_frame(2, self._frame2)
    
    def _on_diff_toggle(self, *args):
        """Handle difference view toggle"""
        show = self.controls.diff_var.get()
        self.video_canvas.show_difference(show)
        
        if show and self._frame1 is not None and self._frame2 is not None:
            self.video_canvas.update_difference(self._frame1, self._frame2)
    
    def _update_position(self):
        """Update position display"""
        shared_duration = max(1e-6, self._shared_duration())
        current_time = max(0.0, min(self._target_time_s, shared_duration))
        primary = self._primary_state()
        if primary is not None:
            current = int(round(current_time * primary.fps))
            total = max(1, primary.total_frames)
            current = max(0, min(current, total - 1))
        else:
            current = 0
            total = 1
        self.controls.update_position(current, total, self._format_time(current_time))
        self.controls.set_duration(self._format_time(shared_duration))

    def _update_precision_status(self):
        """Render current sync precision information."""
        if self._snapshot_mode:
            mode_text = "Sync: Timestamp (Nearest Frame) | Snapshot: LOCKED"
        else:
            mode_text = "Sync: Timestamp (Nearest Frame)"
        mode_text += f" | Geometry: {self.geometry_mode_var.get()} | Color: {self.color_mode_var.get()}"
        self.sync_mode_label.config(text=mode_text)
        self.precision_label.config(
            text=(
                f"Precision: V1 f={self._last_match1.frame_idx}, err={self._last_match1.time_error_ms:.1f} ms | "
                f"V2 f={self._last_match2.frame_idx}, err={self._last_match2.time_error_ms:.1f} ms | "
                f"t={self._target_time_s:.3f}s"
            )
        )
    
    def _format_time(self, seconds: float) -> str:
        """Format seconds as HH:MM:SS"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    
    def destroy(self):
        """Clean up resources"""
        self._stop_playback_fn()
        
        if self.video1.cap:
            self.video1.cap.release()
        if self.video2.cap:
            self.video2.cap.release()
        
        super().destroy()


# =============================================================================
# STANDALONE LAUNCH
# =============================================================================

def launch_viewer(video1_path: str = None, video2_path: str = None):
    """Launch the synchronized viewer as a standalone window"""
    root = tk.Tk()
    root.withdraw()  # Hide the root window
    
    viewer = SynchronizedViewer(root, video1_path, video2_path)
    viewer.protocol("WM_DELETE_WINDOW", lambda: (viewer.destroy(), root.destroy()))
    
    root.mainloop()


if __name__ == '__main__':
    import sys
    
    video1 = sys.argv[1] if len(sys.argv) > 1 else None
    video2 = sys.argv[2] if len(sys.argv) > 2 else None
    
    launch_viewer(video1, video2)
