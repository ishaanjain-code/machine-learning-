"""
Custom Tkinter widgets for DrowsyGuard.

Provides a resizable image canvas for displaying frames and a status bar
that shows processing statistics in real time.
"""

import logging
import tkinter as tk
from tkinter import ttk
from typing import Optional

from PIL import Image, ImageTk

logger = logging.getLogger(__name__)


class ImageCanvas(tk.Frame):
    """A frame containing a canvas that renders PIL images, scaled to fit."""

    def __init__(self, parent: tk.Widget, label: str = "", **kwargs) -> None:
        """
        Initialise the image canvas.

        Args:
            parent: Parent Tkinter widget.
            label:  Optional title label displayed above the canvas.
            **kwargs: Additional keyword arguments passed to tk.Frame.
        """
        super().__init__(parent, **kwargs)
        self.label = label
        self._photo_image: Optional[ImageTk.PhotoImage] = None

        if label:
            tk.Label(self, text=label, font=("Helvetica", 10, "bold")).pack(
                side=tk.TOP, pady=2
            )

        self.canvas = tk.Canvas(self, bg="#1a1a2e", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)

    def show_image(self, image: Image.Image) -> None:
        """
        Display a PIL image on the canvas, scaled to fill the available space.

        Args:
            image: PIL Image to display.
        """
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        if canvas_w < 2 or canvas_h < 2:
            return

        img_w, img_h = image.size
        scale = min(canvas_w / img_w, canvas_h / img_h)
        new_w = int(img_w * scale)
        new_h = int(img_h * scale)

        resized = image.resize((new_w, new_h), Image.LANCZOS)
        self._photo_image = ImageTk.PhotoImage(resized)

        self.canvas.delete("all")
        x_offset = (canvas_w - new_w) // 2
        y_offset = (canvas_h - new_h) // 2
        self.canvas.create_image(x_offset, y_offset, anchor=tk.NW, image=self._photo_image)

    def clear(self) -> None:
        """Clear the canvas, showing a blank background."""
        self.canvas.delete("all")
        self._photo_image = None


class StatusBar(ttk.Frame):
    """
    Status bar displayed at the bottom of the main window.

    Shows mode, frame count, person count, sleeping count, and FPS.
    """

    def __init__(self, parent: tk.Widget, **kwargs) -> None:
        """
        Initialise the status bar.

        Args:
            parent: Parent Tkinter widget.
            **kwargs: Additional keyword arguments passed to ttk.Frame.
        """
        super().__init__(parent, **kwargs)
        self._var = tk.StringVar(value="Mode: Idle  |  Frame: 0  |  Persons: 0  |  Sleeping: 0  |  FPS: 0.0")
        label = ttk.Label(self, textvariable=self._var, anchor=tk.W, padding=(6, 2))
        label.pack(fill=tk.X, expand=True)

    def update_status(
        self,
        mode: str = "Idle",
        frame: int = 0,
        persons: int = 0,
        sleeping: int = 0,
        fps: float = 0.0,
    ) -> None:
        """
        Refresh the status bar text.

        Args:
            mode:     Current operating mode (e.g. "Webcam", "Video", "Image").
            frame:    Current frame index.
            persons:  Total number of detected persons.
            sleeping: Number of persons classified as sleeping.
            fps:      Current processing frame-rate.
        """
        self._var.set(
            f"Mode: {mode}  |  Frame: {frame}  |  Persons: {persons}  |  Sleeping: {sleeping}  |  FPS: {fps:.1f}"
        )
