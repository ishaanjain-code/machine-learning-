"""Video tab for ISL Recognition System.

Provides real-time webcam capture with MediaPipe hand landmark overlay,
FPS counter, and ISL classification display. Uses threading and a queue
to keep the GUI responsive.
"""

import queue
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Callable, Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from model.predictor import ISLPredictor
from utils.hand_detector import HandDetector


FRAME_W = 640
FRAME_H = 480


class VideoTab(ttk.Frame):
    """Real-time webcam tab with hand detection and ISL classification.

    Captures frames in a background thread, processes them via MediaPipe
    and the ISL model, and updates the GUI via a queue.
    """

    def __init__(
        self,
        parent: tk.Widget,
        predictor: ISLPredictor,
        on_prediction: Optional[Callable[[str, float], None]] = None,
        **kwargs,
    ) -> None:
        """Initialize the video tab.

        Args:
            parent: Parent Tkinter widget.
            predictor: Loaded ISLPredictor for inference.
            on_prediction: Optional callback invoked with (label, confidence).
            **kwargs: Additional keyword arguments passed to Frame.
        """
        super().__init__(parent, **kwargs)
        self.predictor = predictor
        self.on_prediction = on_prediction

        self._cap: Optional[cv2.VideoCapture] = None
        self._running: bool = False
        self._thread: Optional[threading.Thread] = None
        self._frame_queue: queue.Queue = queue.Queue(maxsize=2)
        self._hand_detector = HandDetector()

        self._fps_counter: float = 0.0
        self._frame_count: int = 0
        self._fps_last_time: float = time.time()

        self._build_ui()
        self._poll_queue()

    def _build_ui(self) -> None:
        """Build the video tab UI widgets."""
        # Canvas for video feed
        self._canvas = tk.Canvas(self, width=FRAME_W, height=FRAME_H, bg="black")
        self._canvas.pack(padx=10, pady=(10, 4))

        # Prediction label
        self._pred_var = tk.StringVar(value="No hand detected")
        pred_label = ttk.Label(
            self,
            textvariable=self._pred_var,
            font=("Segoe UI", 14, "bold"),
        )
        pred_label.pack(pady=4)

        # Confidence label
        self._conf_var = tk.StringVar(value="")
        ttk.Label(self, textvariable=self._conf_var, font=("Segoe UI", 11)).pack()

        # FPS label
        self._fps_var = tk.StringVar(value="FPS: --")
        fps_label = ttk.Label(self, textvariable=self._fps_var, foreground="gray")
        fps_label.pack(pady=(0, 4))

        # Start/Stop button
        self._btn_var = tk.StringVar(value="▶ Start Camera")
        self._btn = ttk.Button(
            self,
            textvariable=self._btn_var,
            command=self._toggle,
            width=18,
        )
        self._btn.pack(pady=6)

    def _toggle(self) -> None:
        """Toggle webcam capture on/off."""
        if self._running:
            self._stop_capture()
        else:
            self._start_capture()

    def _start_capture(self) -> None:
        """Open webcam and start the capture thread."""
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror(
                "Webcam Error",
                "Could not open webcam.\n"
                "Please ensure a camera is connected and not in use by another application.",
            )
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        self._cap = cap
        self._running = True
        self._btn_var.set("⏹ Stop Camera")

        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def _stop_capture(self) -> None:
        """Stop the capture thread and release webcam."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        if self._cap:
            self._cap.release()
            self._cap = None
        self._btn_var.set("▶ Start Camera")
        self._pred_var.set("Camera stopped")
        self._conf_var.set("")
        self._fps_var.set("FPS: --")
        # Clear canvas
        self._canvas.delete("all")

    def _capture_loop(self) -> None:
        """Background thread: capture, process, and queue frames."""
        while self._running:
            if self._cap is None or not self._cap.isOpened():
                break

            ret, frame = self._cap.read()
            if not ret:
                continue

            frame = cv2.resize(frame, (FRAME_W, FRAME_H))
            annotated, results = self._hand_detector.process_frame(frame)

            label = "No hand detected"
            confidence = 0.0

            if self._hand_detector.has_hand(results) and self.predictor.is_loaded():
                roi = self._hand_detector.extract_roi(frame, results)
                if roi is not None:
                    pred = self.predictor.predict(roi)
                    if pred:
                        label, confidence, _ = pred

            # Compute FPS
            self._frame_count += 1
            now = time.time()
            elapsed = now - self._fps_last_time
            if elapsed >= 1.0:
                self._fps_counter = self._frame_count / elapsed
                self._frame_count = 0
                self._fps_last_time = now

            # Put data on queue (drop if full)
            try:
                self._frame_queue.put_nowait((annotated, label, confidence, self._fps_counter))
            except queue.Full:
                pass

    def _poll_queue(self) -> None:
        """Poll the frame queue and update the GUI. Called repeatedly."""
        try:
            annotated, label, confidence, fps = self._frame_queue.get_nowait()
            self._update_display(annotated, label, confidence, fps)
        except queue.Empty:
            pass
        self.after(16, self._poll_queue)  # ~60Hz poll

    def _update_display(
        self,
        frame: np.ndarray,
        label: str,
        confidence: float,
        fps: float,
    ) -> None:
        """Render a processed frame and prediction to the GUI.

        Args:
            frame: BGR annotated frame from hand detector.
            label: Predicted class label string.
            confidence: Prediction confidence float.
            fps: Current frames per second.
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        photo = ImageTk.PhotoImage(image=img)
        self._canvas.create_image(0, 0, anchor=tk.NW, image=photo)
        self._canvas._photo = photo  # Prevent GC

        self._pred_var.set(label)
        if confidence > 0:
            self._conf_var.set(f"Confidence: {confidence * 100:.1f}%")
            if self.on_prediction:
                self.on_prediction(label, confidence)
        else:
            self._conf_var.set("")

        self._fps_var.set(f"FPS: {fps:.1f}")

    def stop(self) -> None:
        """Stop capture and release resources (call on app close)."""
        if self._running:
            self._stop_capture()
        self._hand_detector.close()
