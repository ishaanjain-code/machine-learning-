"""
Main Tkinter application window for DrowsyGuard.

Manages the GUI layout, user controls, threading for video/webcam
processing, and coordination between detection modules and display.
"""

import logging
import os
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from detection.age_estimator import AgeEstimator
from detection.drowsiness import DrowsinessDetector
from detection.face_detector import FaceDetector
from gui.widgets import ImageCanvas, StatusBar
from utils.drawing import draw_annotations
from utils.popup import AlertPopup
from utils.video_capture import ThreadedVideoCapture

logger = logging.getLogger(__name__)

# Queue message types
_MSG_FRAME = "frame"
_MSG_STOP = "stop"


class DrowsyGuardApp:
    """
    Main application class for DrowsyGuard.

    Builds the Tkinter window, wires up controls, and orchestrates
    the detection pipeline across image, video, and webcam modes.
    """

    # How often the Tkinter main loop polls the frame queue (ms)
    _POLL_INTERVAL_MS = 30

    def __init__(self) -> None:
        """Initialise the application and build the UI."""
        self.root = tk.Tk()
        self.root.title("DrowsyGuard — Drowsiness Detection System  v1.0.0")
        self.root.minsize(900, 600)
        self.root.configure(bg="#0f0f23")

        # Detection components (lazy-initialised to keep startup fast)
        self._face_detector: Optional[FaceDetector] = None
        self._drowsiness_detector: Optional[DrowsinessDetector] = None
        self._age_estimator: Optional[AgeEstimator] = None

        # Alert popup manager
        self._alert = AlertPopup(self.root)

        # Threading
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._frame_queue: queue.Queue = queue.Queue(maxsize=2)

        # State
        self._mode = "Idle"
        self._frame_count = 0
        self._last_result_image: Optional[Image.Image] = None

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ─────────────────────────────────────────
    # UI construction
    # ─────────────────────────────────────────

    def _build_ui(self) -> None:
        """Build all UI components."""
        self._build_menu()
        self._build_preview_panes()
        self._build_button_row()
        self._build_status_bar()

    def _build_menu(self) -> None:
        """Attach a menu bar with File, Settings, and Help menus."""
        menubar = tk.Menu(self.root)

        file_menu = tk.Menu(menubar, tearoff=False)
        file_menu.add_command(label="Open Image", command=self._open_image)
        file_menu.add_command(label="Open Video", command=self._open_video)
        file_menu.add_separator()
        file_menu.add_command(label="Save Result", command=self._save_result)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self._on_close)
        menubar.add_cascade(label="File", menu=file_menu)

        settings_menu = tk.Menu(menubar, tearoff=False)
        settings_menu.add_command(
            label="About", command=lambda: messagebox.showinfo(
                "About", "DrowsyGuard v1.0.0\nIn-Vehicle Drowsiness Detection\n© 2024"
            )
        )
        menubar.add_cascade(label="Settings", menu=settings_menu)

        help_menu = tk.Menu(menubar, tearoff=False)
        help_menu.add_command(
            label="Help",
            command=lambda: messagebox.showinfo(
                "Help",
                "1. Open Image / Video or Start Webcam.\n"
                "2. The system detects drowsiness in real time.\n"
                "3. Red box = SLEEPING, Green box = AWAKE.\n"
                "4. Use Save Result to save the annotated output.",
            ),
        )
        menubar.add_cascade(label="Help", menu=help_menu)
        self.root.config(menu=menubar)

    def _build_preview_panes(self) -> None:
        """Create the input and output preview canvases side by side."""
        pane_frame = tk.Frame(self.root, bg="#0f0f23")
        pane_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        self._input_canvas = ImageCanvas(
            pane_frame, label="INPUT PREVIEW", bg="#0f0f23"
        )
        self._input_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 4))

        self._output_canvas = ImageCanvas(
            pane_frame, label="OUTPUT / ANNOTATED RESULT", bg="#0f0f23"
        )
        self._output_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(4, 0))

    def _build_button_row(self) -> None:
        """Build the control button row."""
        btn_frame = tk.Frame(self.root, bg="#16213e", pady=6)
        btn_frame.pack(fill=tk.X, padx=8, pady=(0, 4))

        style = ttk.Style()
        style.configure("Action.TButton", font=("Helvetica", 10, "bold"), padding=6)

        buttons = [
            ("Open Image", self._open_image),
            ("Open Video", self._open_video),
            ("Start Webcam", self._start_webcam),
            ("Stop / Reset", self._stop),
            ("Save Result", self._save_result),
        ]
        for text, cmd in buttons:
            ttk.Button(btn_frame, text=text, style="Action.TButton", command=cmd).pack(
                side=tk.LEFT, padx=5
            )

    def _build_status_bar(self) -> None:
        """Build the status bar at the bottom of the window."""
        self._status_bar = StatusBar(self.root, relief=tk.SUNKEN)
        self._status_bar.pack(fill=tk.X, side=tk.BOTTOM, padx=8, pady=(0, 4))

    # ─────────────────────────────────────────
    # Lazy detector initialisation
    # ─────────────────────────────────────────

    def _get_detectors(self):
        """
        Lazily initialise and return the detection components.

        Returns:
            Tuple of (FaceDetector, DrowsinessDetector, AgeEstimator).
        """
        if self._face_detector is None:
            self._face_detector = FaceDetector()
        if self._drowsiness_detector is None:
            self._drowsiness_detector = DrowsinessDetector()
        if self._age_estimator is None:
            self._age_estimator = AgeEstimator()
        return self._face_detector, self._drowsiness_detector, self._age_estimator

    # ─────────────────────────────────────────
    # Input mode handlers
    # ─────────────────────────────────────────

    def _open_image(self) -> None:
        """Open a single image file and run the detection pipeline once."""
        self._stop()
        path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp"), ("All Files", "*.*")],
        )
        if not path:
            return

        self._mode = "Image"
        logger.info("Opening image: %s", path)

        frame = cv2.imread(path)
        if frame is None:
            messagebox.showerror("Error", f"Cannot open image:\n{path}")
            return

        self._display_frame(frame, is_input=True)
        annotated, sleeping_ages = self._process_frame(frame, reset_state=True)
        self._display_frame(annotated, is_input=False)
        self._last_result_image = self._cv2_to_pil(annotated)

        persons = len(sleeping_ages) + 0  # we only have sleeping count here
        self._status_bar.update_status(
            mode="Image", frame=1, persons=0, sleeping=len(sleeping_ages), fps=0.0
        )

        if sleeping_ages:
            self._alert.show(sleeping_ages)

    def _open_video(self) -> None:
        """Open a video file and process it in a background thread."""
        self._stop()
        path = filedialog.askopenfilename(
            title="Select Video",
            filetypes=[
                ("Video Files", "*.mp4 *.avi *.mov *.mkv"),
                ("All Files", "*.*"),
            ],
        )
        if not path:
            return

        self._mode = "Video"
        logger.info("Opening video: %s", path)
        self._start_video_thread(source=path)

    def _start_webcam(self) -> None:
        """Start capturing from the default webcam in a background thread."""
        self._stop()
        self._mode = "Webcam"
        logger.info("Starting webcam")
        self._start_video_thread(source=0)

    def _stop(self) -> None:
        """Signal the background thread to stop and reset UI state."""
        self._stop_event.set()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
        self._stop_event.clear()
        self._frame_count = 0
        self._mode = "Idle"
        if self._drowsiness_detector:
            self._drowsiness_detector.reset()
        self._status_bar.update_status()
        logger.info("Stopped / Reset")

    # ─────────────────────────────────────────
    # Background video / webcam thread
    # ─────────────────────────────────────────

    def _start_video_thread(self, source) -> None:
        """
        Launch a daemon thread that reads frames and pushes results to the queue.

        Args:
            source: File path string or integer webcam index.
        """
        self._stop_event.clear()
        self._frame_count = 0

        self._worker_thread = threading.Thread(
            target=self._video_loop,
            args=(source,),
            daemon=True,
        )
        self._worker_thread.start()
        self.root.after(self._POLL_INTERVAL_MS, self._poll_frame_queue)

    def _video_loop(self, source) -> None:
        """
        Background thread: reads frames, runs the pipeline, queues results.

        Args:
            source: File path or webcam index passed to VideoCapture.
        """
        face_det, drowsy_det, age_est = self._get_detectors()
        drowsy_det.reset()

        cap = ThreadedVideoCapture(source)
        if not cap.is_opened():
            logger.error("Cannot open video source: %s", source)
            self._frame_queue.put((_MSG_STOP, None, None, None, None, None))
            return

        fps_timer = time.perf_counter()
        fps = 0.0

        try:
            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    break

                self._frame_count += 1
                elapsed = time.perf_counter() - fps_timer
                fps = 1.0 / elapsed if elapsed > 0 else 0.0
                fps_timer = time.perf_counter()

                input_pil = self._cv2_to_pil(frame)
                annotated, sleeping_ages = self._process_frame(frame, reset_state=False)
                output_pil = self._cv2_to_pil(annotated)

                # Count persons from the face detector (updated during process_frame)
                n_persons = face_det.last_count
                n_sleeping = len(sleeping_ages)

                # Try to push frame; drop if queue is full (keeps display responsive)
                try:
                    self._frame_queue.put_nowait(
                        (_MSG_FRAME, input_pil, output_pil, n_persons, n_sleeping, fps)
                    )
                    self._last_result_image = output_pil
                except queue.Full:
                    pass

                # Pop-up alert (10-second cooldown)
                if sleeping_ages:
                    self._alert.maybe_show(sleeping_ages)

        finally:
            cap.release()
            self._frame_queue.put((_MSG_STOP, None, None, None, None, None))

    def _poll_frame_queue(self) -> None:
        """
        Called repeatedly on the main thread to drain the frame queue and update UI.

        Uses Tkinter's after() scheduler to avoid blocking the event loop.
        """
        try:
            msg_type, input_pil, output_pil, n_persons, n_sleeping, fps = (
                self._frame_queue.get_nowait()
            )
        except queue.Empty:
            self.root.after(self._POLL_INTERVAL_MS, self._poll_frame_queue)
            return

        if msg_type == _MSG_STOP:
            self._status_bar.update_status(mode=self._mode)
            return

        if input_pil:
            self._input_canvas.show_image(input_pil)
        if output_pil:
            self._output_canvas.show_image(output_pil)

        self._status_bar.update_status(
            mode=self._mode,
            frame=self._frame_count,
            persons=n_persons,
            sleeping=n_sleeping,
            fps=fps,
        )
        self.root.after(self._POLL_INTERVAL_MS, self._poll_frame_queue)

    # ─────────────────────────────────────────
    # Core detection pipeline (single frame)
    # ─────────────────────────────────────────

    def _process_frame(self, frame: np.ndarray, reset_state: bool = False):
        """
        Run the full detection pipeline on one BGR frame.

        Args:
            frame:       BGR numpy array from OpenCV.
            reset_state: If True, reset per-person state before processing
                         (used for single-image mode).

        Returns:
            Tuple of (annotated_bgr_frame, list_of_sleeping_ages).
        """
        face_det, drowsy_det, age_est = self._get_detectors()

        if reset_state:
            drowsy_det.reset()

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 1. Detect faces and get bounding boxes + landmarks
        detections = face_det.detect(rgb)

        # 2. Classify each person
        statuses = drowsy_det.classify(rgb, detections)

        # 3. Age estimation for sleeping persons
        sleeping_ages = []
        for det, status in zip(detections, statuses):
            if status["state"] == "SLEEPING":
                age = age_est.estimate(rgb, det["bbox"])
                status["age"] = age
                sleeping_ages.append(age)
            else:
                status["age"] = None

        # 4. Draw annotations
        annotated = draw_annotations(frame.copy(), detections, statuses)

        return annotated, sleeping_ages

    # ─────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────

    @staticmethod
    def _cv2_to_pil(bgr: np.ndarray) -> Image.Image:
        """
        Convert an OpenCV BGR frame to a PIL Image.

        Args:
            bgr: Numpy array in BGR colour order.

        Returns:
            PIL Image in RGB colour order.
        """
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def _display_frame(self, frame: np.ndarray, is_input: bool) -> None:
        """
        Display a BGR frame on the appropriate canvas.

        Args:
            frame:    BGR numpy array.
            is_input: If True, shows on input canvas; otherwise output canvas.
        """
        pil = self._cv2_to_pil(frame)
        if is_input:
            self._input_canvas.show_image(pil)
        else:
            self._output_canvas.show_image(pil)

    def _save_result(self) -> None:
        """Save the last annotated output image to a user-chosen file path."""
        if self._last_result_image is None:
            messagebox.showwarning("No Result", "No annotated result to save yet.")
            return

        path = filedialog.asksaveasfilename(
            title="Save Annotated Result",
            defaultextension=".png",
            filetypes=[
                ("PNG Image", "*.png"),
                ("JPEG Image", "*.jpg"),
                ("All Files", "*.*"),
            ],
        )
        if not path:
            return

        self._last_result_image.save(path)
        messagebox.showinfo("Saved", f"Result saved to:\n{path}")
        logger.info("Result saved: %s", path)

    def _on_close(self) -> None:
        """Handle window close: stop threads then destroy the Tk root."""
        self._stop_event.set()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
        self.root.destroy()

    # ─────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────

    def run(self) -> None:
        """Enter the Tkinter main event loop."""
        self.root.mainloop()
