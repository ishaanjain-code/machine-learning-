"""Upload tab for ISL Recognition System.

Allows users to browse and load static images (JPG/PNG/BMP),
preview them, and run ISL classification with a confidence bar chart.
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Optional

import cv2
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageTk  # noqa: E402

from model.predictor import ISLPredictor  # noqa: E402
from utils.hand_detector import HandDetector  # noqa: E402


PREVIEW_SIZE = (320, 240)
SUPPORTED_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


class UploadTab(ttk.Frame):
    """Image upload and prediction tab.

    Provides file browsing, image preview, hand detection,
    ISL classification, and an embedded confidence bar chart.
    """

    def __init__(
        self,
        parent: tk.Widget,
        predictor: ISLPredictor,
        on_prediction: Optional[Callable[[str, float], None]] = None,
        **kwargs,
    ) -> None:
        """Initialize the upload tab.

        Args:
            parent: Parent Tkinter widget.
            predictor: Loaded ISLPredictor for inference.
            on_prediction: Optional callback invoked with (label, confidence).
            **kwargs: Additional keyword arguments passed to Frame.
        """
        super().__init__(parent, **kwargs)
        self.predictor = predictor
        self.on_prediction = on_prediction
        self._hand_detector = HandDetector()
        self._current_image: Optional[np.ndarray] = None
        self._figure: Optional[plt.Figure] = None
        self._chart_canvas: Optional[FigureCanvasTkAgg] = None
        self._build_ui()

    def _build_ui(self) -> None:
        """Build upload tab widgets."""
        left = ttk.Frame(self)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        right = ttk.Frame(self)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        # ── Left: controls + preview ──────────────────────────────────────────
        btn_row = ttk.Frame(left)
        btn_row.pack(fill=tk.X, pady=(0, 8))

        ttk.Button(btn_row, text="📂 Browse File", command=self._browse, width=16).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        self._predict_btn = ttk.Button(
            btn_row,
            text="🔍 Predict",
            command=self._predict,
            width=14,
            state=tk.DISABLED,
        )
        self._predict_btn.pack(side=tk.LEFT)

        # File path label
        self._path_var = tk.StringVar(value="No file selected")
        ttk.Label(left, textvariable=self._path_var, foreground="gray", wraplength=340).pack(
            pady=(0, 8)
        )

        # Image preview canvas
        self._preview_canvas = tk.Canvas(
            left, width=PREVIEW_SIZE[0], height=PREVIEW_SIZE[1], bg="#1a1a2e"
        )
        self._preview_canvas.pack()

        # Result labels
        self._result_var = tk.StringVar(value="—")
        ttk.Label(left, textvariable=self._result_var, font=("Segoe UI", 14, "bold")).pack(
            pady=(10, 2)
        )
        self._conf_var = tk.StringVar(value="")
        ttk.Label(left, textvariable=self._conf_var, font=("Segoe UI", 11)).pack()

        # ── Right: confidence bar chart ───────────────────────────────────────
        chart_label = ttk.Label(right, text="Confidence Chart", font=("Segoe UI", 11, "bold"))
        chart_label.pack(pady=(0, 6))

        self._figure, self._ax = plt.subplots(figsize=(4, 4))
        self._figure.patch.set_facecolor("#f0f0f0")
        self._ax.set_facecolor("#f0f0f0")
        self._ax.set_title("Top-5 Predictions")
        self._ax.set_xlabel("Confidence")

        self._chart_canvas = FigureCanvasTkAgg(self._figure, master=right)
        self._chart_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _browse(self) -> None:
        """Open file dialog and load selected image."""
        path = filedialog.askopenfilename(
            title="Select Hand Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return

        ext = path.lower().rsplit(".", 1)[-1]
        if f".{ext}" not in SUPPORTED_EXTS:
            messagebox.showerror(
                "Unsupported Format",
                f"The file format '.{ext}' is not supported.\n"
                "Please select a JPG, PNG, or BMP image.",
            )
            return

        img = cv2.imread(path)
        if img is None:
            messagebox.showerror(
                "Load Error",
                "Could not read the image file.\n"
                "The file may be corrupted or in an unsupported format.",
            )
            return

        self._current_image = img
        self._path_var.set(path)
        self._result_var.set("—")
        self._conf_var.set("")
        self._predict_btn.config(state=tk.NORMAL)
        self._show_preview(img)

    def _show_preview(self, bgr_img: np.ndarray) -> None:
        """Render image thumbnail in the preview canvas.

        Args:
            bgr_img: BGR image array to preview.
        """
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        pil.thumbnail(PREVIEW_SIZE, Image.LANCZOS)
        photo = ImageTk.PhotoImage(pil)
        self._preview_canvas.delete("all")
        cw = PREVIEW_SIZE[0]
        ch = PREVIEW_SIZE[1]
        x = (cw - pil.width) // 2
        y = (ch - pil.height) // 2
        self._preview_canvas.create_image(x, y, anchor=tk.NW, image=photo)
        self._preview_canvas._photo = photo

    def _predict(self) -> None:
        """Run hand detection and ISL classification on loaded image."""
        if self._current_image is None:
            return

        if not self.predictor.is_loaded():
            messagebox.showerror(
                "Model Not Loaded",
                "The ISL model is not loaded.\n"
                "Please ensure models/isl_model.h5 and models/label_map.json exist.\n"
                "Run: python model/train_model.py --data_dir data/raw --epochs 30",
            )
            return

        annotated, results = self._hand_detector.process_image(self._current_image)

        if not self._hand_detector.has_hand(results):
            self._result_var.set("No hand detected")
            self._conf_var.set("")
            self._show_preview(annotated)
            return

        self._show_preview(annotated)
        roi = self._hand_detector.extract_roi(self._current_image, results)
        if roi is None:
            self._result_var.set("Could not extract hand ROI")
            return

        pred = self.predictor.predict(roi)
        if pred is None:
            self._result_var.set("Prediction failed")
            return

        label, confidence, top5 = pred
        self._result_var.set(f"Prediction: {label}")
        self._conf_var.set(f"Confidence: {confidence * 100:.1f}%")

        self._update_chart(top5)

        if self.on_prediction:
            self.on_prediction(label, confidence)

    def _update_chart(self, top5: list) -> None:
        """Redraw the confidence bar chart with top-5 predictions.

        Args:
            top5: List of (label, confidence) tuples.
        """
        self._ax.clear()
        if not top5:
            self._chart_canvas.draw()
            return

        labels = [item[0] for item in top5][::-1]
        values = [item[1] * 100 for item in top5][::-1]
        colors = ["#4CAF50" if i == len(labels) - 1 else "#2196F3"
                  for i in range(len(labels))]

        bars = self._ax.barh(labels, values, color=colors)
        self._ax.set_xlim(0, 100)
        self._ax.set_xlabel("Confidence (%)")
        self._ax.set_title("Top-5 Predictions")

        for bar, val in zip(bars, values):
            self._ax.text(
                min(val + 1, 95), bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=8
            )

        self._figure.tight_layout()
        self._chart_canvas.draw()
