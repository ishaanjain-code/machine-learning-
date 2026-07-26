"""
app.py
Main GUI class for the Nationality Detection System.
Uses CustomTkinter for a modern dark-theme desktop application.
"""

import threading
import tkinter as tk
from tkinter import filedialog
from typing import Optional

import customtkinter as ctk
from PIL import Image, ImageTk

from utils.image_utils import is_valid_image, load_preview_image


# ── Colour palette (complements CustomTkinter dark theme) ────────────────────
ACCENT_BLUE   = "#4C9EFF"
ACCENT_GREEN  = "#2DCA73"
ACCENT_RED    = "#FF4C4C"
CARD_BG       = "#2B2B2B"
CARD_BORDER   = "#3A3A3A"
TEXT_PRIMARY  = "#FFFFFF"
TEXT_SECONDARY = "#AAAAAA"


class NationalityDetectionApp(ctk.CTk):
    """Main application window."""

    def __init__(self):
        super().__init__()

        self.title("🌍 Nationality Detection System")
        self.geometry("1100x700")
        self.minsize(900, 600)
        self.resizable(True, True)

        # State
        self._image_path: Optional[str] = None
        self._preview_photo: Optional[ImageTk.PhotoImage] = None
        self._result_widgets: list[ctk.CTkBaseClass] = []
        self._analysis_thread: Optional[threading.Thread] = None

        self._build_ui()

    # ── UI Construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        """Construct the two-column layout."""
        self.grid_columnconfigure(0, weight=0, minsize=480)
        self.grid_columnconfigure(1, weight=1, minsize=580)
        self.grid_rowconfigure(0, weight=1)

        self._build_left_column()
        self._build_right_column()

    def _build_left_column(self):
        """Left panel: title, upload, preview, clear."""
        left = ctk.CTkFrame(self, fg_color="transparent")
        left.grid(row=0, column=0, sticky="nsew", padx=(20, 10), pady=20)
        left.grid_rowconfigure(3, weight=1)
        left.grid_columnconfigure(0, weight=1)

        # Title
        ctk.CTkLabel(
            left,
            text="🌍 Nationality Detection",
            font=ctk.CTkFont(size=22, weight="bold"),
            text_color=ACCENT_BLUE,
        ).grid(row=0, column=0, pady=(0, 4), sticky="ew")

        ctk.CTkLabel(
            left,
            text="Upload a portrait image to analyse",
            font=ctk.CTkFont(size=13),
            text_color=TEXT_SECONDARY,
        ).grid(row=1, column=0, pady=(0, 14), sticky="ew")

        # Upload button
        self._upload_btn = ctk.CTkButton(
            left,
            text="📁  Upload Image",
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color=ACCENT_BLUE,
            hover_color="#2A7CE0",
            height=44,
            command=self._on_upload,
        )
        self._upload_btn.grid(row=2, column=0, sticky="ew", pady=(0, 12))

        # Preview frame
        preview_container = ctk.CTkFrame(
            left,
            width=420,
            height=420,
            fg_color=CARD_BG,
            border_color=CARD_BORDER,
            border_width=2,
            corner_radius=12,
        )
        preview_container.grid(row=3, column=0, sticky="nsew")
        preview_container.grid_propagate(False)
        preview_container.grid_rowconfigure(0, weight=1)
        preview_container.grid_columnconfigure(0, weight=1)

        self._preview_label = ctk.CTkLabel(
            preview_container,
            text="No image loaded\n\nClick '📁 Upload Image'\nto get started",
            font=ctk.CTkFont(size=13),
            text_color=TEXT_SECONDARY,
            image=None,
        )
        self._preview_label.grid(row=0, column=0)

        # Bottom buttons
        bottom_row = ctk.CTkFrame(left, fg_color="transparent")
        bottom_row.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        bottom_row.grid_columnconfigure((0, 1), weight=1)

        self._clear_btn = ctk.CTkButton(
            bottom_row,
            text="🗑️  Clear",
            fg_color="#555555",
            hover_color="#444444",
            height=36,
            command=self._on_clear,
        )
        self._clear_btn.grid(row=0, column=0, sticky="ew", padx=(0, 5))

        # Status label
        self._left_status = ctk.CTkLabel(
            left,
            text="",
            font=ctk.CTkFont(size=11),
            text_color=TEXT_SECONDARY,
        )
        self._left_status.grid(row=5, column=0, pady=(6, 0), sticky="ew")

    def _build_right_column(self):
        """Right panel: analyse button, progress bar, scrollable results."""
        right = ctk.CTkFrame(self, fg_color="transparent")
        right.grid(row=0, column=1, sticky="nsew", padx=(10, 20), pady=20)
        right.grid_rowconfigure(2, weight=1)
        right.grid_columnconfigure(0, weight=1)

        # Analyse button
        self._analyse_btn = ctk.CTkButton(
            right,
            text="🔍  Analyse Image",
            font=ctk.CTkFont(size=15, weight="bold"),
            fg_color=ACCENT_GREEN,
            hover_color="#1CA85A",
            height=48,
            state="disabled",
            command=self._on_analyse,
        )
        self._analyse_btn.grid(row=0, column=0, sticky="ew", pady=(0, 10))

        # Progress bar (hidden by default)
        self._progress = ctk.CTkProgressBar(right, mode="indeterminate", height=6)
        self._progress.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        self._progress.grid_remove()

        # Scrollable results frame
        self._results_frame = ctk.CTkScrollableFrame(
            right,
            fg_color="transparent",
            label_text="",
        )
        self._results_frame.grid(row=2, column=0, sticky="nsew")
        self._results_frame.grid_columnconfigure(0, weight=1)

        # Placeholder text
        self._placeholder_label = ctk.CTkLabel(
            self._results_frame,
            text="Results will appear here after analysis.",
            font=ctk.CTkFont(size=13),
            text_color=TEXT_SECONDARY,
        )
        self._placeholder_label.grid(row=0, column=0, pady=40)

    # ── Event Handlers ────────────────────────────────────────────────────────

    def _on_upload(self):
        """Open a file dialog and load the selected image."""
        path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return

        valid, err_msg = is_valid_image(path)
        if not valid:
            self._show_left_status(f"❌ {err_msg}", error=True)
            return

        self._image_path = path
        self._update_preview(path)
        self._analyse_btn.configure(state="normal")
        self._clear_output()
        self._show_left_status(f"✅ Loaded: {path.split('/')[-1]}")

    def _on_clear(self):
        """Reset the preview and output panels."""
        self._image_path = None
        self._preview_photo = None
        self._preview_label.configure(
            image=None,
            text="No image loaded\n\nClick '📁 Upload Image'\nto get started",
        )
        self._analyse_btn.configure(state="disabled")
        self._clear_output()
        self._show_left_status("")

    def _on_analyse(self):
        """Start analysis in a background thread."""
        if not self._image_path:
            return
        if self._analysis_thread and self._analysis_thread.is_alive():
            return  # Already running

        self._analyse_btn.configure(state="disabled")
        self._clear_output()
        self._show_progress(True)

        path = self._image_path

        def worker():
            from models.face_analyzer import analyze_face        # noqa: PLC0415
            from models.colour_detector import detect_dress_colour  # noqa: PLC0415

            result = analyze_face(path)

            if "error" not in result:
                category = result.get("nationality_category", "Other")
                show_dress = category in ("Indian", "African")
                if show_dress:
                    colour_data = detect_dress_colour(path, result.get("face_region"))
                    result["dress_colour"] = colour_data

            self.after(0, lambda r=result: self._on_analysis_done(r))

        self._analysis_thread = threading.Thread(target=worker, daemon=True)
        self._analysis_thread.start()

    # ── GUI Update Helpers ────────────────────────────────────────────────────

    def _update_preview(self, path: str):
        """Load and display the image in the preview panel."""
        try:
            pil_img = load_preview_image(path, max_size=400)
            self._preview_photo = ctk.CTkImage(
                light_image=pil_img,
                dark_image=pil_img,
                size=(pil_img.width, pil_img.height),
            )
            self._preview_label.configure(image=self._preview_photo, text="")
        except Exception as exc:  # noqa: BLE001
            self._show_left_status(f"⚠️ Preview error: {exc}", error=True)

    def _on_analysis_done(self, result: dict):
        """Called on the main thread when analysis is complete."""
        self._show_progress(False)
        self._analyse_btn.configure(state="normal")
        self._render_results(result)

    def _show_progress(self, visible: bool):
        if visible:
            self._progress.grid()
            self._progress.start()
        else:
            self._progress.stop()
            self._progress.grid_remove()

    def _show_left_status(self, text: str, error: bool = False):
        color = ACCENT_RED if error else TEXT_SECONDARY
        self._left_status.configure(text=text, text_color=color)

    def _clear_output(self):
        """Remove all result widgets from the scrollable frame."""
        for w in self._result_widgets:
            w.destroy()
        self._result_widgets.clear()
        if self._placeholder_label.winfo_exists():
            self._placeholder_label.grid(row=0, column=0, pady=40)

    # ── Result Rendering ──────────────────────────────────────────────────────

    def _render_results(self, data: dict):
        """Build result cards from the analysis dict."""
        # Hide placeholder
        if self._placeholder_label.winfo_exists():
            self._placeholder_label.grid_remove()

        row_idx = 0

        if "error" in data:
            self._add_error_card(data["error"], row_idx)
            return

        # Notice (multiple faces)
        if "notice" in data:
            notice = self._make_card(row_idx, "ℹ️  Notice", ACCENT_BLUE)
            self._add_field(notice, data["notice"])
            row_idx += 1

        # ── Nationality card ──────────────────────────────────────────────────
        nat_card = self._make_card(row_idx, "🌍  Nationality", ACCENT_BLUE)
        category = data.get("nationality_category", "Other")
        raw = data.get("nationality_raw", "—")
        self._add_field(nat_card, f"Category:  {category}")
        self._add_field(nat_card, f"Raw prediction:  {raw.title()}")
        row_idx += 1

        # ── Emotion card ──────────────────────────────────────────────────────
        emo_card = self._make_card(row_idx, "😊  Emotion", "#FFB347")
        dominant = data.get("emotion", "—")
        self._add_field(emo_card, f"Dominant:  {dominant.title()}")
        scores: dict = data.get("emotion_scores", {})
        for emo_name, pct in sorted(scores.items(), key=lambda x: -x[1]):
            self._add_progress_field(emo_card, emo_name.title(), pct)
        row_idx += 1

        # ── Age card (Indian or American) ─────────────────────────────────────
        if category in ("Indian", "American"):
            age = data.get("age")
            age_card = self._make_card(row_idx, "🎂  Age", "#C77DFF")
            if age is not None:
                self._add_field(age_card, f"Estimated age:  {age} ± 3 years")
            else:
                self._add_field(age_card, "Age could not be determined.")
            row_idx += 1

        # ── Dress colour card (Indian or African) ─────────────────────────────
        if category in ("Indian", "African"):
            colour_data: dict = data.get("dress_colour", {})
            col_card = self._make_card(row_idx, "👗  Dress Colour", "#FF6EB4")

            colour_name = colour_data.get("colour_name", "Unknown")
            hex_code    = colour_data.get("hex_code", "#808080")

            self._add_field(col_card, f"Colour:  {colour_name}")
            self._add_field(col_card, f"Hex code:  {hex_code}")

            # Visual colour swatch
            swatch_row = ctk.CTkFrame(col_card, fg_color="transparent")
            swatch_row.pack(anchor="w", padx=10, pady=(4, 6))

            try:
                swatch = tk.Canvas(
                    swatch_row,
                    width=48,
                    height=48,
                    highlightthickness=1,
                    highlightbackground="#555555",
                    bg=hex_code,
                )
                swatch.pack(side="left")
                ctk.CTkLabel(
                    swatch_row,
                    text=f"  ← {colour_name}",
                    font=ctk.CTkFont(size=12),
                    text_color=TEXT_SECONDARY,
                ).pack(side="left")
            except Exception:  # noqa: BLE001
                self._add_field(col_card, f"(Swatch: {hex_code})")

            self._result_widgets.append(col_card)
            row_idx += 1

    # ── Card Builder Helpers ──────────────────────────────────────────────────

    def _make_card(self, row: int, title: str, accent: str) -> ctk.CTkFrame:
        """Create a result card frame in the scrollable area."""
        card = ctk.CTkFrame(
            self._results_frame,
            fg_color=CARD_BG,
            border_color=accent,
            border_width=2,
            corner_radius=10,
        )
        card.grid(row=row, column=0, sticky="ew", pady=(0, 10), padx=4)
        card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            card,
            text=title,
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=accent,
            anchor="w",
        ).pack(anchor="w", padx=12, pady=(10, 4))

        self._result_widgets.append(card)
        return card

    def _add_field(self, card: ctk.CTkFrame, text: str):
        """Add a plain text field inside a card."""
        ctk.CTkLabel(
            card,
            text=text,
            font=ctk.CTkFont(size=13),
            text_color=TEXT_PRIMARY,
            anchor="w",
            wraplength=460,
        ).pack(anchor="w", padx=14, pady=2)

    def _add_progress_field(self, card: ctk.CTkFrame, label: str, value: float):
        """Add a labelled progress bar (emotion score) inside a card."""
        row_frame = ctk.CTkFrame(card, fg_color="transparent")
        row_frame.pack(fill="x", padx=14, pady=2)
        row_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            row_frame,
            text=f"{label:<12}",
            font=ctk.CTkFont(size=12, family="Courier"),
            text_color=TEXT_SECONDARY,
            width=90,
        ).grid(row=0, column=0, sticky="w")

        bar = ctk.CTkProgressBar(row_frame, height=12, corner_radius=4)
        bar.set(max(0.0, min(1.0, value / 100.0)))
        bar.grid(row=0, column=1, sticky="ew", padx=(6, 6))

        ctk.CTkLabel(
            row_frame,
            text=f"{value:.1f}%",
            font=ctk.CTkFont(size=12),
            text_color=TEXT_SECONDARY,
            width=48,
        ).grid(row=0, column=2, sticky="e")

    def _add_error_card(self, message: str, row: int):
        """Display a red error card in the output panel."""
        card = ctk.CTkFrame(
            self._results_frame,
            fg_color="#3D1515",
            border_color=ACCENT_RED,
            border_width=2,
            corner_radius=10,
        )
        card.grid(row=row, column=0, sticky="ew", pady=(0, 10), padx=4)

        ctk.CTkLabel(
            card,
            text="⚠️  Error",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=ACCENT_RED,
            anchor="w",
        ).pack(anchor="w", padx=12, pady=(10, 4))

        ctk.CTkLabel(
            card,
            text=message,
            font=ctk.CTkFont(size=13),
            text_color="#FF9999",
            anchor="w",
            wraplength=460,
        ).pack(anchor="w", padx=14, pady=(0, 10))

        self._result_widgets.append(card)
