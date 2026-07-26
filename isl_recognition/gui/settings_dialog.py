"""Settings dialog for ISL Recognition System.

PIN-protected dialog allowing admin to configure time windows
and change the access PIN. All changes are persisted via ConfigManager.
"""

import tkinter as tk
from tkinter import messagebox, ttk
from typing import Callable, Optional

from utils.config_manager import ConfigManager


class PinDialog(tk.Toplevel):
    """Modal dialog that prompts for a PIN entry.

    Displays a PIN input field and returns True if the correct
    PIN is entered, False otherwise.
    """

    def __init__(self, parent: tk.Widget, config_manager: ConfigManager) -> None:
        """Initialize PIN entry dialog.

        Args:
            parent: Parent Tkinter widget.
            config_manager: ConfigManager instance for PIN verification.
        """
        super().__init__(parent)
        self.config_manager = config_manager
        self.result: bool = False
        self.title("Enter PIN")
        self.resizable(False, False)
        self.grab_set()
        self.transient(parent)
        self._build_ui()
        self.wait_window(self)

    def _build_ui(self) -> None:
        """Build the PIN dialog widgets."""
        frame = ttk.Frame(self, padding=20)
        frame.pack(fill=tk.BOTH, expand=True)

        ttk.Label(frame, text="Enter Admin PIN:", font=("Segoe UI", 11)).pack(pady=(0, 8))

        self._pin_var = tk.StringVar()
        entry = ttk.Entry(
            frame, textvariable=self._pin_var, show="*", width=20, font=("Segoe UI", 12)
        )
        entry.pack(pady=(0, 12))
        entry.focus_set()
        entry.bind("<Return>", lambda e: self._verify())

        btn_frame = ttk.Frame(frame)
        btn_frame.pack()
        ttk.Button(btn_frame, text="OK", command=self._verify, width=10).pack(
            side=tk.LEFT, padx=4
        )
        ttk.Button(btn_frame, text="Cancel", command=self.destroy, width=10).pack(
            side=tk.LEFT, padx=4
        )

    def _verify(self) -> None:
        """Verify the entered PIN against the stored hash."""
        pin = self._pin_var.get()
        cfg = self.config_manager.load_config()
        stored_hash = cfg.get("pin_hash", "")

        if self.config_manager.verify_pin(pin, stored_hash):
            self.result = True
            self.destroy()
        else:
            messagebox.showerror("Wrong PIN", "Incorrect PIN. Access denied.", parent=self)
            self._pin_var.set("")


class SettingsDialog(tk.Toplevel):
    """Admin settings dialog for configuring time window and PIN.

    Allows authenticated administrators to modify the operational
    time window and change the access PIN.
    """

    def __init__(
        self,
        parent: tk.Widget,
        config_manager: ConfigManager,
        on_save: Optional[Callable] = None,
    ) -> None:
        """Initialize settings dialog.

        Args:
            parent: Parent Tkinter widget.
            config_manager: ConfigManager instance to read/write config.
            on_save: Optional callback invoked after settings are saved.
        """
        super().__init__(parent)
        self.config_manager = config_manager
        self.on_save = on_save
        self.title("⚙ Admin Settings")
        self.resizable(False, False)
        self.grab_set()
        self.transient(parent)

        cfg = config_manager.load_config()
        self._start_hour = tk.IntVar(value=cfg.get("start_hour", 18))
        self._end_hour = tk.IntVar(value=cfg.get("end_hour", 22))
        self._new_pin = tk.StringVar()
        self._confirm_pin = tk.StringVar()

        self._build_ui()
        self.wait_window(self)

    def _build_ui(self) -> None:
        """Build settings dialog widgets."""
        frame = ttk.Frame(self, padding=20)
        frame.pack(fill=tk.BOTH, expand=True)

        # Time window section
        ttk.Label(frame, text="Operational Time Window", font=("Segoe UI", 12, "bold")).grid(
            row=0, column=0, columnspan=2, pady=(0, 10), sticky="w"
        )

        ttk.Label(frame, text="Start Hour (0–23):").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Spinbox(
            frame, from_=0, to=23, textvariable=self._start_hour, width=8
        ).grid(row=1, column=1, sticky="w", padx=8)

        ttk.Label(frame, text="End Hour (0–23):").grid(row=2, column=0, sticky="w", pady=4)
        ttk.Spinbox(
            frame, from_=0, to=23, textvariable=self._end_hour, width=8
        ).grid(row=2, column=1, sticky="w", padx=8)

        ttk.Separator(frame, orient=tk.HORIZONTAL).grid(
            row=3, column=0, columnspan=2, sticky="ew", pady=14
        )

        # PIN change section
        ttk.Label(
            frame, text="Change PIN (leave blank to keep)", font=("Segoe UI", 12, "bold")
        ).grid(row=4, column=0, columnspan=2, pady=(0, 10), sticky="w")

        ttk.Label(frame, text="New PIN:").grid(row=5, column=0, sticky="w", pady=4)
        ttk.Entry(frame, textvariable=self._new_pin, show="*", width=20).grid(
            row=5, column=1, sticky="w", padx=8
        )

        ttk.Label(frame, text="Confirm PIN:").grid(row=6, column=0, sticky="w", pady=4)
        ttk.Entry(frame, textvariable=self._confirm_pin, show="*", width=20).grid(
            row=6, column=1, sticky="w", padx=8
        )

        ttk.Separator(frame, orient=tk.HORIZONTAL).grid(
            row=7, column=0, columnspan=2, sticky="ew", pady=14
        )

        btn_frame = ttk.Frame(frame)
        btn_frame.grid(row=8, column=0, columnspan=2)
        ttk.Button(btn_frame, text="Save", command=self._save, width=12).pack(
            side=tk.LEFT, padx=6
        )
        ttk.Button(btn_frame, text="Cancel", command=self.destroy, width=12).pack(
            side=tk.LEFT, padx=6
        )

    def _save(self) -> None:
        """Validate and persist settings changes."""
        try:
            start = int(self._start_hour.get())
            end = int(self._end_hour.get())
        except (ValueError, tk.TclError):
            messagebox.showerror("Invalid Input", "Hours must be integers 0–23.", parent=self)
            return

        if not (0 <= start <= 23) or not (0 <= end <= 23):
            messagebox.showerror("Invalid Range", "Hours must be between 0 and 23.", parent=self)
            return

        cfg = self.config_manager.load_config()
        cfg["start_hour"] = start
        cfg["end_hour"] = end

        new_pin = self._new_pin.get()
        confirm = self._confirm_pin.get()

        if new_pin:
            if len(new_pin) < 4:
                messagebox.showerror(
                    "Weak PIN", "PIN must be at least 4 characters.", parent=self
                )
                return
            if new_pin != confirm:
                messagebox.showerror(
                    "PIN Mismatch", "New PIN and confirmation do not match.", parent=self
                )
                return
            cfg["pin_hash"] = self.config_manager.hash_pin(new_pin)

        self.config_manager.save_config(cfg)
        messagebox.showinfo("Saved", "Settings saved successfully.", parent=self)

        if self.on_save:
            self.on_save(start, end)

        self.destroy()


def open_settings(
    parent: tk.Widget,
    config_manager: ConfigManager,
    on_save: Optional[Callable] = None,
) -> None:
    """Show PIN dialog then open settings if authentication passes.

    Args:
        parent: Parent Tkinter widget.
        config_manager: ConfigManager instance.
        on_save: Optional callback invoked after settings are saved.
    """
    pin_dlg = PinDialog(parent, config_manager)
    if pin_dlg.result:
        SettingsDialog(parent, config_manager, on_save=on_save)
