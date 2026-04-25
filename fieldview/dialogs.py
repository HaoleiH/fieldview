"""
Dialog windows for adding charged objects.

Each object type has dynamically generated form fields.
"""

import customtkinter as ctk
from fieldview.physics import (
    PointCharge, LineCharge, ChargedRing, ChargedBlock,
    ChargedPlane, ChargedSphere, ConductorSphere,
)


# Object type → (class, fields definition)
# Each field: (label, default_value, tooltip)
OBJECT_TYPES = {
    "Point Charge": {
        "cls": PointCharge,
        "fields": [
            ("X position (m)", "0.0"),
            ("Y position (m)", "0.0"),
            ("Z position (m)", "0.0"),
            ("Charge (C)", "1e-6"),
        ],
        "constructor": lambda vals: PointCharge(
            float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3])
        ),
    },
    "Line Charge": {
        "cls": LineCharge,
        "fields": [
            ("X1 (m)", "-1.0"),
            ("Y1 (m)", "0.0"),
            ("Z1 (m)", "0.0"),
            ("X2 (m)", "1.0"),
            ("Y2 (m)", "0.0"),
            ("Z2 (m)", "0.0"),
            ("Linear density λ (C/m)", "1e-6"),
            ("Sample points", "80"),
        ],
        "constructor": lambda vals: LineCharge(
            float(vals[0]), float(vals[1]), float(vals[2]),
            float(vals[3]), float(vals[4]), float(vals[5]),
            float(vals[6]), n_samples=int(vals[7])
        ),
    },
    "Charged Ring": {
        "cls": ChargedRing,
        "fields": [
            ("Center X (m)", "0.0"),
            ("Center Y (m)", "0.0"),
            ("Center Z (m)", "0.0"),
            ("Radius (m)", "1.0"),
            ("Normal axis (x/y/z)", "z"),
            ("Charge (C)", "1e-6"),
            ("Sample points", "120"),
        ],
        "constructor": lambda vals: ChargedRing(
            float(vals[0]), float(vals[1]), float(vals[2]),
            float(vals[3]), vals[4].strip(), float(vals[5]),
            n_samples=int(vals[6])
        ),
    },
    "Charged Block": {
        "cls": ChargedBlock,
        "fields": [
            ("Center X (m)", "0.0"),
            ("Center Y (m)", "0.0"),
            ("Center Z (m)", "0.0"),
            ("Width (m) – x", "1.0"),
            ("Height (m) – y", "1.0"),
            ("Depth (m) – z", "1.0"),
            ("Charge (C)", "1e-6"),
            ("Points per dim (N³ total)", "8"),
        ],
        "constructor": lambda vals: ChargedBlock(
            float(vals[0]), float(vals[1]), float(vals[2]),
            float(vals[3]), float(vals[4]), float(vals[5]),
            float(vals[6]), n_per_dim=int(vals[7])
        ),
    },
    "Charged Plane": {
        "cls": ChargedPlane,
        "fields": [
            ("Normal axis (x/y/z)", "z"),
            ("Offset (m)", "0.0"),
            ("Surface density σ (C/m²)", "1e-8"),
        ],
        "constructor": lambda vals: ChargedPlane(
            vals[0].strip(), float(vals[1]), float(vals[2])
        ),
    },
    "Charged Sphere": {
        "cls": ChargedSphere,
        "fields": [
            ("Center X (m)", "0.0"),
            ("Center Y (m)", "0.0"),
            ("Center Z (m)", "0.0"),
            ("Radius (m)", "0.5"),
            ("Charge (C)", "1e-6"),
        ],
        "constructor": lambda vals: ChargedSphere(
            float(vals[0]), float(vals[1]), float(vals[2]),
            float(vals[3]), float(vals[4])
        ),
    },
    "Conductor (Voltage)": {
        "cls": ConductorSphere,
        "fields": [
            ("Center X (m)", "0.0"),
            ("Center Y (m)", "0.0"),
            ("Center Z (m)", "0.0"),
            ("Radius (m)", "0.5"),
            ("Voltage (V)", "100.0"),
        ],
        "constructor": lambda vals: ConductorSphere(
            float(vals[0]), float(vals[1]), float(vals[2]),
            float(vals[3]), float(vals[4])
        ),
    },
}


class AddObjectDialog(ctk.CTkToplevel):
    """Modal dialog for adding a new charged object."""

    def __init__(self, parent, callback):
        """
        Parameters
        ----------
        parent : widget
        callback : callable(ChargedObject)
            Called with the created object when user confirms.
        """
        super().__init__(parent)
        self.callback = callback
        self.result = None
        self.entry_widgets = []

        self.title("Add Charged Object")
        self.geometry("460x650")
        self.resizable(False, True)
        self.configure(fg_color="#16213e")

        # Grab focus
        self.transient(parent)
        self.grab_set()

        self._build_ui()
        self.after(100, self.lift)

    def _build_ui(self):
        # Title
        ctk.CTkLabel(
            self, text="Add New Object", font=("Segoe UI", 18, "bold"),
            text_color="#e94560"
        ).pack(pady=(16, 8))

        # Type selector
        type_frame = ctk.CTkFrame(self, fg_color="transparent")
        type_frame.pack(fill="x", padx=20, pady=(0, 8))
        ctk.CTkLabel(type_frame, text="Type:", font=("Segoe UI", 13),
                     text_color="#a0a0c0").pack(side="left", padx=(0, 10))

        self.type_var = ctk.StringVar(value="Point Charge")
        self.type_menu = ctk.CTkOptionMenu(
            type_frame, variable=self.type_var,
            values=list(OBJECT_TYPES.keys()),
            command=self._on_type_change,
            width=260,
            fg_color="#0f3460", button_color="#e94560",
            button_hover_color="#c73e54",
            dropdown_fg_color="#16213e",
            dropdown_hover_color="#0f3460",
        )
        self.type_menu.pack(side="left", fill="x", expand=True)

        # Scrollable form frame
        self.form_frame = ctk.CTkScrollableFrame(
            self, fg_color="#0f3460", corner_radius=10,
            scrollbar_button_color="#e94560",
        )
        self.form_frame.pack(fill="both", expand=True, padx=20, pady=8)

        # Buttons
        btn_frame = ctk.CTkFrame(self, fg_color="transparent")
        btn_frame.pack(fill="x", padx=20, pady=(8, 16))

        ctk.CTkButton(
            btn_frame, text="Cancel", width=100,
            fg_color="#333", hover_color="#555",
            command=self.destroy
        ).pack(side="right", padx=(8, 0))

        ctk.CTkButton(
            btn_frame, text="Add Object", width=140,
            fg_color="#e94560", hover_color="#c73e54",
            command=self._on_add
        ).pack(side="right")

        # Build initial fields
        self._build_fields("Point Charge")

    def _on_type_change(self, type_name):
        self._build_fields(type_name)

    def _build_fields(self, type_name):
        # Clear existing
        for w in self.form_frame.winfo_children():
            w.destroy()
        self.entry_widgets.clear()

        fields = OBJECT_TYPES[type_name]["fields"]
        for label_text, default in fields:
            row = ctk.CTkFrame(self.form_frame, fg_color="transparent")
            row.pack(fill="x", pady=4)
            ctk.CTkLabel(
                row, text=label_text, font=("Segoe UI", 12),
                text_color="#a0a0c0", anchor="w", width=200
            ).pack(side="left", padx=(4, 8))
            entry = ctk.CTkEntry(
                row, width=160, fg_color="#1a1a3e",
                border_color="#e94560", text_color="white",
                placeholder_text=default
            )
            entry.insert(0, default)
            entry.pack(side="right", padx=(0, 4))
            self.entry_widgets.append(entry)

    def _on_add(self):
        type_name = self.type_var.get()
        try:
            vals = [e.get() for e in self.entry_widgets]
            constructor = OBJECT_TYPES[type_name]["constructor"]
            obj = constructor(vals)
            self.result = obj
            if self.callback:
                self.callback(obj)
            self.destroy()
        except Exception as ex:
            # Show error
            err_label = ctk.CTkLabel(
                self.form_frame, text=f"Error: {ex}",
                text_color="#ff4444", font=("Segoe UI", 11)
            )
            err_label.pack(pady=4)
            self.after(3000, err_label.destroy)
