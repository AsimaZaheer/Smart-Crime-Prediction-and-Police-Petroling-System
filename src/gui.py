import tkinter as tk
import webbrowser
from pathlib import Path
from threading import Thread
from tkinter import filedialog, messagebox, ttk

import matplotlib.pyplot as plt
import networkx as nx
import seaborn as sns
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from .config import DATASET_PATH
from .emergency import find_emergency_response
from .ml_pipeline import predict_crime_risk
from .system import run_system

WELCOME_REDIRECT_SECONDS = 10
SIDEBAR_WIDTH = 230
MENU_ITEMS = [
    ("Summary", "summary"),
    ("Hotspots", "hotspots"),
    ("Analytics", "analytics"),
    ("Heatmap", "heatmap"),
    ("Prediction", "prediction"),
    ("Patrol Graph", "graph"),
    ("Assignments", "assignments"),
    ("Emergency", "emergency"),
    ("Forecast", "forecast"),
]


class ScrollableFrame(ttk.Frame):
    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self.canvas = tk.Canvas(self, highlightthickness=0, bg="#e5eefc")
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas, style="Panel.TFrame")

        self.inner.bind(
            "<Configure>",
            lambda _event: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )
        self.canvas_window = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self.inner.bind("<Enter>", self._bind_mousewheel)
        self.inner.bind("<Leave>", self._unbind_mousewheel)

    def _on_canvas_resize(self, event):
        self.canvas.itemconfigure(self.canvas_window, width=event.width)

    def _bind_mousewheel(self, _event):
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)

    def _unbind_mousewheel(self, _event):
        self.canvas.unbind_all("<MouseWheel>")

    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")


class SmartPoliceApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Smart Police Patrol System")
        self.geometry("1500x980")
        self.minsize(1280, 800)
        self.configure(bg="#0f172a")

        self.result = None
        self.chart_canvases = {}
        self.menu_buttons = {}
        self.active_view = None
        self.welcome_countdown = WELCOME_REDIRECT_SECONDS
        self.welcome_timer_id = None

        self.dataset_var = tk.StringVar(value=str(DATASET_PATH))
        self.rows_var = tk.StringVar(value="0")
        self.accuracy_var = tk.StringVar(value="0%")
        self.precision_var = tk.StringVar(value="0%")
        self.recall_var = tk.StringVar(value="0%")
        self.f1_var = tk.StringVar(value="0%")
        self.hotspots_var = tk.StringVar(value="0")
        self.assignments_var = tk.StringVar(value="0")
        self.model_var = tk.StringVar(value="Random Forest")
        self.loading_var = tk.StringVar(value="Welcome! Dashboard will open automatically.")
        self.heatmap_path_var = tk.StringVar(value="Heatmap file will be generated after running the system.")
        self.prediction_output_var = tk.StringVar(value="Run the system first, then predict a custom incident.")
        self.emergency_output_var = tk.StringVar(value="Select an area and press EMERGENCY to dispatch nearest unit.")
        self.forecast_method_var = tk.StringVar(value="Forecasting method: not available yet")
        self.welcome_countdown_var = tk.StringVar(
            value=f"Redirecting to dashboard in {WELCOME_REDIRECT_SECONDS} seconds..."
        )

        self.prediction_area_var = tk.StringVar()
        self.prediction_hour_var = tk.StringVar(value="18")
        self.prediction_crime_type_var = tk.StringVar()
        self.emergency_area_var = tk.StringVar()

        self.is_running = False

        self._configure_styles()
        self._build_layout()
        self._start_welcome_countdown()

    def _configure_styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Card.TFrame", background="#111827", relief="flat")
        style.configure("Panel.TFrame", background="#e5eefc")
        style.configure("Welcome.TFrame", background="#0f172a")
        style.configure("Sidebar.TFrame", background="#0b1120")
        style.configure("Header.TLabel", background="#111827", foreground="white", font=("Segoe UI", 20, "bold"))
        style.configure("SubHeader.TLabel", background="#111827", foreground="#cbd5e1", font=("Segoe UI", 10))
        style.configure("CardTitle.TLabel", background="#111827", foreground="#93c5fd", font=("Segoe UI", 9, "bold"))
        style.configure("CardValue.TLabel", background="#111827", foreground="white", font=("Segoe UI", 15, "bold"))
        style.configure("Primary.TButton", font=("Segoe UI", 10, "bold"), padding=10)
        style.map(
            "Primary.TButton",
            background=[("active", "#1d4ed8"), ("!disabled", "#2563eb")],
            foreground=[("!disabled", "white")],
        )
        style.configure("Secondary.TButton", font=("Segoe UI", 10, "bold"), padding=10)
        style.configure("Danger.TButton", font=("Segoe UI", 11, "bold"), padding=10)
        style.map(
            "Danger.TButton",
            background=[("active", "#b91c1c"), ("!disabled", "#dc2626")],
            foreground=[("!disabled", "white")],
        )
        style.configure("Treeview", font=("Segoe UI", 10), rowheight=28)
        style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"))

    def _build_layout(self):
        self.screen_container = ttk.Frame(self, style="Panel.TFrame")
        self.screen_container.pack(fill="both", expand=True)
        self.welcome_screen = ttk.Frame(self.screen_container, style="Welcome.TFrame", padding=32)
        self.dashboard_screen = ttk.Frame(self.screen_container, style="Panel.TFrame")
        self._build_welcome_screen()
        self._build_dashboard()
        self._show_welcome_screen()

    def _build_welcome_screen(self):
        self.welcome_screen.columnconfigure(0, weight=3)
        self.welcome_screen.columnconfigure(1, weight=2)
        self.welcome_screen.rowconfigure(0, weight=1)

        hero_panel = tk.Frame(
            self.welcome_screen,
            bg="#111827",
            highlightthickness=1,
            highlightbackground="#1e293b",
            padx=34,
            pady=34,
        )
        hero_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 14))

        welcome_banner = tk.Frame(hero_panel, bg="#1e3a8a", padx=18, pady=14)
        welcome_banner.pack(fill="x", pady=(0, 18))
        tk.Label(
            welcome_banner,
            text="Welcome!",
            bg="#1e3a8a",
            fg="#ffffff",
            font=("Segoe UI", 22, "bold"),
        ).pack(anchor="w")
        tk.Label(
            welcome_banner,
            text="Welcome to the Smart Police Patrol System. Crime analysis, prediction, and emergency response — all in one place.",
            bg="#1e3a8a",
            fg="#dbeafe",
            font=("Segoe UI", 11),
            justify="left",
            wraplength=520,
        ).pack(anchor="w", pady=(6, 0))

        tk.Label(
            hero_panel,
            text="SMART POLICE\nPATROL SYSTEM",
            bg="#111827",
            fg="#f8fafc",
            font=("Segoe UI", 28, "bold"),
            justify="left",
        ).pack(anchor="w", pady=(12, 10))
        tk.Label(
            hero_panel,
            text="AI based crime analysis, hotspot detection, emergency dispatch, live charts aur forecasting ek single command center mein.",
            bg="#111827",
            fg="#cbd5e1",
            font=("Segoe UI", 12),
            justify="left",
            wraplength=560,
        ).pack(anchor="w", pady=(0, 20))

        badge_row = tk.Frame(hero_panel, bg="#111827")
        badge_row.pack(anchor="w", pady=(0, 20))
        for text in ["ML Prediction", "Heatmap", "Emergency Alert", "Crime Forecasting"]:
            tk.Label(
                badge_row,
                text=text,
                bg="#1d4ed8",
                fg="white",
                font=("Segoe UI", 10, "bold"),
                padx=12,
                pady=8,
            ).pack(side="left", padx=(0, 10))

        countdown_frame = tk.Frame(hero_panel, bg="#1e3a8a", padx=16, pady=12)
        countdown_frame.pack(fill="x", pady=(0, 16))
        tk.Label(
            countdown_frame,
            textvariable=self.welcome_countdown_var,
            bg="#1e3a8a",
            fg="#ffffff",
            font=("Segoe UI", 11, "bold"),
        ).pack(anchor="w")

        actions = tk.Frame(hero_panel, bg="#111827")
        actions.pack(anchor="w", pady=(8, 0))
        ttk.Button(actions, text="Enter Dashboard Now", style="Primary.TButton", command=self._show_dashboard).pack(
            side="left", padx=(0, 10)
        )
        ttk.Button(actions, text="Exit", style="Secondary.TButton", command=self.destroy).pack(side="left")

        info_panel = tk.Frame(
            self.welcome_screen,
            bg="#0b1120",
            highlightthickness=1,
            highlightbackground="#1e3a8a",
            padx=24,
            pady=28,
        )
        info_panel.grid(row=0, column=1, sticky="nsew")

        tk.Label(info_panel, text="Modules", bg="#0b1120", fg="#f8fafc", font=("Segoe UI", 18, "bold")).pack(
            anchor="w", pady=(0, 16)
        )
        module_cards = [
            ("Evaluation", "Accuracy, Precision, Recall, F1-score, classification report aur confusion matrix."),
            ("Prediction", "Area, Hour, Crime Type select karo — Risk = High/Medium/Low aur Probability milegi."),
            ("Dashboard", "Crime type distribution, crimes by month/hour aur top dangerous areas charts."),
            ("Forecasting", "Next 24 hours aur next week — ARIMA, Prophet aur LSTM ensemble forecasts."),
        ]
        for title, body in module_cards:
            card = tk.Frame(info_panel, bg="#111827", padx=14, pady=12)
            card.pack(fill="x", pady=(0, 12))
            tk.Label(card, text=title, bg="#111827", fg="#93c5fd", font=("Segoe UI", 11, "bold")).pack(anchor="w")
            tk.Label(
                card,
                text=body,
                bg="#111827",
                fg="#cbd5e1",
                font=("Segoe UI", 10),
                justify="left",
                wraplength=320,
            ).pack(anchor="w", pady=(4, 0))

    def _build_dashboard(self):
        self.dashboard_screen.columnconfigure(1, weight=1)
        self.dashboard_screen.rowconfigure(0, weight=1)

        sidebar = tk.Frame(self.dashboard_screen, bg="#0b1120", width=SIDEBAR_WIDTH)
        sidebar.grid(row=0, column=0, sticky="ns")
        sidebar.grid_propagate(False)

        tk.Label(
            sidebar,
            text="COMMAND\nCENTER",
            bg="#0b1120",
            fg="#f8fafc",
            font=("Segoe UI", 14, "bold"),
            justify="left",
            padx=18,
        ).pack(anchor="w", pady=(22, 8))

        tk.Label(
            sidebar,
            text="Navigation",
            bg="#0b1120",
            fg="#64748b",
            font=("Segoe UI", 9, "bold"),
            padx=18,
        ).pack(anchor="w", pady=(0, 8))

        for label, key in MENU_ITEMS:
            button = tk.Button(
                sidebar,
                text=label,
                anchor="w",
                padx=18,
                pady=12,
                bg="#111827",
                fg="#e2e8f0",
                activebackground="#1d4ed8",
                activeforeground="white",
                relief="flat",
                font=("Segoe UI", 10, "bold"),
                command=lambda view=key: self._show_view(view),
            )
            button.pack(fill="x", padx=12, pady=3)
            self.menu_buttons[key] = button

        tk.Frame(sidebar, bg="#0b1120", height=20).pack(fill="x", expand=True)
        ttk.Button(sidebar, text="Back to Welcome", style="Secondary.TButton", command=self._show_welcome_screen).pack(
            fill="x", padx=12, pady=(0, 18)
        )

        right_panel = ttk.Frame(self.dashboard_screen, style="Panel.TFrame")
        right_panel.grid(row=0, column=1, sticky="nsew")
        right_panel.rowconfigure(3, weight=1)
        right_panel.columnconfigure(0, weight=1)

        header = ttk.Frame(right_panel, style="Card.TFrame", padding=16)
        header.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 6))
        ttk.Label(header, text="AI Crime Prediction and Patrol Routing", style="Header.TLabel").pack(anchor="w")
        ttk.Label(
            header,
            text="Metrics, custom prediction, heatmap, emergency routing aur forecasting ek hi dashboard mein.",
            style="SubHeader.TLabel",
        ).pack(anchor="w", pady=(6, 0))

        controls = ttk.Frame(right_panel, style="Panel.TFrame", padding=12)
        controls.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 6))
        ttk.Label(controls, text="Dataset Path:", background="#e5eefc", font=("Segoe UI", 10, "bold")).grid(
            row=0, column=0, sticky="w"
        )
        self.dataset_entry = ttk.Entry(controls, textvariable=self.dataset_var)
        self.dataset_entry.grid(row=0, column=1, sticky="ew", padx=10)
        self.browse_button = ttk.Button(controls, text="Browse", command=self._browse_dataset)
        self.browse_button.grid(row=0, column=2, padx=6)
        self.run_button = ttk.Button(
            controls, text="Run Full System", style="Primary.TButton", command=self._run_pipeline
        )
        self.run_button.grid(row=0, column=3, padx=(10, 0))
        controls.columnconfigure(1, weight=1)

        status_bar = ttk.Frame(right_panel, style="Panel.TFrame", padding=(12, 2))
        status_bar.grid(row=2, column=0, sticky="ew", padx=12, pady=(0, 4))
        ttk.Label(
            status_bar,
            textvariable=self.loading_var,
            background="#e5eefc",
            foreground="#1d4ed8",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w")
        self.progress = ttk.Progressbar(status_bar, mode="indeterminate", length=260)
        self.progress.pack(anchor="w", pady=(6, 0))

        body = ttk.Frame(right_panel, style="Panel.TFrame")
        body.grid(row=3, column=0, sticky="nsew", padx=12, pady=(0, 12))
        body.rowconfigure(1, weight=1)
        body.columnconfigure(0, weight=1)

        stats_container = ttk.Frame(body, style="Panel.TFrame")
        stats_container.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        for col, (title, variable) in enumerate(
            [
                ("Rows", self.rows_var),
                ("Model", self.model_var),
                ("Accuracy", self.accuracy_var),
                ("Precision", self.precision_var),
                ("Recall", self.recall_var),
                ("F1", self.f1_var),
                ("Hotspots", self.hotspots_var),
                ("Units", self.assignments_var),
            ]
        ):
            card = ttk.Frame(stats_container, style="Card.TFrame", padding=10)
            card.grid(row=0, column=col, sticky="nsew", padx=3)
            stats_container.columnconfigure(col, weight=1)
            ttk.Label(card, text=title, style="CardTitle.TLabel").pack(anchor="w")
            ttk.Label(card, textvariable=variable, style="CardValue.TLabel").pack(anchor="w", pady=(4, 0))

        self.content_host = ttk.Frame(body, style="Panel.TFrame")
        self.content_host.grid(row=1, column=0, sticky="nsew")
        self.content_host.rowconfigure(0, weight=1)
        self.content_host.columnconfigure(0, weight=1)

        self.view_frames = {}
        for _, key in MENU_ITEMS:
            frame = ttk.Frame(self.content_host, style="Panel.TFrame")
            self.view_frames[key] = frame

        self._build_summary_tab()
        self._build_hotspots_tab()
        self._build_analytics_tab()
        self._build_heatmap_tab()
        self._build_prediction_tab()
        self._build_graph_tab()
        self._build_assignments_tab()
        self._build_emergency_tab()
        self._build_forecast_tab()
        self._show_view("summary")

    def _build_summary_tab(self):
        frame = self.view_frames["summary"]
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        self.summary_text = tk.Text(
            frame,
            wrap="word",
            font=("Consolas", 10),
            bg="#0b1120",
            fg="#e2e8f0",
            insertbackground="white",
            relief="flat",
            padx=12,
            pady=12,
        )
        self.summary_text.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)

    def _build_hotspots_tab(self):
        self.hotspots_scroll = ScrollableFrame(self.view_frames["hotspots"])
        self.hotspots_scroll.pack(fill="both", expand=True)
        self.hotspots_chart_host = ttk.Frame(self.hotspots_scroll.inner, style="Panel.TFrame", padding=8)
        self.hotspots_chart_host.pack(fill="both", expand=True)

    def _build_analytics_tab(self):
        self.analytics_scroll = ScrollableFrame(self.view_frames["analytics"])
        self.analytics_scroll.pack(fill="both", expand=True)
        self.analytics_chart_host = ttk.Frame(self.analytics_scroll.inner, style="Panel.TFrame", padding=8)
        self.analytics_chart_host.pack(fill="both", expand=True)

    def _build_heatmap_tab(self):
        frame = self.view_frames["heatmap"]
        top_frame = ttk.Frame(frame, style="Panel.TFrame", padding=10)
        top_frame.pack(fill="x")
        ttk.Button(top_frame, text="Open Folium Heatmap", style="Primary.TButton", command=self._open_heatmap_file).pack(
            side="left"
        )
        ttk.Button(
            top_frame, text="Open Plotly Map", style="Secondary.TButton", command=self._open_plotly_map_file
        ).pack(side="left", padx=(8, 0))
        ttk.Label(
            top_frame,
            textvariable=self.heatmap_path_var,
            background="#e5eefc",
            font=("Segoe UI", 10),
        ).pack(side="left", padx=12)

        self.heatmap_scroll = ScrollableFrame(frame)
        self.heatmap_scroll.pack(fill="both", expand=True)
        self.heatmap_chart_host = ttk.Frame(self.heatmap_scroll.inner, style="Panel.TFrame", padding=8)
        self.heatmap_chart_host.pack(fill="both", expand=True)

    def _build_prediction_tab(self):
        container = ttk.Frame(self.view_frames["prediction"], style="Panel.TFrame", padding=18)
        container.pack(fill="both", expand=True)
        ttk.Label(container, text="Area", background="#e5eefc", font=("Segoe UI", 10, "bold")).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(container, text="Hour", background="#e5eefc", font=("Segoe UI", 10, "bold")).grid(
            row=0, column=1, sticky="w", padx=(18, 0)
        )
        ttk.Label(container, text="Crime Type", background="#e5eefc", font=("Segoe UI", 10, "bold")).grid(
            row=0, column=2, sticky="w", padx=(18, 0)
        )

        self.prediction_area_combo = ttk.Combobox(
            container, textvariable=self.prediction_area_var, state="readonly", width=32
        )
        self.prediction_area_combo.grid(row=1, column=0, sticky="ew")
        self.prediction_hour_combo = ttk.Combobox(
            container, textvariable=self.prediction_hour_var, state="readonly", width=10
        )
        self.prediction_hour_combo["values"] = [str(hour) for hour in range(24)]
        self.prediction_hour_combo.grid(row=1, column=1, sticky="ew", padx=(18, 0))
        self.prediction_crime_combo = ttk.Combobox(
            container, textvariable=self.prediction_crime_type_var, state="readonly", width=28
        )
        self.prediction_crime_combo.grid(row=1, column=2, sticky="ew", padx=(18, 0))
        ttk.Button(
            container, text="Predict Crime Risk", style="Primary.TButton", command=self._predict_custom_incident
        ).grid(row=1, column=3, padx=(18, 0))

        output = tk.Label(
            container,
            textvariable=self.prediction_output_var,
            bg="#0b1120",
            fg="#e2e8f0",
            font=("Segoe UI", 11),
            justify="left",
            wraplength=900,
            padx=16,
            pady=16,
        )
        output.grid(row=2, column=0, columnspan=4, sticky="nsew", pady=(22, 0))
        container.columnconfigure(0, weight=2)
        container.columnconfigure(1, weight=1)
        container.columnconfigure(2, weight=2)
        container.rowconfigure(2, weight=1)

    def _build_graph_tab(self):
        self.graph_scroll = ScrollableFrame(self.view_frames["graph"])
        self.graph_scroll.pack(fill="both", expand=True)
        self.graph_chart_host = ttk.Frame(self.graph_scroll.inner, style="Panel.TFrame", padding=8)
        self.graph_chart_host.pack(fill="both", expand=True)

    def _build_assignments_tab(self):
        frame = self.view_frames["assignments"]
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        self.assignment_tree = ttk.Treeview(
            frame,
            columns=("unit", "station", "hotspot", "risk", "distance", "route"),
            show="headings",
        )
        for column, width in [
            ("unit", 90),
            ("station", 180),
            ("hotspot", 120),
            ("risk", 90),
            ("distance", 90),
            ("route", 650),
        ]:
            self.assignment_tree.heading(column, text=column.title())
            self.assignment_tree.column(column, width=width, anchor="center")
        self.assignment_tree.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)

    def _build_emergency_tab(self):
        container = ttk.Frame(self.view_frames["emergency"], style="Panel.TFrame", padding=18)
        container.pack(fill="both", expand=True)
        ttk.Label(container, text="Emergency Area", background="#e5eefc", font=("Segoe UI", 10, "bold")).grid(
            row=0, column=0, sticky="w"
        )
        self.emergency_area_combo = ttk.Combobox(
            container, textvariable=self.emergency_area_var, state="readonly", width=36
        )
        self.emergency_area_combo.grid(row=1, column=0, sticky="ew")
        ttk.Button(container, text="EMERGENCY", style="Danger.TButton", command=self._trigger_emergency).grid(
            row=1, column=1, padx=(14, 0)
        )
        output = tk.Label(
            container,
            textvariable=self.emergency_output_var,
            bg="#0b1120",
            fg="#e2e8f0",
            font=("Segoe UI", 11),
            justify="left",
            wraplength=900,
            padx=16,
            pady=16,
        )
        output.grid(row=2, column=0, columnspan=2, sticky="nsew", pady=(22, 0))
        container.columnconfigure(0, weight=1)
        container.rowconfigure(2, weight=1)

    def _build_forecast_tab(self):
        frame = self.view_frames["forecast"]
        top = ttk.Frame(frame, style="Panel.TFrame", padding=10)
        top.pack(fill="x")
        ttk.Label(
            top,
            textvariable=self.forecast_method_var,
            background="#e5eefc",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w")
        self.forecast_scroll = ScrollableFrame(frame)
        self.forecast_scroll.pack(fill="both", expand=True)
        self.forecast_chart_host = ttk.Frame(self.forecast_scroll.inner, style="Panel.TFrame", padding=8)
        self.forecast_chart_host.pack(fill="both", expand=True)

    def _show_view(self, view_key):
        for frame in self.view_frames.values():
            frame.grid_forget()
        self.view_frames[view_key].grid(row=0, column=0, sticky="nsew")
        self.active_view = view_key
        self._highlight_menu(view_key)

    def _highlight_menu(self, active_key):
        for key, button in self.menu_buttons.items():
            if key == active_key:
                button.configure(bg="#2563eb", fg="white")
            else:
                button.configure(bg="#111827", fg="#e2e8f0")

    def _start_welcome_countdown(self):
        self.welcome_countdown = WELCOME_REDIRECT_SECONDS
        self._tick_welcome_countdown()

    def _cancel_welcome_countdown(self):
        if self.welcome_timer_id is not None:
            self.after_cancel(self.welcome_timer_id)
            self.welcome_timer_id = None

    def _tick_welcome_countdown(self):
        if self.welcome_countdown <= 0:
            self._show_dashboard()
            return
        self.welcome_countdown_var.set(
            f"Redirecting to dashboard in {self.welcome_countdown} seconds..."
        )
        self.welcome_countdown -= 1
        self.welcome_timer_id = self.after(1000, self._tick_welcome_countdown)

    def _show_welcome_screen(self):
        self._cancel_welcome_countdown()
        self.dashboard_screen.pack_forget()
        self.welcome_screen.pack(fill="both", expand=True, padx=24, pady=24)
        self._start_welcome_countdown()

    def _show_dashboard(self):
        self._cancel_welcome_countdown()
        self.welcome_screen.pack_forget()
        self.dashboard_screen.pack(fill="both", expand=True)

    def _clear_chart_host(self, host):
        for child in host.winfo_children():
            child.destroy()

    def _place_chart(self, host, figure, key):
        self._clear_chart_host(host)
        canvas = FigureCanvasTkAgg(figure, master=host)
        canvas.draw()
        widget = canvas.get_tk_widget()
        widget.pack(fill="both", expand=True, padx=6, pady=8)
        self.chart_canvases[key] = canvas
        return canvas

    def _browse_dataset(self):
        file_path = filedialog.askopenfilename(
            title="Select Crime Dataset",
            filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")],
        )
        if file_path:
            self.dataset_var.set(file_path)

    def _run_pipeline(self):
        if self.is_running:
            return
        dataset_path = Path(self.dataset_var.get()).expanduser()
        self._set_running_state(
            True,
            "Loading dataset, training model, creating charts and forecasts. Please wait...",
        )
        Thread(target=self._execute_pipeline, args=(dataset_path,), daemon=True).start()

    def _execute_pipeline(self, dataset_path):
        try:
            result = run_system(csv_path=dataset_path)
            self.after(0, lambda: self._on_pipeline_success(result))
        except Exception as exc:
            self.after(0, lambda: self._on_pipeline_error(exc))

    def _on_pipeline_success(self, result):
        self.result = result
        self._update_stats()
        self._populate_prediction_options()
        self._render_summary()
        self._render_hotspots_chart()
        self._render_analytics()
        self._render_heatmap()
        self._render_graph()
        self._render_assignments()
        self._render_forecasts()
        self._render_default_emergency()
        self._show_view("summary")
        self._set_running_state(False, "Analysis completed successfully. All dashboard modules are updated.")

    def _on_pipeline_error(self, exc):
        self._set_running_state(False, "Analysis failed. Please check dataset format and try again.")
        messagebox.showerror("Execution Error", str(exc))

    def _set_running_state(self, running, message):
        self.is_running = running
        self.loading_var.set(message)
        state = "disabled" if running else "normal"
        self.dataset_entry.configure(state=state)
        self.browse_button.configure(state=state)
        self.run_button.configure(state=state)
        if running:
            self.progress.start(10)
        else:
            self.progress.stop()
        self.update_idletasks()

    def _update_stats(self):
        self.rows_var.set(str(len(self.result["prepared_data"])))
        self.model_var.set(self.result.get("model_name", "Random Forest"))
        self.accuracy_var.set(f"{self.result['accuracy']:.0%}")
        self.precision_var.set(f"{self.result['precision']:.0%}")
        self.recall_var.set(f"{self.result['recall']:.0%}")
        self.f1_var.set(f"{self.result['f1_score']:.0%}")
        self.hotspots_var.set(str(len(self.result["hotspots"])))
        self.assignments_var.set(str(len(self.result["assignments"])))

    def _populate_prediction_options(self):
        options = self.result["prediction_options"]
        self.prediction_area_combo["values"] = options["areas"]
        self.prediction_crime_combo["values"] = options["crime_types"]
        self.emergency_area_combo["values"] = options["areas"]
        if options["areas"]:
            self.prediction_area_var.set(options["areas"][0])
            self.emergency_area_var.set(options["areas"][0])
        if options["crime_types"]:
            self.prediction_crime_type_var.set(options["crime_types"][0])

    def _render_summary(self):
        self.summary_text.delete("1.0", tk.END)
        self.summary_text.insert(tk.END, self.result["summary_text"])

    def _render_hotspots_chart(self):
        figure = Figure(figsize=(11, 5.5), dpi=100)
        axis = figure.add_subplot(111)
        hotspot_df = self.result["hotspots"]
        bar_colors = [
            {"High": "#dc2626", "Medium": "#eab308", "Low": "#22c55e"}.get(
                row.risk_tier if hasattr(row, "risk_tier") else "High",
                "#94a3b8",
            )
            for row in hotspot_df.itertuples(index=False)
        ]
        axis.bar(hotspot_df["Area"], hotspot_df["hotspot_score"], color=bar_colors)
        axis.set_title("Crime Hotspot Ranking", pad=14)
        axis.set_xlabel("Area", labelpad=10)
        axis.set_ylabel("Hotspot Score", labelpad=10)
        axis.tick_params(axis="x", rotation=25, labelsize=9)
        axis.grid(alpha=0.25, linestyle="--")
        figure.subplots_adjust(bottom=0.22, top=0.88)
        self._place_chart(self.hotspots_chart_host, figure, "hotspots")

    def _render_analytics(self):
        data = self.result["dashboard_data"]
        self._clear_chart_host(self.analytics_chart_host)

        charts = [
            ("Crime Type Distribution", "bar", data["crime_type_distribution"], "#2563eb", 45),
            ("Crimes by Month", "line", data["crimes_by_month"], "#16a34a", 0),
            ("Crimes by Hour", "bar", data["crimes_by_hour"], "#f97316", 0),
            ("Top Dangerous Areas", "horizontal", data["top_dangerous_areas"], "#dc2626", 0),
        ]

        for index, (title, chart_type, series, color, rotation) in enumerate(charts):
            row, col = divmod(index, 2)
            card = ttk.Frame(self.analytics_chart_host, style="Card.TFrame", padding=6)
            card.grid(row=row, column=col, sticky="nsew", padx=6, pady=8)
            self.analytics_chart_host.columnconfigure(col, weight=1)

            figure = Figure(figsize=(6.2, 4.2), dpi=100)
            axis = figure.add_subplot(111)

            if chart_type == "bar":
                series.plot(kind="bar", ax=axis, color=color)
                axis.tick_params(axis="x", rotation=rotation, labelsize=8)
            elif chart_type == "line":
                series.plot(kind="line", ax=axis, marker="o", color=color)
                axis.set_xlabel("Month", labelpad=8)
            elif chart_type == "horizontal":
                axis.barh(series["Area"], series["crime_count"], color=color)
                axis.invert_yaxis()
                axis.tick_params(axis="y", labelsize=8)

            axis.set_title(title, fontsize=11, pad=12)
            axis.grid(alpha=0.2, linestyle=":")
            figure.subplots_adjust(left=0.14, right=0.96, top=0.84, bottom=0.22)

            canvas = FigureCanvasTkAgg(figure, master=card)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)

    def _render_heatmap(self):
        self.heatmap_path_var.set(self.result["heatmap_file"])
        figure = Figure(figsize=(12, 8), dpi=100)
        axis = figure.add_subplot(111)
        sns.heatmap(
            self.result["dashboard_data"]["area_hour_heatmap"].head(15),
            cmap="RdYlGn_r",
            ax=axis,
            cbar_kws={"shrink": 0.8},
        )
        axis.set_title("Area vs Hour Risk Heatmap (Seaborn)", pad=14)
        axis.set_xlabel("Hour", labelpad=10)
        axis.set_ylabel("Area", labelpad=10)
        axis.tick_params(axis="x", labelsize=8)
        axis.tick_params(axis="y", labelsize=8)
        figure.subplots_adjust(left=0.18, right=0.95, top=0.92, bottom=0.12)
        self._place_chart(self.heatmap_chart_host, figure, "heatmap")

    def _predict_custom_incident(self):
        if not self.result:
            return
        try:
            prediction = predict_crime_risk(
                self.result["model"],
                self.result["prepared_data"],
                self.prediction_area_var.get(),
                int(self.prediction_hour_var.get()),
                self.prediction_crime_type_var.get(),
            )
        except Exception as exc:
            messagebox.showerror("Prediction Error", str(exc))
            return

        self.prediction_output_var.set(
            f"Area: {prediction['area']}\n"
            f"Hour: {prediction['hour']}:00\n"
            f"Crime Type: {prediction['crime_type']}\n\n"
            f"Risk = {prediction['risk']}\n"
            f"Probability = {prediction['predicted_probability']:.0%}\n\n"
            f"Reference Coordinates: ({prediction['reference_latitude']:.4f}, {prediction['reference_longitude']:.4f})"
        )

    def _render_graph(self):
        graph = self.result["graph"]
        figure = Figure(figsize=(11, 7.5), dpi=100)
        axis = figure.add_subplot(111)
        axis.set_title("Patrol Network with A* Routes", pad=14)
        positions = {node: (graph.nodes[node]["pos"][1], graph.nodes[node]["pos"][0]) for node in graph.nodes}
        hotspots = set(self.result["hotspots"]["Area"])
        stations = {node for node, data in graph.nodes(data=True) if data["kind"] == "station"}
        node_colors, node_sizes = [], []
        for node in graph.nodes:
            if node in hotspots:
                node_colors.append("#ef4444")
                node_sizes.append(900)
            elif node in stations:
                node_colors.append("#2563eb")
                node_sizes.append(850)
            else:
                node_colors.append("#94a3b8")
                node_sizes.append(620)
        nx.draw_networkx_edges(graph, positions, ax=axis, width=1.2, edge_color="#cbd5e1")
        nx.draw_networkx_nodes(graph, positions, ax=axis, node_color=node_colors, node_size=node_sizes)
        nx.draw_networkx_labels(graph, positions, ax=axis, font_size=8, font_weight="bold")
        route_colors = ["#22c55e", "#f97316", "#a855f7", "#e11d48"]
        for index, item in enumerate(self.result["assignments"]):
            route_edges = list(zip(item["route"][:-1], item["route"][1:]))
            nx.draw_networkx_edges(
                graph,
                positions,
                edgelist=route_edges,
                ax=axis,
                width=3.0,
                edge_color=route_colors[index % len(route_colors)],
            )
        axis.set_xlabel("Longitude", labelpad=10)
        axis.set_ylabel("Latitude", labelpad=10)
        axis.grid(alpha=0.2, linestyle=":")
        figure.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.10)
        self._place_chart(self.graph_chart_host, figure, "graph")

    def _render_assignments(self):
        for item in self.assignment_tree.get_children():
            self.assignment_tree.delete(item)
        for item in self.result["assignments"]:
            self.assignment_tree.insert(
                "",
                tk.END,
                values=(
                    item["unit_id"],
                    item["station"],
                    item["hotspot"],
                    item["risk_band"],
                    f"{item['distance_km']:.2f} km",
                    " -> ".join(item["route"]),
                ),
            )

    def _render_default_emergency(self):
        default_response = self.result.get("emergency_response")
        if default_response:
            self.emergency_area_var.set(default_response["target_area"])
            self._update_emergency_output(default_response)

    def _trigger_emergency(self):
        if not self.result:
            return
        try:
            response = find_emergency_response(self.result["graph"], self.emergency_area_var.get())
        except Exception as exc:
            messagebox.showerror("Emergency Error", str(exc))
            return
        self._update_emergency_output(response)

    def _update_emergency_output(self, response):
        self.emergency_output_var.set(
            f"Nearest Unit: {response['unit_id']}\n"
            f"Dispatch Station: {response['station']}\n"
            f"Target Area: {response['target_area']}\n"
            f"Route: {' -> '.join(response['route'])}\n"
            f"Distance: {response['distance_km']:.2f} km\n"
            f"Estimated Arrival Time: {response['eta_minutes']:.1f} minutes"
        )

    def _render_forecasts(self):
        forecasts = self.result["forecasts"]
        self.forecast_method_var.set(f"Forecasting methods: {forecasts['method']}")
        self._clear_chart_host(self.forecast_chart_host)

        method_colors = {
            "arima": "#2563eb",
            "prophet": "#16a34a",
            "lstm": "#a855f7",
            "ensemble": "#dc2626",
        }

        panels = [
            ("Next 24 Hours Forecast", forecasts["next_24_hours"]),
            ("Next 7 Days Forecast", forecasts["next_week"]),
        ]

        for index, (title, forecast_data) in enumerate(panels):
            card = ttk.Frame(self.forecast_chart_host, style="Card.TFrame", padding=6)
            card.grid(row=index, column=0, sticky="nsew", padx=6, pady=8)
            self.forecast_chart_host.columnconfigure(0, weight=1)

            figure = Figure(figsize=(12, 4.5), dpi=100)
            axis = figure.add_subplot(111)
            for method_name, frame in forecast_data.items():
                if frame is None:
                    continue
                linestyle = "-" if method_name == "ensemble" else "--"
                linewidth = 2.5 if method_name == "ensemble" else 1.5
                axis.plot(
                    frame["timestamp"],
                    frame["predicted_crimes"],
                    marker="o" if method_name == "ensemble" else None,
                    color=method_colors.get(method_name, "#64748b"),
                    label=method_name.upper(),
                    linestyle=linestyle,
                    linewidth=linewidth,
                )
            axis.set_title(title, pad=12)
            axis.tick_params(axis="x", rotation=30, labelsize=8)
            axis.legend(fontsize=8, loc="upper right")
            axis.grid(alpha=0.2, linestyle=":")
            figure.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.24)

            canvas = FigureCanvasTkAgg(figure, master=card)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)

    def _open_heatmap_file(self):
        if self.result and self.result.get("heatmap_file"):
            webbrowser.open(Path(self.result["heatmap_file"]).as_uri())

    def _open_plotly_map_file(self):
        if self.result and self.result.get("plotly_map_file"):
            webbrowser.open(Path(self.result["plotly_map_file"]).as_uri())


def launch_app():
    plt.close("all")
    app = SmartPoliceApp()
    app.mainloop()
