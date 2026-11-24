"""Live test window for the screen text reader. Ctrl+Alt+W shows it and hides it again.

It shows, as the game is played, what the reader reads from each box of the screen: one card per
box (Subtitle box, Item name box, Chat box, Death screen box, Advancement toast box). A box that
has no text right now gets no card. Below the cards are the new facts that Maria would receive.

It reads the game window at its real size on its own background thread, and only while the
window is shown (so it costs nothing when hidden). It never takes keyboard focus from the game.

Everything shown is text from the screen: it is untrusted and only displayed.
"""
import queue
import threading
import tkinter as tk
from tkinter import ttk
from typing import Callable, Optional

from core.screen_text_monitor import (AREA_TITLES, ReadLog, Snapshot, ScreenTextMonitor,
                                      grab_full_size)
from ui import win_focus
from utils.logger import get_logger

logger = get_logger()

HOTKEY = "<ctrl>+<alt>+w"
DEFAULT_GUI_SCALE = 4          # the testing standard (the game's Video Settings GUI scale); the
                               # dropdown still offers Auto and 1 to 8
MAX_LINES_PER_CARD = 12
FACTS_SHOWN = 10

BG = "#0a0a0a"
CARD_BG = "#161616"
TEXT = "#e8e8e8"
MUTED = "#8a8a8a"
WARN = "#ffb74d"
ACCENTS = {
    "subtitles": "#e0e0e0",
    "item_name": "#4dd0e1",
    "chat": "#ffd54f",
    "death_screen": "#ff6b6b",
    "toast": "#b388ff",
}
FACT_NAMES = {
    "held_item": "held item",
    "death": "death",
    "advancement": "advancement",
    "recipe_unlocked": "recipe unlocked",
    "death_claim": "death (only said in chat)",
    "advancement_claim": "advancement (only said in chat)",
    "subtitle": "subtitle hint",
    "chat": "chat",
}


class ScreenTextWindow:
    def __init__(self, master=None, monitor: Optional[ScreenTextMonitor] = None,
                 grab: Optional[Callable] = None, interval: float = 0.5, hotkey: bool = True,
                 read_log: Optional[ReadLog] = None, show_in_screenshots: bool = False,
                 gui_scale: Optional[int] = DEFAULT_GUI_SCALE):
        self.monitor = monitor if monitor is not None else ScreenTextMonitor()
        self.read_log = read_log            # None = no record (tests); the launcher passes one
        self.grab = grab or grab_full_size
        self.interval = interval
        self._commands: "queue.Queue[str]" = queue.Queue()
        self._lock = threading.Lock()
        self._latest: Optional[Snapshot] = None
        self._drawn_signature = None                   # what the cards/facts show now
        self._drawn_snapshot: Optional[Snapshot] = None  # the snapshot the status line shows
        self._gui_scale: Optional[int] = gui_scale     # None = Auto (set from the window thread)
        self._visible = False
        self._running = True
        self._wake = threading.Event()

        logger.info("🖼️  Creating Screen text reader window...")
        # A given master is always used; without one, open a second window next to the app's
        # main one, or the first (main) window if there is none yet.
        if master is not None:
            self.window = tk.Toplevel(master)
        else:
            self.window = tk.Toplevel() if tk._default_root else tk.Tk()
        self.window.title("Maria - Screen text reader")
        self.window.geometry("500x720+560+20")
        self.window.configure(bg=BG)
        self.window.attributes("-topmost", True)
        self.window.attributes("-alpha", 0.93)
        self._build()
        self.window.protocol("WM_DELETE_WINDOW", self.toggle)
        win_focus.start_hidden(self.window)             # hidden at first, never steals focus
        if show_in_screenshots:
            self._allow_screenshots()

        self._worker = threading.Thread(target=self._read_loop, daemon=True, name="ScreenTextReaderView")
        self._worker.start()
        self._listener = None
        if hotkey:
            self._start_hotkey()
        self.window.after(120, self._pump)
        logger.info("✅ Screen text reader window created (Ctrl+Alt+W to show it)")

    # ------------------------------------------------------------------ window
    def _build(self):
        top = tk.Frame(self.window, bg=BG)
        top.pack(fill="x", padx=12, pady=(10, 4))
        tk.Label(top, text="Screen text reader", bg=BG, fg=TEXT,
                 font=("Segoe UI", 13, "bold")).pack(side="left")
        self.status = tk.Label(self.window, text="Waiting for the first picture...", bg=BG, fg=MUTED,
                               font=("Segoe UI", 9), anchor="w", justify="left", wraplength=440)
        self.status.pack(fill="x", padx=12)

        row = tk.Frame(self.window, bg=BG)
        row.pack(fill="x", padx=12, pady=(6, 6))
        tk.Label(row, text="Game GUI scale:", bg=BG, fg=MUTED, font=("Segoe UI", 9)).pack(side="left")
        self.scale_box = ttk.Combobox(row, state="readonly", width=7,
                                      values=["Auto"] + [str(n) for n in range(1, 9)])
        self.scale_box.set("Auto" if self._gui_scale is None else str(self._gui_scale))
        self.scale_box.pack(side="left", padx=6)
        self.scale_box.bind("<<ComboboxSelected>>", self._scale_picked)
        tk.Label(row, text="(same as the game's Video Settings)", bg=BG, fg=MUTED,
                 font=("Segoe UI", 8)).pack(side="left")

        # Everything below scrolls, so a busy chat can never push the facts out of view.
        holder = tk.Frame(self.window, bg=BG)
        holder.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        canvas = tk.Canvas(holder, bg=BG, highlightthickness=0)
        bar = ttk.Scrollbar(holder, orient="vertical", command=canvas.yview)
        inner = tk.Frame(canvas, bg=BG)
        inner.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        inner_id = canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(inner_id, width=e.width))
        canvas.configure(yscrollcommand=bar.set)
        canvas.pack(side="left", fill="both", expand=True)
        bar.pack(side="right", fill="y")
        canvas.bind("<Enter>", lambda e: canvas.bind_all("<MouseWheel>", lambda ev: canvas.yview_scroll(
            int(-ev.delta / 120), "units")))
        canvas.bind("<Leave>", lambda e: canvas.unbind_all("<MouseWheel>"))

        self.cards = tk.Frame(inner, bg=BG)
        self.cards.pack(fill="x")
        tk.Label(inner, text="New facts Maria would get", bg=BG, fg=TEXT,
                 font=("Segoe UI", 10, "bold"), anchor="w").pack(fill="x", pady=(12, 2))
        self.facts = tk.Frame(inner, bg=BG)
        self.facts.pack(fill="x")

    def _allow_screenshots(self):
        """Maria's own windows are hidden from screen capture (so she never sees herself). For
        this test window, let the player's own screenshots include it. The reader is not
        affected: it takes its picture from the game window itself (PrintWindow), so this
        window covering the game never ends up in what is read."""
        try:
            import ctypes
            ctypes.windll.user32.SetWindowDisplayAffinity(win_focus.handle(self.window), 0)
        except Exception:
            logger.exception("could not make the reader window visible to screenshots")

    def _scale_picked(self, _event=None):
        value = self.scale_box.get()
        self._gui_scale = None if value == "Auto" else int(value)
        self._wake.set()                                # read again right away

    def toggle(self):
        """Show the window if hidden, hide it if shown (bound to Ctrl+Alt+W)."""
        self._visible = win_focus.toggle(self.window)
        if self._visible:
            self._wake.set()
        else:
            # Forget what was shown: when the window comes back, minutes later, the old text
            # must not flash up as if it were on screen now. "Reading..." shows until the first
            # new read arrives.
            with self._lock:
                self._latest = None
            self._drawn_signature = None
            self._drawn_snapshot = None
            self._show_reading()
        logger.info("🔎 Screen text reader window %s", "shown" if self._visible else "hidden")

    def show(self):
        if not self._visible:
            self.toggle()

    # ------------------------------------------------------------------ reading thread
    def _read_loop(self):
        while self._running:
            # Clear the wake signal BEFORE reading. A wake set during the read (a new scale
            # picked, the window shown) then stays set, and the wait below returns at once
            # for another read. (Clearing after the wait could lose such a wake.)
            self._wake.clear()
            if self._visible:
                try:
                    picture = self.grab()
                    snapshot = self.monitor.step(picture, self._gui_scale)
                    if self.read_log is not None:
                        self.read_log.record(picture, snapshot)
                except Exception:
                    logger.exception("screen text reader window: reading failed")
                    snapshot = Snapshot(message="Reading failed. See the log for the reason.")
                with self._lock:
                    if self._visible:                  # hidden meanwhile: keep it cleared
                        self._latest = snapshot
            self._wake.wait(self.interval)

    # ------------------------------------------------------------------ hotkey
    def _start_hotkey(self):
        try:
            from pynput.keyboard import GlobalHotKeys
            self._listener = GlobalHotKeys({HOTKEY: lambda: self._commands.put("toggle")})
            self._listener.start()
            logger.info("👂 Screen text reader hotkey ready (Ctrl+Alt+W)")
        except Exception as e:
            logger.error("❌ Could not start the Ctrl+Alt+W hotkey: %s", e)

    def stop(self):
        self._running = False
        self._wake.set()
        if self._listener:
            try:
                self._listener.stop()
            except Exception:
                pass

    # ------------------------------------------------------------------ drawing
    def _pump(self):
        """Runs on the window thread every 120 ms: handle the hotkey, draw a new snapshot."""
        try:
            while True:
                if self._commands.get_nowait() == "toggle":
                    self.toggle()
        except queue.Empty:
            pass
        if self._visible:
            with self._lock:
                snapshot = self._latest
            if snapshot is not None and snapshot is not self._drawn_snapshot:
                # A new read: the status line (read time) changes every time; the cards and
                # facts are only rebuilt when what they show changed (no flicker).
                self._render_status(snapshot)
                self._drawn_snapshot = snapshot
                if snapshot.signature() != self._drawn_signature:
                    self._render(snapshot)
                    self._drawn_signature = snapshot.signature()
        if self._running:
            self.window.after(120, self._pump)

    @staticmethod
    def _clear(frame: tk.Frame):
        for child in frame.winfo_children():
            child.destroy()

    def _show_reading(self):
        """The state between showing the window and the first new read."""
        self.status.config(text="Reading...", fg=MUTED)
        self._clear(self.cards)
        tk.Label(self.cards, text="Reading...", bg=BG, fg=MUTED, font=("Segoe UI", 10),
                 anchor="w").pack(fill="x", pady=6)
        self._clear(self.facts)

    def _render_status(self, snap: Snapshot):
        if snap.picture_size:
            w, h = snap.picture_size
            how = "Auto" if snap.scale_is_auto else "set by you"
            self.status.config(
                text=f"Picture {w}x{h} - GUI scale {snap.gui_scale} ({how}) - last read {snap.read_ms:.0f} ms",
                fg=MUTED)
        else:
            self.status.config(text="No picture", fg=WARN)

    def _render(self, snap: Snapshot):
        self._clear(self.cards)
        if snap.message:
            tk.Label(self.cards, text=snap.message, bg=BG, fg=WARN, font=("Segoe UI", 10),
                     wraplength=440, justify="left", anchor="w").pack(fill="x", pady=6)
        elif not snap.areas:
            tk.Label(self.cards, text="Nothing read from the screen right now.", bg=BG, fg=MUTED,
                     font=("Segoe UI", 10), anchor="w").pack(fill="x", pady=6)
        for name, lines in snap.areas.items():
            self._card(name, lines)

        self._clear(self.facts)
        if not snap.facts:
            tk.Label(self.facts, text="None yet.", bg=BG, fg=MUTED, font=("Segoe UI", 9),
                     anchor="w").pack(fill="x")
        for fact in snap.facts[:FACTS_SHOWN]:
            kind = FACT_NAMES.get(fact.kind, fact.kind)
            who = f" ({fact.subject})" if fact.subject else ""
            tk.Label(self.facts, text=f"{kind}{who}: {fact.text}", bg=BG, fg=TEXT,
                     font=("Consolas", 9), anchor="w", justify="left", wraplength=440).pack(fill="x")

    def _card(self, name: str, lines):
        accent = ACCENTS.get(name, TEXT)
        card = tk.Frame(self.cards, bg=CARD_BG, highlightbackground=accent, highlightthickness=1)
        card.pack(fill="x", pady=4)
        tk.Label(card, text=AREA_TITLES.get(name, name), bg=CARD_BG, fg=accent,
                 font=("Segoe UI", 10, "bold"), anchor="w").pack(fill="x", padx=8, pady=(5, 1))
        for line in lines[:MAX_LINES_PER_CARD]:
            tk.Label(card, text=line, bg=CARD_BG, fg=TEXT, font=("Consolas", 10),
                     anchor="w", justify="left", wraplength=430).pack(fill="x", padx=8)
        if len(lines) > MAX_LINES_PER_CARD:
            tk.Label(card, text=f"... and {len(lines) - MAX_LINES_PER_CARD} more lines", bg=CARD_BG,
                     fg=MUTED, font=("Segoe UI", 9), anchor="w").pack(fill="x", padx=8)
        tk.Frame(card, bg=CARD_BG, height=5).pack()
